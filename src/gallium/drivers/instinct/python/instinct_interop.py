# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Small Linux/ROCm PyTorch bridge for instinct_interop.h version 1.

Use normal EGL/GL rendering. Only HIP VMM POSIX-fd-backed GL_TEXTURE_2D
storage is supported (not arbitrary hipMalloc or ordinary driver allocations).
Initialize PyTorch before EGL. Pass the actual vendor EGL library and a keeper
that retains the application's EGL context. Do not manually destroy that
context or the borrowed GL texture while this owner or its tensors are alive.

    view = Texture.from_gl(egl, texture_name, keeper=renderer)
    view.release(stream)               # preceding GL -> ordinary torch stream
    with torch.cuda.stream(stream):
        tensor = torch.from_dlpack(view)  # zero-copy HWC, GL's bottom-up rows
        tensor.fill_(127)
    view.acquire(stream)               # preceding torch -> subsequent GL

Keep all tensor accesses in explicit release/acquire epochs on the same stream.
Tensor aliases pin the mapping, metadata, stream, GL owner and context keeper.
Delete all aliases before close(); close must run with this EGL context current.
Cleanup synchronizes the device, not the steady-state ownership transitions.
"""
import ctypes as C
import os
from pathlib import Path
import threading


class InteropError(RuntimeError):
    pass


class _Request(C.Structure):
    _fields_ = [(n, t) for n, t in (
        ('version', C.c_uint32), ('operation', C.c_uint32),
        ('level', C.c_uint32), ('status', C.c_int32),
        ('stream', C.c_uint64), ('runtime', C.c_uint64),
        ('allocation_offset', C.c_uint64), ('size', C.c_uint64),
        ('row_stride', C.c_uint32), ('layer_stride', C.c_uint32),
        ('sample_count', C.c_uint32), ('reserved', C.c_uint32))]


class _In(C.Structure):
    _fields_ = [(n, t) for n, t in (
        ('version', C.c_uint32), ('target', C.c_uint), ('obj', C.c_uint),
        ('miplevel', C.c_uint), ('access', C.c_uint32),
        ('out_driver_data_size', C.c_uint32), ('out_driver_data', C.c_void_p))]


class _Out(C.Structure):
    _fields_ = [(n, t) for n, t in (
        ('version', C.c_uint32), ('dmabuf_fd', C.c_int),
        ('internal_format', C.c_uint), ('buf_offset', C.c_ssize_t),
        ('buf_size', C.c_ssize_t), ('view_minlevel', C.c_uint),
        ('view_numlevels', C.c_uint), ('view_minlayer', C.c_uint),
        ('view_numlayers', C.c_uint), ('out_driver_data_written', C.c_uint32),
        ('width', C.c_uint32), ('height', C.c_uint32), ('depth', C.c_uint32),
        ('stride', C.c_uint32), ('modifier', C.c_uint64))]


class _Location(C.Structure):
    _fields_ = [('type', C.c_int), ('id', C.c_int)]


class _Flags(C.Structure):
    _fields_ = [('compression', C.c_ubyte), ('rdma', C.c_ubyte),
                ('usage', C.c_ushort)]


class _Prop(C.Structure):
    _fields_ = [('type', C.c_int), ('handles', C.c_int),
                ('location', _Location), ('win32', C.c_void_p), ('flags', _Flags)]


class _Access(C.Structure):
    _fields_ = [('location', _Location), ('flags', C.c_int)]


class _Hip:
    def __init__(self, device):
        import torch
        if not torch.version.hip:
            raise InteropError('ROCm PyTorch is required')
        torch.empty(0, device=f'cuda:{device}')
        paths = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                 if '/libamdhip64.so' in line}
        if len(paths) != 1:
            raise InteropError(f'exactly one loaded PyTorch HIP runtime required: {paths}')
        self.lib = C.CDLL(paths.pop())
        self.device = device
        self.identity = C.cast(self.lib.hipGetDevice, C.c_void_p).value
        version = C.c_int()
        self.call('hipRuntimeGetVersion', C.byref(version))
        if version.value <= 0:
            raise InteropError('HIP runtime version unavailable for VMM fd import ABI')
        self.runtime_version = version.value

    def call(self, name, *args):
        import torch
        with torch.cuda.device(self.device):
            fn = getattr(self.lib, name)
            fn.restype = C.c_int
            result = fn(*args)
        if result:
            raise InteropError(f'{name} failed: HIP status {result}')

    def prop(self):
        return _Prop(1, 1, _Location(1, self.device), None, _Flags())


class _Mapping:
    def __init__(self, hip, fd):
        self.hip, self.size = hip, os.fstat(fd).st_size
        self.handle, self.address = C.c_void_p(), C.c_void_p()
        self.mapped = False
        if self.size <= 0:
            raise InteropError('exported HIP VMM allocation has no size')
        try:
            # ROCm 7.1 changed imports only: old address-of-int vs integer-as-pointer.
            # HIP_VERSION = major*10000000 + minor*100000 + patch. Never try both.
            import_fd = fd
            if hip.runtime_version >= 70100000 and fd == 0:
                # NULL is rejected before the runtime decodes the integer fd.
                import fcntl
                import_fd = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 1)
            descriptor = C.c_int(import_fd)
            handle_arg = (C.c_void_p(import_fd) if hip.runtime_version >= 70100000
                          else C.byref(descriptor))
            try:
                hip.call('hipMemImportFromShareableHandle', C.byref(self.handle),
                         handle_arg, C.c_int(1))
            finally:
                if import_fd != fd:
                    os.close(import_fd)
            hip.call('hipMemAddressReserve', C.byref(self.address), C.c_size_t(self.size),
                     C.c_size_t(0), C.c_void_p(), C.c_ulonglong(0))
            hip.call('hipMemMap', self.address, C.c_size_t(self.size), C.c_size_t(0),
                     self.handle, C.c_ulonglong(0))
            self.mapped = True
            access = _Access(_Location(1, hip.device), 3)
            hip.call('hipMemSetAccess', self.address, C.c_size_t(self.size),
                     C.byref(access), C.c_size_t(1))
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.mapped:
            # Tensor deletion alone does not imply queued torch kernels completed.
            self.hip.call('hipDeviceSynchronize')
            self.hip.call('hipMemUnmap', self.address, C.c_size_t(self.size))
            self.mapped = False
        if self.address.value:
            self.hip.call('hipMemAddressFree', self.address, C.c_size_t(self.size))
            self.address = C.c_void_p()
        if self.handle.value:
            self.hip.call('hipMemRelease', self.handle)
            self.handle = C.c_void_p()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _checked_allocation_size(needed, granularity=1):
    """Reject invalid sizes before conversion to the runtime's size_t ABI."""
    import operator
    try:
        needed, granularity = operator.index(needed), operator.index(granularity)
    except TypeError as error:
        raise ValueError('integer allocation size and granularity required') from error
    maximum = C.c_size_t(-1).value
    if not 0 < needed <= maximum or not 0 < granularity <= maximum:
        raise ValueError('positive size_t allocation size and granularity required')
    padding = (-needed) % granularity
    if needed > maximum - padding:
        raise ValueError('rounded HIP allocation size exceeds size_t')
    return needed + padding


class _Allocation:
    """Shared HIP VMM fd allocation for GL imports and native output planes."""
    def __init__(self, hip, needed):
        needed = _checked_allocation_size(needed)
        self.hip, self.handle, self.fd = hip, C.c_void_p(), C.c_int(-1)
        granularity, prop = C.c_size_t(), hip.prop()
        try:
            hip.call('hipMemGetAllocationGranularity', C.byref(granularity), C.byref(prop), C.c_int(0))
            self.size = _checked_allocation_size(needed, granularity.value)
            hip.call('hipMemCreate', C.byref(self.handle), C.c_size_t(self.size), C.byref(prop), C.c_ulonglong(0))
            hip.call('hipMemExportToShareableHandle', C.byref(self.fd), self.handle, C.c_int(1), C.c_ulonglong(0))
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.fd.value >= 0:
            os.close(self.fd.value)
            self.fd.value = -1
        if self.handle.value:
            self.hip.call('hipMemRelease', self.handle)
            self.handle = C.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class EGLInterop:
    """Bind an already-current EGL context to its actual vendor EGL library.

    keeper must retain the context, e.g. an application's renderer/GLContext.
    This helper never creates or replaces the application's renderer/context.
    """
    def __init__(self, library, *, keeper, device=None):
        import torch
        if keeper is None:
            raise ValueError('an EGL context lifetime keeper is required')
        self.keeper = keeper
        self.hip = _Hip(torch.cuda.current_device() if device is None else device)
        self.lib = C.CDLL(os.fspath(library))
        # GLVND vendor libraries expose Mesa interop, while the dispatcher owns
        # public EGL current-context/proc-address entry points.
        self.api = C.CDLL('libEGL.so.1')
        for name in ('eglGetCurrentDisplay', 'eglGetCurrentContext'):
            getattr(self.api, name).restype = C.c_void_p
            getattr(self.api, name).argtypes = []
        self.display = self.api.eglGetCurrentDisplay()
        self.context = self.api.eglGetCurrentContext()
        if not self.display or not self.context:
            raise InteropError('the vendor EGL context must already be current')
        self.api.eglGetProcAddress.argtypes = [C.c_char_p]
        self.api.eglGetProcAddress.restype = C.c_void_p
        self.export = self.lib.MesaGLInteropEGLExportObject
        self.export.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(_In), C.POINTER(_Out)]
        self.export.restype = C.c_int

    def current(self):
        if (self.api.eglGetCurrentDisplay() != self.display or
                self.api.eglGetCurrentContext() != self.context):
            raise InteropError('the original EGL context must be current on this thread')

    def gl(self, name, result, *args):
        address = self.api.eglGetProcAddress(name.encode())
        if not address:
            raise InteropError(f'{name} is unavailable')
        return C.CFUNCTYPE(result, *args)(address)

    def request(self, texture, level, operation=None, stream=None):
        self.current()
        req = _Request(1, operation or 0, level, -999,
                       0 if stream is None else stream.cuda_stream, self.hip.identity)
        inp = _In(2, 0x0DE1, texture, level, 0,
                  0 if operation is None else C.sizeof(req),
                  None if operation is None else C.addressof(req))
        out = _Out(2, -1)
        try:
            result = self.export(self.display, self.context, C.byref(inp), C.byref(out))
            if result or inp.version < 2 or out.version < 2:
                raise InteropError(f'Mesa EGL export failed: status {result}')
            if operation is not None:
                if (out.out_driver_data_written != C.sizeof(req) or req.status != 0 or
                        out.dmabuf_fd != -1):
                    raise InteropError(f'instinct interop rejected request: status {req.status}, '
                                       f'written {out.out_driver_data_written}')
            elif out.dmabuf_fd < 0:
                raise InteropError('Mesa did not export an owned HIP VMM fd')
            return req, out
        except BaseException:
            if out.dmabuf_fd >= 0:
                os.close(out.dmabuf_fd)
            raise


# Legacy DLPack ABI, hidden behind the standard __dlpack__ producer protocol.
class _Device(C.Structure):
    _fields_ = [('type', C.c_int), ('id', C.c_int)]


class _DType(C.Structure):
    _fields_ = [('code', C.c_uint8), ('bits', C.c_uint8), ('lanes', C.c_uint16)]


class _Tensor(C.Structure):
    _fields_ = [('data', C.c_void_p), ('device', _Device), ('ndim', C.c_int),
                ('dtype', _DType), ('shape', C.POINTER(C.c_int64)),
                ('strides', C.POINTER(C.c_int64)), ('byte_offset', C.c_uint64)]


class _Managed(C.Structure):
    pass


_Deleter = C.CFUNCTYPE(None, C.POINTER(_Managed))
_Managed._fields_ = [('tensor', _Tensor), ('manager_ctx', C.c_void_p), ('deleter', _Deleter)]
_live = {}  # Strong roots for metadata and the owning Texture until consumer deletion.


@_Deleter
def _delete(ptr):
    entry = _live.pop(ptr.contents.manager_ctx, None)
    if entry is not None:
        entry[0]._consumers -= 1


_CapsuleDestructor = C.CFUNCTYPE(None, C.c_void_p)
_valid = C.pythonapi.PyCapsule_IsValid
_valid.argtypes, _valid.restype = [C.c_void_p, C.c_char_p], C.c_int
_pointer = C.pythonapi.PyCapsule_GetPointer
_pointer.argtypes, _pointer.restype = [C.c_void_p, C.c_char_p], C.c_void_p


@_CapsuleDestructor
def _capsule_delete(capsule):
    if _valid(capsule, b'dltensor'):
        _delete(C.cast(_pointer(capsule, b'dltensor'), C.POINTER(_Managed)))


_new = C.pythonapi.PyCapsule_New
_new.argtypes, _new.restype = [C.c_void_p, C.c_char_p, _CapsuleDestructor], C.py_object


class Texture:
    """Owned HIP mapping of a borrowed or helper-created, single-sample 2D texture.

    Minimal formats: RGBA8/R8 -> uint8 and RGBA32F/R32F -> float32. No packed,
    sRGB, views, arrays, multisampling or implicit format conversions.
    """
    _formats = {0x8058: (4, 1, 1), 0x8229: (1, 1, 1),
                0x8814: (4, 4, 2), 0x822E: (1, 4, 2)}

    @classmethod
    def from_gl(cls, egl, texture, *, keeper, level=0):
        if keeper is None:
            raise ValueError('a GL texture lifetime keeper is required')
        if not 0 <= level < 32 or not 0 < int(texture) < 2**32:
            raise ValueError('invalid texture name or mip level')
        req, info = egl.request(int(texture), level, 0)
        if info.internal_format not in cls._formats or req.sample_count != 1:
            raise InteropError('unsupported texture format or multisampling')
        if info.view_minlevel or info.view_minlayer or info.depth != 1:
            raise InteropError('texture views and layered storage are unsupported')
        channels, itemsize, code = cls._formats[info.internal_format]
        height, width = info.height, info.width
        if (not height or not width or req.row_stride % itemsize or
                req.row_stride < width * channels * itemsize or
                req.layer_stride < req.row_stride * height or req.size < req.layer_stride):
            raise InteropError('invalid linear texture layout')
        _, exported = egl.request(int(texture), level)
        try:
            mapping = _Mapping(egl.hip, exported.dmabuf_fd)
        finally:
            os.close(exported.dmabuf_fd)
        if (req.allocation_offset % itemsize or
                req.allocation_offset + req.size > mapping.size):
            mapping.close()
            raise InteropError('texture layout exceeds exported HIP VMM allocation')
        self = cls()
        self.egl, self.texture, self.level, self.keeper = egl, int(texture), level, keeper
        self.mapping, self.layout = mapping, req
        self.shape = (height, width, channels)
        self.strides = (req.row_stride // itemsize, channels, 1)
        self._dtype = (code, itemsize * 8)
        self._consumers, self._closed, self._external = 0, False, False
        self._stream, self._owned = None, False
        self._thread = threading.get_ident()
        return self

    @classmethod
    def rgba8(cls, egl, width, height, *, offset=256):
        """Create VMM-backed RGBA8 GL storage; caller attaches it to its usual FBO.

        Preserves GL_TEXTURE_BINDING_2D. The helper owns only this texture, not
        the application's framebuffer, rendering pipeline or EGL context.
        """
        egl.current()
        # A proc address alone does not establish extension support. Validate
        # before transferring fd ownership to the Mesa import entry point.
        getstring = egl.gl('glGetString', C.c_char_p, C.c_uint)
        version = getstring(0x1F02).split()
        version = version[2] if version[:2] == [b'OpenGL', b'ES'] else version[0]
        if int(version.split(b'.')[0]) >= 3:
            extension = egl.gl('glGetStringi', C.c_char_p, C.c_uint, C.c_uint)
            count = C.c_int()
            egl.gl('glGetIntegerv', None, C.c_uint, C.POINTER(C.c_int))(0x821D, C.byref(count))
            extensions = {extension(0x1F03, i) for i in range(count.value)}
        else:
            extensions = set(getstring(0x1F03).split())
        if b'GL_EXT_memory_object_fd' not in extensions:
            raise InteropError('GL_EXT_memory_object_fd is unavailable')
        if not (0 < width <= 2**20 and 0 < height <= 2**20 and
                0 <= offset < 2**63 and offset % 64 == 0):
            raise ValueError('positive dimensions and a nonnegative 64-byte offset required')
        hip = egl.hip
        allocation = None
        memory, texture, previous = C.c_uint(), C.c_uint(), C.c_int()
        geterror = egl.gl('glGetError', C.c_uint)
        if geterror():
            raise InteropError('clear pre-existing GL errors before creating storage')
        create = egl.gl('glCreateMemoryObjectsEXT', None, C.c_int, C.POINTER(C.c_uint))
        delete_mem = egl.gl('glDeleteMemoryObjectsEXT', None, C.c_int, C.POINTER(C.c_uint))
        gen = egl.gl('glGenTextures', None, C.c_int, C.POINTER(C.c_uint))
        delete_tex = egl.gl('glDeleteTextures', None, C.c_int, C.POINTER(C.c_uint))
        bind = egl.gl('glBindTexture', None, C.c_uint, C.c_uint)
        imp = egl.gl('glImportMemoryFdEXT', None, C.c_uint, C.c_uint64, C.c_uint, C.c_int)
        storage = egl.gl('glTexStorageMem2DEXT', None, C.c_uint, C.c_int, C.c_uint,
                         C.c_int, C.c_int, C.c_uint, C.c_uint64)
        egl.gl('glGetIntegerv', None, C.c_uint, C.POINTER(C.c_int))(0x8069, C.byref(previous))
        try:
            needed = offset + ((width * 4 + 63) // 64 * 64) * height
            allocation = _Allocation(hip, needed)
            create(1, C.byref(memory))
            if geterror() or not memory.value:
                raise InteropError('glCreateMemoryObjectsEXT failed')
            imp(memory.value, allocation.size, 0x9586, allocation.fd.value)
            # Valid Mesa import dispatch consumes the fd even if backing import fails.
            allocation.fd.value = -1
            if geterror():
                raise InteropError('glImportMemoryFdEXT failed')
            gen(1, C.byref(texture))
            bind(0x0DE1, texture.value)
            egl.gl('glTexParameteri', None, C.c_uint, C.c_uint, C.c_int)(0x0DE1, 0x2801, 0x2600)
            storage(0x0DE1, 1, 0x8058, width, height, memory.value, offset)
            if geterror():
                raise InteropError('glTexStorageMem2DEXT failed')
            result = cls.from_gl(egl, texture.value, keeper=egl.keeper)
            result._owned = True
            texture.value = 0
            return result
        finally:
            bind(0x0DE1, previous.value)
            if texture.value:
                delete_tex(1, C.byref(texture))
            if memory.value:
                delete_mem(1, C.byref(memory))
            if allocation is not None:
                allocation.close()

    def _check(self):
        if self._closed:
            raise InteropError('texture owner is closed')
        if threading.get_ident() != self._thread:
            raise InteropError('ownership transitions must run on the creating thread')
        self.egl.current()

    def _validate_stream(self, stream):
        import torch
        if not isinstance(stream, torch.cuda.Stream):
            raise TypeError('an ordinary torch.cuda.Stream is required')
        if stream.cuda_stream in (0, 1, 2) or stream.device.index != self.egl.hip.device:
            raise InteropError('default/sentinel or wrong-device stream is unsupported')

    def release(self, stream):
        """Submit preceding GL users and enqueue a consumer-stream wait (no CPU wait)."""
        self._check()
        self._validate_stream(stream)
        if self._external:
            raise InteropError('already released; acquire before another release')
        self.egl.request(self.texture, self.level, 2, stream)
        self._stream, self._external = stream, True
        return self

    def acquire(self, stream):
        """Order subsequent GL work after this producer stream (no CPU wait)."""
        self._check()
        self._validate_stream(stream)
        if not self._external or stream.cuda_stream != self._stream.cuda_stream:
            raise InteropError('acquire requires the stream of the active release epoch')
        self.egl.request(self.texture, self.level, 1, stream)
        self._external = False

    def __dlpack_device__(self):
        return (10, self.egl.hip.device)  # kDLROCM, logical PyTorch device index.

    def __dlpack__(self, stream=None):
        self._check()
        if not self._external or stream != self._stream.cuda_stream:
            raise InteropError('release first, then consume inside torch.cuda.stream(released_stream)')
        ndim = len(self.shape)
        shape = (C.c_int64 * ndim)(*self.shape)
        strides = (C.c_int64 * ndim)(*self.strides)
        # PyTorch 2.8 ignores legacy DLPack byte_offset. Apply the queried
        # allocation offset to data (permitted by DLPack), preserving it in
        # layout metadata and preserving the real element strides; no copy.
        managed = _Managed(_Tensor(self.mapping.address.value + self.layout.allocation_offset,
                           _Device(*self.__dlpack_device__()),
                           ndim, _DType(*self._dtype, 1), shape, strides, 0), None, _delete)
        key = C.addressof(managed)
        managed.manager_ctx = key
        _live[key] = (self, managed, shape, strides)
        self._consumers += 1
        try:
            return _new(key, b'dltensor', _capsule_delete)
        except BaseException:
            _delete(C.pointer(managed))
            raise

    def close(self):
        """Close only after deleting all tensors/aliases; idempotent on success."""
        if self._closed:
            return
        self._check()
        if self._consumers:
            raise InteropError('delete all DLPack tensors and aliases before closing')
        if self._external:
            self.acquire(self._stream)
        self.mapping.close()
        if self._owned:
            name = C.c_uint(self.texture)
            self.egl.gl('glDeleteTextures', None, C.c_int, C.POINTER(C.c_uint))(1, C.byref(name))
            self._owned = False
        self._closed = True
        self.keeper = None
        self._stream = None

    def __del__(self):
        # Normal last-tensor deletion on the owning EGL thread also closes
        # helper-created GL storage. Foreign-thread/non-current destruction
        # cannot safely issue GL: explicit close is required in that case.
        if hasattr(self, '_closed') and not self._closed:
            try:
                self.close()
            except Exception:
                import warnings
                warnings.warn('Texture was not closed with its EGL context current',
                              ResourceWarning)
