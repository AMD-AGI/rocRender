"""Native Gallium scene recorder with the existing HIP-VMM/DLPack helper.

No EGL/GL context is used. Load the installed libgallium containing instinct.
Initialize ROCm PyTorch first. Mesh vertices are contiguous float32 [V,12]
(position3, normal3, uv2, color4), indices uint32 triangle lists. Scene and
camera arrays below directly mirror instinct_batch.h; resources are shared.
output() preserves the RGBA8-only v1 contract. render_output() additionally
produces float32 GL window depth and uint32 instance IDs in the same pass,
with padded bottom-up rows. PBR/shadows and metric depth conversion are absent.
"""
import ctypes as C
import os
import threading
from instinct_interop import Texture, InteropError, _Hip, _Mapping, _Allocation, _Request


class Vertex(C.Structure):
    _fields_ = [('position', C.c_float * 3), ('normal', C.c_float * 3),
                ('uv', C.c_float * 2), ('color', C.c_float * 4)]


class Material(C.Structure):
    _fields_ = [('color', C.c_float * 4), ('direction', C.c_float * 3),
                ('ambient', C.c_float), ('diffuse', C.c_float), ('texture', C.c_void_p)]


class Instance(C.Structure):
    _fields_ = [('mesh', C.c_void_p), ('material', Material),
                ('model', C.c_float * 16), ('normal', C.c_float * 16)]


class Scene(C.Structure):
    _fields_ = [('instances', C.POINTER(Instance)), ('count', C.c_uint32)]


class Camera(C.Structure):
    _fields_ = [('view_projection', C.c_float * 16), ('clear_color', C.c_float * 4)]


class _Layout(C.Structure):
    _fields_ = [('allocation_offset', C.c_uint64), ('size', C.c_uint64)] + [
        (n, C.c_uint32) for n in ('planes', 'width', 'height', 'channels', 'row_stride', 'plane_stride')]


class _Config(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in ('version', 'size', 'vertex_size', 'material_size',
                                       'instance_size', 'scene_size', 'camera_size', 'layout_size')]


class _OutputDesc(C.Structure):
    _fields_ = [('version', C.c_uint32), ('size', C.c_uint32), ('fd', C.c_int32),
                ('planes', C.c_uint32), ('width', C.c_uint32), ('height', C.c_uint32),
                ('offsets', C.c_uint64 * 3)]


class _RenderDesc(C.Structure):
    _fields_ = [('version', C.c_uint32), ('size', C.c_uint32), ('scenes', C.POINTER(Scene)),
                ('scene_count', C.c_uint32), ('camera_count', C.c_uint32),
                ('cameras', C.POINTER(Camera)), ('instance_ids', C.POINTER(C.POINTER(C.c_uint32)))]


class _CameraGridDesc(C.Structure):
    _fields_ = [('version', C.c_uint32), ('size', C.c_uint32), ('scenes', C.POINTER(Scene)),
                ('scene_count', C.c_uint32), ('camera_count', C.c_uint32),
                ('cameras', C.POINTER(Camera)), ('scene_stride', C.c_uint64),
                ('camera_elements', C.c_uint64), ('instance_ids', C.POINTER(C.POINTER(C.c_uint32)))]


class _Handle:
    def __init__(self, batch, pointer, destroy):
        if not pointer:
            raise InteropError('native resource creation rejected')
        self.batch, self.pointer, self._destroy = batch, pointer, destroy
        batch._children.add(self)

    def close(self):
        if self.pointer:
            self.batch._check()
            self._destroy(self.pointer)
            self.pointer = None
            self.batch._children.remove(self)


class Fence(_Handle):
    def wait(self, timeout_ns=2**64-1):
        self.batch._check()
        if self.batch.lib.instinct_batch_fence_wait(self.pointer, timeout_ns):
            raise InteropError('native fence wait failed or timed out')


class Output(Texture):
    """Reuse Texture's standard DLPack capsule/lifetime protocol, not a new ABI."""
    def _check(self):
        if self._closed:
            raise InteropError('native output is closed')
        self.batch._check()

    def _validate_stream(self, stream):
        # Texture's stream validation only needs egl.hip, supplied by batch.
        super()._validate_stream(stream)

    def release(self, stream):
        self._check()
        self._validate_stream(stream)
        if self._external:
            raise InteropError('already released; acquire before rendering again')
        self.batch._call('instinct_batch_output_stream', self.pointer, 2,
                         stream.cuda_stream, self.batch.hip.identity)
        self._stream, self._external = stream, True
        return self

    def acquire(self, stream):
        self._check()
        self._validate_stream(stream)
        if not self._external or stream.cuda_stream != self._stream.cuda_stream:
            raise InteropError('acquire requires the active release stream')
        self.batch._call('instinct_batch_output_stream', self.pointer, 1,
                         stream.cuda_stream, self.batch.hip.identity)
        self._external = False

    def close(self):
        if self._closed:
            return
        self._check()
        if self._consumers:
            raise InteropError('delete all DLPack tensors and aliases before closing')
        if self._external:
            self.acquire(self._stream)
        self.mapping.close()
        self.batch.lib.instinct_batch_output_destroy(self.pointer)
        self.pointer = None
        self._closed = True
        self.batch._children.remove(self)
        self._stream = None
        self.keeper = None

    def __del__(self):
        if hasattr(self, '_closed') and not self._closed:
            try:
                self.close()
            except Exception:
                pass


class _Plane(Texture):
    """Typed DLPack view pinned to the common render output lifetime/epoch."""
    def _check(self):
        self.owner._check()

    def __dlpack__(self, stream=None):
        # Consume only in the owner's explicit release/acquire epoch.
        self._external, self._stream = self.owner._external, self.owner._stream
        return super().__dlpack__(stream)

    def release(self, stream):
        raise InteropError('release the common output owner, not an individual plane')

    def acquire(self, stream):
        raise InteropError('acquire the common output owner, not an individual plane')

    def close(self):
        raise InteropError('close the common output owner, not an individual plane')

    def __del__(self):
        pass


class RenderOutput(Output):
    """RGBA8, float32 GL window depth, uint32 instance-ID planes, one pass.

    release/acquire applies to all planes together; aliases of any plane retain
    the common owner. Use torch.from_dlpack(output.color/depth/segmentation).
    """
    def __dlpack__(self, stream=None):
        self._check()
        raise InteropError('select output.color, output.depth or output.segmentation for DLPack')

    def close(self):
        if self._closed:
            return
        if any(plane._consumers for plane in self._planes):
            raise InteropError('delete aliases of every output plane before closing')
        super().close()


class Batch:
    def __init__(self, library, *, device=None):
        import torch
        self.hip = _Hip(torch.cuda.current_device() if device is None else device)
        self._thread = threading.get_ident()
        self._children = set()
        self.lib = C.CDLL(os.fspath(library))
        ptr, u32, u64 = C.c_void_p, C.c_uint32, C.c_uint64
        signatures = {
            'create': (ptr, [C.POINTER(_Config)]), 'destroy': (None, [ptr]),
            'mesh_create': (ptr, [ptr, ptr, u32, ptr, u32]), 'mesh_destroy': (None, [ptr]),
            'texture_create': (ptr, [ptr, u32, u32, ptr, u32]), 'texture_destroy': (None, [ptr]),
            'output_import': (ptr, [ptr, C.c_int, u64, u32, u32, u32]),
            'output_layout': (C.c_int, [ptr, C.POINTER(_Layout)]), 'output_destroy': (None, [ptr]),
            'render': (C.c_int, [ptr, C.POINTER(Scene), u32, C.POINTER(Camera), u32, ptr, C.POINTER(ptr)]),
            'fence_wait': (C.c_int, [ptr, u64]), 'fence_destroy': (None, [ptr]),
            'output_stream': (C.c_int, [ptr, u32, u64, u64]),
            'output_import_planes': (ptr, [ptr, C.POINTER(_OutputDesc)]),
            'output_plane_layout': (C.c_int, [ptr, u32, C.POINTER(_Layout)]),
            'render_planes': (C.c_int, [ptr, C.POINTER(_RenderDesc), ptr, C.POINTER(ptr)]),
            'render_grid': (C.c_int, [ptr, C.POINTER(_CameraGridDesc), ptr, C.POINTER(ptr)]),
        }
        for name, (result, args) in signatures.items():
            fn = getattr(self.lib, 'instinct_batch_' + name)
            fn.restype, fn.argtypes = result, args
        config = _Config(1, C.sizeof(_Config), *[C.sizeof(t) for t in
                         (Vertex, Material, Instance, Scene, Camera, _Layout)])
        with torch.cuda.device(self.hip.device):
            self.pointer = self.lib.instinct_batch_create(C.byref(config))
        if not self.pointer:
            raise InteropError('native batch creation / ABI validation failed')

    def _check(self):
        if not self.pointer or threading.get_ident() != self._thread:
            raise InteropError('batch must be live and used on its creating thread')
        import torch
        if torch.cuda.current_device() != self.hip.device:
            raise InteropError('select the batch HIP device before native calls')

    def _call(self, name, *args):
        self._check()
        if getattr(self.lib, name)(*args):
            raise InteropError(f'{name} rejected request')

    def mesh(self, vertices, indices):
        """Upload immutable shared CPU numpy arrays once (not once per camera)."""
        import numpy as np
        self._check()
        v = np.ascontiguousarray(vertices, dtype=np.float32)
        i = np.ascontiguousarray(indices, dtype=np.uint32)
        if v.ndim != 2 or v.shape[1] != 12 or i.ndim != 1 or not np.isfinite(v).all():
            raise ValueError('finite [V,12] vertices and flat uint32 indices required')
        p = self.lib.instinct_batch_mesh_create(self.pointer, v.ctypes.data, len(v), i.ctypes.data, len(i))
        return _Handle(self, p, self.lib.instinct_batch_mesh_destroy)

    def texture(self, rgba):
        import numpy as np
        self._check()
        a = np.ascontiguousarray(rgba, dtype=np.uint8)
        if a.ndim != 3 or a.shape[2] != 4:
            raise ValueError('RGBA8 [H,W,4] required')
        p = self.lib.instinct_batch_texture_create(self.pointer, a.shape[1], a.shape[0], a.ctypes.data, a.strides[0])
        return _Handle(self, p, self.lib.instinct_batch_texture_destroy)

    def output(self, planes, width, height, *, offset=256):
        self._check()
        if not (0 < planes < 2**32 and 0 < width <= 4096 and 0 < height <= 4096 and
                0 <= offset < 2**63 and offset % 64 == 0):
            raise ValueError('positive dimensions and a nonnegative aligned offset required')
        needed = offset + planes * ((width * 4 + 63) // 64 * 64) * height
        with _Allocation(self.hip, needed) as allocation:
            p = self.lib.instinct_batch_output_import(self.pointer, allocation.fd.value, offset, planes, width, height)
            if not p:
                raise InteropError('native VMM output import rejected')
            try:
                layout = _Layout()
                self._call('instinct_batch_output_layout', p, C.byref(layout))
                mapping = _Mapping(self.hip, allocation.fd.value)
                if layout.allocation_offset + layout.size > mapping.size:
                    mapping.close()
                    raise InteropError('native layout exceeds HIP allocation')
            except BaseException:
                self.lib.instinct_batch_output_destroy(p)
                raise
        o = Output()
        o.batch, o.egl, o.keeper, o.pointer = self, self, self, p
        o.mapping = mapping
        o.layout = _Request(allocation_offset=layout.allocation_offset, size=layout.size,
                            row_stride=layout.row_stride, layer_stride=layout.plane_stride, sample_count=1)
        o.shape = (planes, height, width, 4)
        o.strides = (layout.plane_stride, layout.row_stride, 4, 1)
        o._dtype = (1, 8)
        o._consumers, o._closed, o._external = 0, False, False
        o._stream, o._owned = None, False
        o._thread = self._thread
        self._children.add(o)
        return o

    def render_output(self, planes, width, height, *, offset=256):
        """Allocate one VMM mapping with disjoint color/depth/segmentation regions."""
        self._check()
        if not (0 < planes < 2**32 and 0 < width <= 4096 and 0 < height <= 4096 and
                0 <= offset < 2**63 and offset % 64 == 0):
            raise ValueError('positive dimensions and a nonnegative aligned offset required')
        size = planes * ((width * 4 + 63) // 64 * 64) * height
        offsets = (C.c_uint64 * 3)(offset, offset + size, offset + 2 * size)
        with _Allocation(self.hip, offset + 3 * size) as allocation:
            desc = _OutputDesc(1, C.sizeof(_OutputDesc), allocation.fd.value, planes, width, height, offsets)
            p = self.lib.instinct_batch_output_import_planes(self.pointer, C.byref(desc))
            if not p:
                raise InteropError('native typed VMM output import rejected')
            mapping = None
            try:
                layouts = []
                for kind in range(3):
                    layout = _Layout()
                    self._call('instinct_batch_output_plane_layout', p, kind, C.byref(layout))
                    layouts.append(layout)
                mapping = _Mapping(self.hip, allocation.fd.value)
                if any(l.allocation_offset + l.size > mapping.size for l in layouts):
                    raise InteropError('typed native layout exceeds HIP allocation')
            except BaseException:
                if mapping is not None:
                    mapping.close()
                self.lib.instinct_batch_output_destroy(p)
                raise
        out = RenderOutput()
        out.batch, out.egl, out.keeper, out.pointer = self, self, self, p
        out.mapping = mapping
        out._consumers, out._closed, out._external = 0, False, False
        out._stream, out._owned, out._thread = None, False, self._thread
        views = []
        for kind, (layout, channels, itemsize, code) in enumerate(zip(layouts, (4,1,1), (1,4,4), (1,2,1))):
            view = _Plane()
            view.owner, view.egl, view.keeper = out, self, out
            view.mapping = mapping
            view.layout = _Request(allocation_offset=layout.allocation_offset, size=layout.size,
                                  row_stride=layout.row_stride, layer_stride=layout.plane_stride, sample_count=1)
            view.shape = (planes, height, width, channels)
            view.strides = (layout.plane_stride // itemsize, layout.row_stride // itemsize, channels, 1)
            view._dtype = (code, itemsize * 8)
            view._consumers, view._closed, view._external = 0, False, False
            view._stream = None
            views.append(view)
        out._planes = views
        out.color, out.depth, out.segmentation = views
        self._children.add(out)
        return out

    def render(self, scenes, cameras, output, *, instance_ids=None):
        return self._render(scenes, cameras, output, instance_ids)

    def render_grid(self, scenes, cameras, output, *, camera_count, scene_stride=None, instance_ids=None):
        """Scene-major Camera[] with checked element stride/count.

        camera_count is M. scene_stride defaults to M; larger strides permit
        padding between scene rows. Shared meshes/world-light transforms need
        not change when every scene has different camera extrinsics.
        """
        if scene_stride is None:
            scene_stride = camera_count
        if not (0 < int(camera_count) < 2**32 and int(camera_count) <= int(scene_stride) < 2**64):
            raise ValueError('positive camera count and scene stride >= camera count required')
        if not len(scenes) or (len(scenes) - 1) * scene_stride + camera_count > len(cameras):
            raise ValueError('camera array does not cover the scene-major grid')
        return self._render(scenes, cameras, output, instance_ids, camera_count, scene_stride)

    def _render(self, scenes, cameras, output, instance_ids, camera_count=None, scene_stride=None):
        """Pass ctypes Scene[] and Camera[]; retain instance arrays during this call.

        Handles in instances are .pointer of mesh()/texture() owners. The caller
        must keep those owners alive until recording returns. Output tensors
        may persist across frames, but acquire the same consumer stream first.
        """
        self._check()
        if output.batch is not self or output._closed or output._external:
            raise InteropError('output must belong to batch and be acquired')
        fence = C.c_void_p()
        ids = None
        storage = []
        if instance_ids is not None:
            if not isinstance(output, RenderOutput):
                raise ValueError('instance IDs require render_output()')
            if len(instance_ids) != len(scenes):
                raise ValueError('one instance-ID list per scene required')
            for scene, values in zip(scenes, instance_ids):
                if len(values) != scene.count or any(not 0 <= int(v) < 2**32 for v in values):
                    raise ValueError('one uint32 instance ID per scene instance required')
                storage.append((C.c_uint32 * len(values))(*values))
            ids = (C.POINTER(C.c_uint32) * len(storage))(*[C.cast(a, C.POINTER(C.c_uint32)) for a in storage])
        if scene_stride is not None:
            desc = _CameraGridDesc(1, C.sizeof(_CameraGridDesc), scenes, len(scenes), camera_count,
                                   cameras, scene_stride, len(cameras), ids)
            self._call('instinct_batch_render_grid', self.pointer, C.byref(desc), output.pointer, C.byref(fence))
        elif isinstance(output, RenderOutput):
            desc = _RenderDesc(1, C.sizeof(_RenderDesc), scenes, len(scenes), len(cameras), cameras, ids)
            self._call('instinct_batch_render_planes', self.pointer, C.byref(desc), output.pointer, C.byref(fence))
        else:
            self._call('instinct_batch_render', self.pointer, scenes, len(scenes), cameras,
                       len(cameras), output.pointer, C.byref(fence))
        return Fence(self, fence.value, self.lib.instinct_batch_fence_destroy)

    def close(self):
        self._check()
        if self._children:
            raise InteropError('close meshes, textures, outputs and fences before batch')
        self.lib.instinct_batch_destroy(self.pointer)
        self.pointer = None
