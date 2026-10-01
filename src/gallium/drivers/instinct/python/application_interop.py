# SPDX-License-Identifier: MIT
"""Pinned application RGB -> GPU blit -> HIP VMM -> DLPack adapters.

These use the actual MuJoCo mjr renderer and Genesis camera/rasterizer. The
ordinary application FBO is NOT exported: one GPU color blit/resolve copies it
into Texture.rgba8 storage. Only that storage -> PyTorch step is zero-copy.
No CPU image readback/upload, replacement renderer, or dependency installation.

Call render(), then texture.release(stream), consume with torch.from_dlpack
inside torch.cuda.stream(stream), and texture.acquire(stream) before render().
Aliases retain Texture's EGL/context keeper. Delete every alias and close the
adapter with the context current BEFORE destroying the application scene.
Output is pitched uint8 HWC RGBA with GL bottom-up rows; RGB is [..., :3].
"""
import ctypes as C
from importlib.metadata import version

from instinct_interop import EGLInterop, InteropError, Texture


def require_version(distribution, expected):
    actual = version(distribution)
    if actual != expected:
        raise InteropError(f'{distribution} {expected} required, found {actual}')


class ColorBlit:
    """Own only the VMM destination and FBO, not the application's renderer."""
    def __init__(self, egl, width, height):
        self.egl = egl
        self.texture = Texture.rgba8(egl, width, height)
        self.framebuffer = C.c_uint()
        self.get = egl.gl('glGetIntegerv', None, C.c_uint, C.POINTER(C.c_int))
        self.bind = egl.gl('glBindFramebuffer', None, C.c_uint, C.c_uint)
        self.read_buffer = egl.gl('glReadBuffer', None, C.c_uint)
        self.error = egl.gl('glGetError', C.c_uint)
        self.delete = egl.gl('glDeleteFramebuffers', None, C.c_int, C.POINTER(C.c_uint))
        previous = self.integer(0x8CA6)  # GL_DRAW_FRAMEBUFFER_BINDING
        try:
            egl.gl('glGenFramebuffers', None, C.c_int, C.POINTER(C.c_uint))(1, C.byref(self.framebuffer))
            self.bind(0x8CA9, self.framebuffer.value)
            egl.gl('glFramebufferTexture2D', None, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int)(
                0x8CA9, 0x8CE0, 0x0DE1, self.texture.texture, 0)
            egl.gl('glDrawBuffer', None, C.c_uint)(0x8CE0)
            status = egl.gl('glCheckFramebufferStatus', C.c_uint, C.c_uint)(0x8CA9)
            if status != 0x8CD5 or self.error():
                raise InteropError('VMM color framebuffer is incomplete')
        except BaseException:
            self.close()
            raise
        finally:
            self.bind(0x8CA9, previous)

    def integer(self, name):
        value = C.c_int()
        self.get(name, C.byref(value))
        return value.value

    def copy(self, source, width, height):
        self.texture._check()
        if self.texture._external:
            raise InteropError('acquire the tensor stream before another GPU blit')
        if (height, width, 4) != self.texture.shape or not source:
            raise InteropError('source FBO and dimensions must match the color destination')
        if self.error():
            raise InteropError('pre-existing GL error before application blit')
        read, draw = self.integer(0x8CAA), self.integer(0x8CA6)
        self.bind(0x8CA8, source)
        selection = self.integer(0x0C02)  # Read-buffer selection belongs to source FBO.
        enabled = self.egl.gl('glIsEnabled', C.c_ubyte, C.c_uint)(0x0C11)
        try:
            # Scissor clips blits; renderer viewport/scissor must not crop output.
            self.egl.gl('glDisable', None, C.c_uint)(0x0C11)
            self.read_buffer(0x8CE0)
            self.bind(0x8CA9, self.framebuffer.value)
            self.egl.gl('glBlitFramebuffer', None, *([C.c_int] * 8), C.c_uint, C.c_uint)(
                0, 0, width, height, 0, 0, width, height, 0x4000, 0x2600)
            if self.error():
                raise InteropError('application FBO -> VMM GPU color blit failed')
        finally:
            if enabled:
                self.egl.gl('glEnable', None, C.c_uint)(0x0C11)
            self.read_buffer(selection)
            self.bind(0x8CA8, read)
            self.bind(0x8CA9, draw)

    def close(self):
        # Texture.close rejects live consumers before any destination is deleted.
        self.texture.close()
        if self.framebuffer.value:
            self.delete(1, C.byref(self.framebuffer))
            self.framebuffer.value = 0


class MuJoCoRGB:
    """MuJoCo 3.3.7 public mjv/mjr renderer, using its ordinary offFBO.

    GLContext, MjvScene, MjrContext and offFBO are public MuJoCo APIs. Calling
    mjr_render rather than Renderer.render avoids the latter's CPU readPixels.
    Camera is a public MjvCamera (fixed or free); this adapter does not simulate.
    """
    def __init__(self, model, *, width, height, egl_library):
        require_version('mujoco', '3.3.7')
        import os
        if os.environ.get('MUJOCO_GL') != 'egl':
            raise InteropError('set MUJOCO_GL=egl before importing MuJoCo')
        if width <= 0 or height <= 0:
            raise ValueError('positive output dimensions required')
        import torch
        torch.empty(0, device='cuda')  # Initialize the sole Torch HIP runtime first.
        import mujoco as mj
        self.mj, self.model = mj, model
        self.gl_context = mj.GLContext(width, height)
        self.gl_context.make_current()
        self.mjr = None
        self.output = None
        try:
            self.mjr = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)
            mj.mjr_resizeOffscreen(width, height, self.mjr)
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.mjr)
            self.scene = mj.MjvScene(model, maxgeom=10000)
            self.option = mj.MjvOption()
            self.rect = mj.MjrRect(0, 0, width, height)
            egl = EGLInterop(egl_library, keeper=(self.gl_context, self.mjr))
            self.output = ColorBlit(egl, width, height)
        except BaseException:
            self.close()
            raise

    @property
    def texture(self):
        return self.output.texture

    def render(self, data, camera):
        self.gl_context.make_current()
        self.texture._check()
        if self.texture._external:
            raise InteropError('acquire before rendering another MuJoCo frame')
        mj = self.mj
        mj.mjv_updateScene(self.model, data, self.option, None, camera,
                          mj.mjtCatBit.mjCAT_ALL, self.scene)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.mjr)
        mj.mjr_render(self.rect, self.scene, self.mjr)
        # Direct MSAA -> single-sample blit resolves on the GPU. No readPixels.
        self.output.copy(self.mjr.offFBO, self.rect.width, self.rect.height)
        return self.texture

    def close(self):
        if self.gl_context is None:
            return
        self.gl_context.make_current()
        if self.output is not None:
            self.output.close()
            self.output = None
        if self.mjr is not None:
            self.mjr.free()
            self.mjr = None
        self.gl_context.free()
        self.gl_context = None


class GenesisRGB:
    """Genesis 1.4.2 actual Camera.render with a pinned readback-boundary hook.

    Camera.render has no public no-readback/FBO API. This adapter temporarily
    replaces ONLY this camera target's _read_main_framebuffer callback with a
    GPU blit from _main_fb_ms (ordinary RGB's multisample FBO). All scene updates,
    lighting, materials and draws remain Genesis's renderer. Restore the hook
    even on error. No global monkeypatch, shader change or package modification.
    Supported: headless Rasterizer, one nonsplit camera, GUI=False, dpscale=1.
    RGB only: not depth, segmentation, RayTracer or BatchRenderer.
    """
    def __init__(self, scene, camera, *, egl_library):
        require_version('genesis-world', '1.4.2')
        if (camera._batch_renderer is not None or camera._raytracer is not None or
                camera._GUI or camera._is_batched):
            raise InteropError('headless, nonsplit Genesis Rasterizer camera required')
        rasterizer = camera._rasterizer
        if rasterizer is None or not rasterizer._offscreen:
            raise InteropError('Genesis offscreen renderer required')
        self.camera, self.offscreen = camera, rasterizer._renderer
        self.target = rasterizer._camera_targets[camera.uid]
        if self.target.dpscale != 1:
            raise InteropError('Genesis dpscale=1 required; no CPU image resizing')
        self.offscreen.make_current()
        try:
            egl = EGLInterop(egl_library, keeper=(scene, camera, self.offscreen))
            self.output = ColorBlit(egl, *camera.res)
        finally:
            self.offscreen.make_uncurrent()

    @property
    def texture(self):
        return self.output.texture

    def make_current(self):
        # Genesis's public make_current is not idempotent. If already current,
        # validate the original EGL context rather than entering it twice.
        if self.offscreen._has_valid_context:
            self.texture._check()
        else:
            self.offscreen.make_current()

    def render(self):
        # Same thread/context only, as required by Texture's ownership protocol.
        self.make_current()
        try:
            self.texture._check()
            if self.texture._external:
                raise InteropError('acquire before rendering another Genesis frame')
        finally:
            self.offscreen.make_uncurrent()
        target = self.target
        had_instance_hook = '_read_main_framebuffer' in vars(target)
        original = target._read_main_framebuffer
        copied = False

        def gpu_color(scene, flags):
            nonlocal copied
            from genesis.ext.pyrender.constants import RenderFlags
            if flags & (RenderFlags.SEG | RenderFlags.DEPTH_ONLY | RenderFlags.RET_DEPTH | RenderFlags.ENV_SEPARATE):
                raise InteropError('Genesis adapter supports RGB only')
            self.output.copy(target._main_fb_ms, *target._main_fb_dims)
            copied = True
            return (None,)  # Camera.render is used for draws, not CPU images.

        target._read_main_framebuffer = gpu_color
        try:
            self.camera.render(rgb=True, depth=False, segmentation=False,
                               normal=False, force_render=True)
            if not copied:
                raise InteropError('Genesis skipped RGB rendering; no fresh frame exported')
        finally:
            if had_instance_hook:
                target._read_main_framebuffer = original
            else:
                del target._read_main_framebuffer
            # Camera.render unsets EGL; transitions and cleanup need it current.
            self.offscreen.make_current()
        return self.texture

    def close(self):
        if self.output is None:
            return
        self.make_current()
        try:
            self.output.close()
            self.output = None
        finally:
            self.offscreen.make_uncurrent()
