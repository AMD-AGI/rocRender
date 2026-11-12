#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Report the renderer actually selected by the installed GLVND/EGL stack."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path


def probe():
    egl = C.CDLL("libEGL.so.1")
    ptr, integer = C.c_void_p, C.c_int
    signatures = {
        "eglGetDisplay": (ptr, [ptr]),
        "eglInitialize": (integer, [ptr, C.POINTER(integer), C.POINTER(integer)]),
        "eglBindAPI": (integer, [integer]),
        "eglChooseConfig": (integer, [ptr, C.POINTER(integer), C.POINTER(ptr), integer, C.POINTER(integer)]),
        "eglCreatePbufferSurface": (ptr, [ptr, ptr, C.POINTER(integer)]),
        "eglCreateContext": (ptr, [ptr, ptr, ptr, C.POINTER(integer)]),
        "eglMakeCurrent": (integer, [ptr, ptr, ptr, ptr]),
        "eglDestroyContext": (integer, [ptr, ptr]),
        "eglDestroySurface": (integer, [ptr, ptr]),
        "eglTerminate": (integer, [ptr]),
        "eglGetError": (integer, []),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(egl, name)
        fn.restype, fn.argtypes = result, args

    def checked(value, operation):
        if not value:
            raise RuntimeError(f"{operation}: EGL error {egl.eglGetError():#x}")
        return value

    display = checked(egl.eglGetDisplay(None), "eglGetDisplay")
    major, minor, count, config = integer(), integer(), integer(), ptr()
    surface = context = None
    checked(egl.eglInitialize(display, C.byref(major), C.byref(minor)), "eglInitialize")
    try:
        checked(egl.eglBindAPI(0x30A2), "eglBindAPI(OpenGL)")
        attrs = (integer * 15)(0x3033, 1, 0x3040, 8, 0x3024, 8, 0x3023, 8,
                               0x3022, 8, 0x3021, 8, 0x3025, 24, 0x3038)
        checked(egl.eglChooseConfig(display, attrs, C.byref(config), 1, C.byref(count)), "eglChooseConfig")
        checked(count.value, "no pbuffer configuration")
        surface = checked(egl.eglCreatePbufferSurface(display, config,
                          (integer * 5)(0x3057, 64, 0x3056, 64, 0x3038)), "eglCreatePbufferSurface")
        context = checked(egl.eglCreateContext(display, config, None,
                          (integer * 7)(0x3098, 4, 0x30FB, 5, 0x30FD, 1, 0x3038)), "eglCreateContext(4.5 core)")
        checked(egl.eglMakeCurrent(display, surface, surface, context), "eglMakeCurrent")
        gl = C.CDLL("libGL.so.1")
        gl.glGetString.argtypes, gl.glGetString.restype = [C.c_uint], C.c_char_p
        def string(token):
            value = gl.glGetString(token)
            if not value:
                raise RuntimeError(f"glGetString({token:#x}) returned NULL")
            return value.decode()
        result = {"renderer": string(0x1F01), "vendor": string(0x1F00),
                  "version": string(0x1F02), "egl_version": f"{major.value}.{minor.value}"}
        # Inspect the runtime already loaded by the driver; never load a second
        # HIP runtime just to collect metadata.
        paths = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                 if "/libamdhip64.so" in line}
        result["hip_runtimes"] = []
        for path in sorted(paths):
            hip = C.CDLL(path, mode=os.RTLD_NOLOAD)
            hip.hipRuntimeGetVersion.argtypes = [C.POINTER(integer)]
            hip.hipRuntimeGetVersion.restype = integer
            version = integer()
            checked(hip.hipRuntimeGetVersion(C.byref(version)) == 0, "hipRuntimeGetVersion")
            with Path(path).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            result["hip_runtimes"].append({"path": path, "version": version.value, "sha256": digest})
        return result
    finally:
        egl.eglMakeCurrent(display, None, None, None)
        if context:
            egl.eglDestroyContext(display, context)
        if surface:
            egl.eglDestroySurface(display, surface)
        egl.eglTerminate(display)


if __name__ == "__main__":
    print(json.dumps(probe()), flush=True)
