#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Installed EGL/MuJoCo smoke test; select the driver before launching Python.

Requires an installed Instinct EGL vendor, ROCm HIP/hipRTC, MuJoCo 3.3.7,
NumPy and PyOpenGL. Checks native driver identity, color,
finite depth, non-power-of-two extents, MSAA and repeated frames/shutdown.
This is an execution regression check, not an image-conformance test.

Example (run from the Mesa workspace with an existing install directory):
  MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
    GALLIUM_DRIVER=instinct LD_LIBRARY_PATH=/path/to/install/lib:/opt/rocm/lib \
    LIBGL_DRIVERS_PATH=/path/to/install/lib/dri \
    __EGL_VENDOR_LIBRARY_FILENAMES=/path/to/install/share/glvnd/egl_vendor.d/50_instinct.json \
    python3 src/gallium/drivers/instinct/ci/gpu-smoke.py

Select the installed EGL vendor before launching Python. No GL/GLSL version
overrides are needed.
"""
import numpy as np
import mujoco
from OpenGL import GL

model = mujoco.MjModel.from_xml_string('''<mujoco>
<visual><quality offsamples="4"/></visual>
<worldbody><light pos="0 -2 4"/>
<geom type="plane" size="2 2 .1"/>
<geom type="sphere" pos="0 0 .5" size=".4" rgba="1 .1 .1 1"/>
</worldbody></mujoco>''')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
for width, height in ((128, 128), (130, 98)):
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        identity = GL.glGetString(GL.GL_RENDERER).decode()
        assert "instinct (HIP gfx" in identity, identity
        for _ in range(3):
            renderer.update_scene(data)
            image = renderer.render()
            assert image.shape == (height, width, 3)
            assert image.std() > 10, "blank color output"
        renderer.enable_depth_rendering()
        depth = renderer.render()
        assert np.isfinite(depth).all() and depth.min() < depth.max()
        print(identity, width, height, "PASS", flush=True)
print("PASS context recreation and shutdown", flush=True)
