# rocRender

rocRender is a Vulkan and OpenGL driver for AMD Instinct GPUs.

rocRender implements the full graphics pipeline, including ray tracing, in GPU
compute, so standard Vulkan and OpenGL applications run unmodified and
GPU-accelerated on Instinct GPUs. That brings graphics workloads such as
simulation, visualization, offline or remote rendering, and game engines to
the same datacenter GPUs.

rocRender is a fork of [Mesa](https://mesa3d.org) 26.2.3, the open-source 3D
graphics library. Its drivers are named `instinct`.

## Highlights

- **Vulkan 1.4** with graphics, compute and ray tracing (ray-tracing
  pipelines, acceleration structures, ray queries), and **OpenGL 4.5 /
  OpenGL ES 3.2**.
- **Fast:** on one MI325X, path tracing runs about 20x faster and
  rasterization about 7x faster than Mesa's CPU renderers on 32 cores.
- **Runs real applications unmodified:** Unreal Engine 5, Filament, Nyx, and
  simulators such as SAPIEN, Genesis, MuJoCo, Newton and Chrono.
- **Supported GPUs:** MI300-series (gfx942), MI355X (gfx950) and MI450-series
  (gfx1250).

## Build and install

Build the Vulkan and OpenGL drivers, together with their CPU references
(lavapipe and llvmpipe), into a private prefix so they do not replace the
system Mesa:

```sh
prefix="$HOME/.local/opt/mesa-instinct"
meson setup build-instinct --prefix="$prefix" --libdir=lib \
  -Dvulkan-drivers=instinct,swrast -Dgallium-drivers=instinct,llvmpipe \
  -Degl=enabled -Dgbm=enabled -Dglvnd=enabled \
  -Dglvnd-vendor-name=instinct -Dglx=dri \
  -Dplatforms=x11,wayland -Dllvm=enabled -Dmesa-clc=system \
  -Dgallium-rusticl=false -Dgallium-va=disabled -Dbuild-tests=true
meson compile -C build-instinct
meson install -C build-instinct
```

ROCm's HIP runtime and hipRTC are loaded at runtime, so building needs no ROCm
headers. At runtime, the user needs access to `/dev/kfd` and the GPU render
nodes. See [`docs/drivers/instinct.rst`](docs/drivers/instinct.rst) for build
dependencies.

## Usage

Vulkan applications select the driver through the Vulkan loader:

```sh
export VK_DRIVER_FILES="$prefix/share/vulkan/icd.d/instinct_icd.x86_64.json"
export HIP_VISIBLE_DEVICES=0  # pick the GPU
```

OpenGL applications select it through GLVND, without code changes:

```sh
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$prefix/share/glvnd/egl_vendor.d/50_instinct.json"
export __GLX_VENDOR_LIBRARY_NAME=instinct
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=instinct  # or llvmpipe
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl               # Python apps
```

`LIBGL_ALWAYS_SOFTWARE` only selects Mesa's software loader path; rendering
still runs on the GPU. Use `lvp_icd.x86_64.json` or `GALLIUM_DRIVER=llvmpipe`
from the same prefix to compare against the CPU renderers.

## Documentation

[`docs/drivers/instinct.rst`](docs/drivers/instinct.rst) covers how the driver
works, PyTorch memory interoperability, native batched rendering, profiling,
and current limitations.

## Support and contributing

rocRender is maintained by AMD's Efficient-GenAI team (see
[`.github/CODEOWNERS`](.github/CODEOWNERS)). Report bugs and ask questions
through [GitHub issues](https://github.com/AMD-AGI/rocRender/issues). See
[`CONTRIBUTING.md`](CONTRIBUTING.md) for how to contribute, and
[`SECURITY.md`](SECURITY.md) for reporting security vulnerabilities.

## License

rocRender is licensed under the MIT License; see [`LICENSE`](LICENSE). As in
upstream Mesa, individual files may carry other licenses, identified by their
`SPDX-License-Identifier` tags. The full license texts are in `licenses/`, and
[`docs/license.rst`](docs/license.rst) lists the licenses of Mesa's components.
