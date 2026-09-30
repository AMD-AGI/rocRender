Instinct
========

Instinct is an experimental Gallium driver for AMD Instinct MI355X (gfx950).
It uses HIP compute kernels for rendering and compiles NIR shaders through
hipRTC. Fixed kernels are maintained as ``.hip`` source files; Mesa's build
embeds them in generated headers so installed drivers need no source files.
It is not conformant. MuJoCo classic scenes run through EGL, but image and depth
comparisons still have unresolved differences. Genesis and Newton require
higher GL versions than the driver currently provides.
The implementation includes deferred rendering, tiled primitive bins, texture
sampling and four-sample rendering. Unsupported operations fail explicitly.

Build and install
-----------------

Build with Mesa's normal Meson workflow. ROCm's HIP runtime and hipRTC are
loaded at runtime; LLVM and the ROCm development headers are not needed to
build this driver. The runtime libraries must be discoverable by the dynamic
loader, and the user must have access to ``/dev/kfd`` and the GPU render nodes.

Use a private prefix and GLVND vendor name to avoid replacing system Mesa::

   prefix="$HOME/.local/opt/mesa-instinct"
   meson setup build-instinct --prefix="$prefix" --libdir=lib \
     -Dgallium-drivers=instinct -Dvulkan-drivers= \
     -Degl=enabled -Dgbm=enabled -Dglvnd=enabled \
     -Dglvnd-vendor-name=instinct -Dglx=disabled \
     -Dplatforms=x11,wayland -Dllvm=disabled \
     -Dgallium-rusticl=false -Dgallium-va=disabled
   meson compile -C build-instinct
   meson install -C build-instinct

Select the installed EGL vendor for one application process::

   export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   export __EGL_VENDOR_LIBRARY_FILENAMES="$prefix/share/glvnd/egl_vendor.d/50_instinct.json"
   export LIBGL_ALWAYS_SOFTWARE=1
   export GALLIUM_DRIVER=instinct

``LIBGL_ALWAYS_SOFTWARE`` selects Mesa's software-loader path; rendering still
executes HIP kernels on the GPU. ``HIP_VISIBLE_DEVICES`` selects the HIP device.
The driver reuses an already loaded HIP runtime, including one loaded by
PyTorch, rather than loading a second copy.

Python applications
-------------------

Applications use their existing OpenGL renderer and system GLVND libraries;
there is no replacement Python renderer package or ``libOpenGL`` symlink.
Set ``MUJOCO_GL=egl`` for MuJoCo or ``PYOPENGL_PLATFORM=egl`` for PyOpenGL-based
applications before importing them. These settings select the intended loading
path, but do not imply that their rendering features are implemented.

The private-prefix GLVND path has been tested with PyOpenGL: EGL initialization,
color clear/readback and an interpolated triangle use the instinct driver.
The same checks also pass after importing ROCm PyTorch, with exactly one HIP
runtime loaded; this does not establish GL tensor-memory interop.
The existing piglit ``gl-1.0-scissor-clear``, ``gl-1.0-scissor-depth-clear``,
``depthrange-clear`` and ``dlist-clear`` tests are the initial regression checks.
Run them with ``PIGLIT_PLATFORM=surfaceless_egl PIGLIT_NO_WINDOW=1``.

Current limitations
-------------------

Resource-backed vertex and index data are fetched on the GPU. Mesa stages client
arrays and translates uncommon vertex formats; common formats are decoded in the
vertex kernel. Clipping/setup run once per primitive; ordered coarse/fine bins
restrict each tile's primitive list. Large primitives are merged in order, and
contiguous bounded batches limit reference storage. Mixed draw/clear commands are
recorded into three reusable frame slots, with one arena upload per submission.
A canonical shader module executes compatible commands in aggregate framebuffer
epochs. Framebuffer changes and resource dependencies split epochs; bounded bin
ranges add launches for large scenes. The complete performance gates remain open.

Sampling supports 1D, 2D, rectangle, 2D-array and nonseamless cube textures in
selected color/depth formats, including mip filtering and shadow comparisons.
Derivatives and implicit mip-dependent sampling with general shader control flow
are explicitly unsupported. Single-target UNORM blending, logic operations,
stencil and legacy alpha testing are supported. Four-sample rendering and Mesa
color/depth resolves are implemented; other sample counts, sample shading,
seamless cube filtering and broader GL/GLES features remain pending.

Non-power-of-two dimensions are supported by the implemented texture targets.
Mesa consequently exposes OpenGL 2.0 and OpenGL ES 2.0 contexts; these version
strings do not establish conformance or support for every feature of those APIs.
Unsupported rendering operations still fail explicitly.
