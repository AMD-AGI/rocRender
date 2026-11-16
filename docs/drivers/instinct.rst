InstinctRender
==============

InstinctRender is a Vulkan and OpenGL driver for AMD Instinct GPUs.

AMD Instinct datacenter GPUs are built for compute: they have no rasterizer,
no ROPs, and no ray-tracing or texture units. On these machines, graphics
workloads such as simulation, visualization, offline or remote rendering, or a
game engine fall back to CPU rendering. InstinctRender implements the full
graphics pipeline, including ray tracing, in GPU compute, so standard Vulkan
and OpenGL applications run unmodified on Instinct GPUs.

Highlights
----------

- **Vulkan 1.4** with graphics, compute and ray tracing (ray-tracing
  pipelines, acceleration structures, ray queries), and **OpenGL 4.5 /
  OpenGL ES 3.2**.
- **Fast:** on one MI325X, path tracing runs about 20x faster and
  rasterization about 7x faster than Mesa's CPU renderers on 32 cores.
- **Runs real applications unmodified:** Unreal Engine 5, Filament, Nyx, and
  simulators such as SAPIEN, Genesis, MuJoCo, Newton and Chrono.
- **Supported GPUs:** MI300-series (gfx942), MI355X (gfx950) and MI450-series
  (gfx1250).

How it works
------------

InstinctRender is a Mesa driver: a Vulkan driver (``src/instinct/vulkan``) and
an OpenGL / OpenGL ES Gallium driver (``src/gallium/drivers/instinct``) that
share a common backend (``src/instinct``).

Shaders: Mesa's front ends translate application shaders (SPIR-V for Vulkan,
GLSL for OpenGL) into NIR, the intermediate representation shared by all Mesa
drivers. InstinctRender translates NIR into HIP C++, and the standard hipRTC
compiler turns that into machine code for the target GPU.

Fixed-function stages: the work that graphics hardware would otherwise do is
implemented as HIP kernels in the driver. That covers clipping, binning,
rasterization, depth testing, blending, texture sampling, and
acceleration-structure build and ray traversal.

Build and install
-----------------

Build the Vulkan and OpenGL drivers together with their CPU references
(lavapipe and llvmpipe) into a private prefix::

   prefix="$HOME/.local/opt/mesa-instinct"
   meson setup build-instinct --prefix="$prefix" --libdir=lib \
     -Dvulkan-drivers=instinct,swrast -Dgallium-drivers=instinct,llvmpipe \
     -Degl=enabled -Dgbm=enabled -Dglvnd=enabled \
     -Dglvnd-vendor-name=instinct -Dglx=dri \
     -Dplatforms=x11,wayland -Dllvm=enabled -Dmesa-clc=system \
     -Dgallium-rusticl=false -Dgallium-va=disabled -Dbuild-tests=true
   meson compile -C build-instinct
   meson install -C build-instinct

Build with Mesa's normal Meson workflow. ROCm's HIP runtime and hipRTC are
loaded at runtime; the driver does not link against ROCm. Shared Mesa tessellation
lowering requires the build-time ``mesa_clc`` and ``vtn_bindgen2`` tools. The
example above uses existing tools on ``PATH``; their runtime dependencies must
also be installed. Building those tools instead requires Mesa's LLVM/Clang and
SPIR-V translator dependencies. ROCm development headers are not required.
A typical distribution build needs a C/C++ compiler, Meson, Ninja, pkg-config,
Python with Mako and PyYAML, Bison, Flex, GLVND, libdrm, Expat, zlib, zstd,
and the development libraries for the selected X11/XCB and Wayland platforms.
Enable LLVM and install its development package to include llvmpipe as a
same-source CPU reference. ``-Dbuild-tests=true`` additionally enables Mesa's
existing unit tests.

At runtime, HIP libraries must be discoverable by the dynamic loader, and the
user must have access to ``/dev/kfd`` and the GPU render nodes. An installation
containing llvmpipe also needs the LLVM shared library used by the build. Check
``ldd`` on the installed vendor libraries and ``libgallium`` in the intended
runtime environment; build-time tool dependencies are not runtime driver
dependencies.

Vulkan applications
-------------------

Point the system Vulkan loader at the installed driver for one process::

   export VK_DRIVER_FILES="$prefix/share/vulkan/icd.d/instinct_icd.x86_64.json"
   export HIP_VISIBLE_DEVICES=0

Use ``lvp_icd.x86_64.json`` from the same prefix to compare against lavapipe on
the CPU.

OpenGL applications
-------------------

Select the installed EGL vendor for one application process::

   export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   export __EGL_VENDOR_LIBRARY_FILENAMES="$prefix/share/glvnd/egl_vendor.d/50_instinct.json"
   export __GLX_VENDOR_LIBRARY_NAME=instinct
   export LIBGL_ALWAYS_SOFTWARE=1
   export MUJOCO_GL=egl
   export GALLIUM_DRIVER=instinct

Use ``GALLIUM_DRIVER=llvmpipe`` for the CPU reference without changing the
prefix, vendor, application or other environment settings. Both drivers are
installed from the same build. No ``LD_PRELOAD``, source-tree ``PYTHONPATH`` or
replacement OpenGL library is needed for normal application rendering.

``LIBGL_ALWAYS_SOFTWARE`` selects Mesa's software-loader path, including its
software EGL device for applications that enumerate devices; it does not force
CPU shading when ``GALLIUM_DRIVER=instinct`` is selected. Rendering still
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

Persistent buffer mapping
-------------------------

Persistent buffer storage uses HIP-mapped, explicitly coherent pinned host
memory shared by CPU maps and the existing GPU executor. Writes do not wait for
unmap uploads; noncoherent persistent requests receive stronger coherent storage.
The capability is advertised only after an allocation, device-alias and map
alignment probe succeeds on the selected runtime/device. Explicit coherence is
used even when ``HIP_HOST_COHERENT=0``.

These buffers trade HBM bandwidth for access to pinned host memory. Ordinary
buffers retain device storage and staging transfers. Synchronized direct maps
conservatively wait the shared stream; applications still need the GL-prescribed
fences and barriers to order accesses while a buffer remains mapped. Imported
HIP VMM memory objects stay device-backed and are not replaced with persistent
host storage, preserving external aliases.

Memory interoperability
-----------------------

On supported HIP runtimes, ``GL_EXT_memory_object_fd`` accepts Linux HIP VMM
allocations exported as POSIX file descriptors. This is not a promise to accept
CUDA, Vulkan or arbitrary dma-buf handles, nor to export arbitrary ``hipMalloc``
allocations. Resource offsets and extents are checked against the actual backing
allocation; textures use linear, sample-interleaved storage.

The installed ``instinct/instinct_interop.h`` describes the driver-data request
for Mesa's existing ``MesaGLInteropEGLExportObject`` interface. It queries mip
layout and orders access between GL and an ordinary HIP stream from the same
runtime and device. Keep the GL object alive during external access. Release GL
ownership before using the storage on a consumer stream, and acquire it before
recording subsequent GL work. Simultaneous unsynchronized writes are not safe.

A small Python helper lives in ``src/gallium/drivers/instinct/python``. Add that
source directory to ``PYTHONPATH`` and initialize ROCm PyTorch before creating
the normal EGL renderer. ``EGLInterop`` takes the actual vendor EGL library and
an object retaining the EGL context. ``Texture.rgba8`` creates a VMM-backed color
attachment for the application's usual FBO; ``Texture.from_gl`` wraps existing
supported VMM-backed storage. After ``view.release(stream)``, consume it with
``torch.from_dlpack(view)`` inside ``torch.cuda.stream(stream)``. Call
``view.acquire(stream)`` before subsequent GL access. Delete every tensor alias
before ``view.close()``, while the original EGL context is current.

The helper does not directly export ordinary driver-allocated MuJoCo or Genesis
framebuffers. Render or blit into a VMM-backed attachment first. No replacement
renderer package or automatic Python installation is provided.

``python/application_interop.py`` contains thin examples for exactly MuJoCo
3.3.7 and Genesis (``genesis-world``) 1.4.2. Both use the application's real GL
renderer and copy/resolve its ordinary color framebuffer into ``Texture.rgba8``
with one GPU ``glBlitFramebuffer`` per frame. Only the subsequent VMM-to-DLPack
import is zero-copy; application rendering into ordinary storage is not an
end-to-end zero-copy path. There is no CPU image upload. Output is RGBA8 with
padded, bottom-up HWC rows, not depth or segmentation. Simulation may run on CPU;
the renderer and PyTorch consumer use the GPU.

MuJoCo uses public ``GLContext``, ``MjvScene``, ``MjrContext``, ``mjr_render`` and
``MjrContext.offFBO`` APIs; it does not depend on ``mujoco.Renderer`` private
fields. Genesis uses the public ``Camera.render`` with its existing headless
``Rasterizer``. Genesis 1.4.2 has no public framebuffer/skip-readback API, so the
adapter accesses ``camera._rasterizer._camera_targets[camera.uid]`` and temporarily
intercepts that target's ``_read_main_framebuffer`` to GPU-blit ``_main_fb_ms``.
The original method is restored on success or failure. This is an explicitly
version-pinned private boundary, not a supported upstream extension. Only one
non-batched, non-GUI camera call at a time is supported; never call other camera
renderers concurrently on its shared context. The adapter borrows the Genesis
scene/context and must close before they are destroyed.

Use the separately installed pinned packages, ROCm PyTorch and PyOpenGL with the
installed driver selected as above. Pass the actual Mesa vendor EGL library
(``libEGL_instinct.so.0`` for this prefix), not the GLVND dispatcher, to the
adapter's ``egl_library`` argument. Initialize Torch before creating EGL, release
each output to an ordinary Torch stream, consume DLPack there, and acquire before
the next GL frame. Delete every tensor/alias before closing.

Native batched rendering
------------------------

The installed ``instinct/instinct_batch.h`` offers a native scene/camera API
using the same Gallium resources, shader compiler and raster kernels. Its Python
binding is ``python/instinct_batch.py`` in the driver source directory. It accepts
indexed triangle meshes and a textured Lambert material; it is not a replacement
for an application's general OpenGL renderer.

``Batch.output()`` provides RGBA8 output with internal depth storage.
``Batch.render_output()`` adds float32 GL window depth and uint32 instance IDs
in disjoint regions of one HIP VMM allocation. Depth is in [0, 1], not metric
distance. Outputs use padded, bottom-up rows and ``[scenes*cameras, H, W, C]``
shapes. ``Batch.render()`` shares its camera list across scenes;
``Batch.render_grid()`` accepts a scene-major camera array with an element stride
for independent cameras in each scene. Consume ``output.color``, ``output.depth``
or ``output.segmentation`` with DLPack after releasing the common output owner
to a HIP stream. Acquire
that owner before rendering again, and delete all tensor aliases before closing
it. Keep the batch alive until its meshes, textures, outputs and fences close.

Profiling
---------

Set ``INSTINCT_PROFILE=1`` to print one counter line when each submitted frame
slot is retired. It reports draw/clear records, framebuffer epochs, kernel
launches, arena upload bytes and status reads. Counts describe driver records,
not GL API calls; resource transfers are excluded from the frame upload count.
Snapshot and submission times are CPU measurements; ``completion_observed_ns``
includes queueing and delayed host observation, not just GPU execution. ``recycle_wait_cpu_ns`` measures the
slot-reuse wait separately. These counters supplement GPU profilers; they are
not GPU kernel timings. Profiling is disabled by default.

``INSTINCT_GRAPH=1`` enables cached HIP graph replay for repeated frame shapes.
It is disabled by default: focused measurements reduced CPU submission cost but
did not establish a total-frame improvement. ``graph_launches`` reports graph
submissions; ``launches`` still counts the kernels represented by each graph.

``bench/ceilings.sh`` builds a small HIP calibration program into a caller-owned
external results directory. It measures memory-working-set candidates, LDS,
FP32 FMA, atomics, wave shuffles, launch/replay cadence and pinned copies using
HIP events. Logical byte/operation rates are not physical HBM/L2 peaks; the
included standard profiler recipes require counter and ISA evidence before
using those rates in ``bench/model.py``. ``--smoke`` checks execution only.

Shader compilation
------------------

A bounded generic evaluator handles supported vertex, fragment, geometry,
tessellation and compute shaders while specialized compilation runs in the background. It supports
structured branches and loops, scoped no-contract/no-reassociation arithmetic,
and selected 64-bit arithmetic and UBO loads using pairs of 32-bit register words.
Compute support includes 32/64-bit SSBO/shared-memory accesses, 32-bit atomics,
image loads/stores and size queries, system values and straight-line workgroup
barriers. Tessellation reuses Mesa poly lowering and NIR optimization, with
internal pointer accesses and subgroup barriers handled by the same emitters.
Unsupported operations and shaders exceeding the evaluator's bounds wait for
their specialized module.

The installed ``instinct-compiler`` helper runs HIPRTC in a separate process;
Mesa's existing queues still schedule compilation asynchronously. This isolates
compiler globals from application teardown. The driver loads compiled modules
through its existing HIP runtime and retains normal disk-cache reuse. The helper
must be installed alongside the driver. Cold/warm application shutdown, context
recreation and cache-corruption recovery pass focused checks. This does not
eliminate CPU NIR emission, dependency waits or cold compilation costs.
Generated vertex programs retain a device-call boundary to avoid a reproduced
gfx950 compiler failure when multiple variants are inlined into vertex fetch;
the shared module and ordinary variant dispatch are unchanged.

Device loss
-----------

Detected fatal HIP errors stop submission across contexts sharing that runtime,
device and primary context. The failed owner and storage that cannot be safely
released are retained until process termination, and new contexts refuse that
owner. The driver does not reset a primary context shared with PyTorch or other
HIP clients. Robust buffer access and reset-status queries are advertised;
focused robust-context fetch, buffer and image bounds checks pass. Device-fault
containment is covered by injected host-side failures, not a deliberate GPU
fault test. A faulted shared owner requires process restart.

Current limitations
-------------------

Resource-backed vertex and index data are fetched on the GPU. Mesa stages client
arrays and translates uncommon vertex formats; common formats are decoded in the
vertex kernel. Clipping/setup run once per primitive; ordered coarse/fine bins
restrict each tile's primitive list. Large primitives are merged in order, and
contiguous bounded batches limit reference storage. Mixed draw/clear commands are
recorded into three reusable frame slots, with one arena upload per submission.
A canonical shader module executes compatible commands in aggregate framebuffer
epochs. Color, depth and stencil stay in LDS across each tile's ordered commands.
Conservative quad-level depth rejection preserves fragment helper participation.
Compatible, independently recorded frames can share setup, binning and raster
dispatches, without a batching delay. Differently sized targets use bounded grid
padding; different shader sets can batch once their combined module is ready.
Screens sharing the same HIP device and primary context share submission ownership,
recorder collection and alias ordering. Focused installed checks pass concurrent
cross-screen collection and independently imported VMM alias ordering. Framebuffer
changes and resource dependencies split epochs. Up to eight single-layer bin
ranges share a raster launch and keep tile attachments in LDS; larger or layered
epochs still add launches. A focused 32K covered-primitive comparison reduced
eight raster launches to one but increased wait time from 549.8 to 568.5 ms.
That regression and the full traffic, occupancy and roofline gates remain open.

Vertex and fragment sampling support 1D, 2D, 3D, rectangle, 1D/2D-array, cube and
cube-array textures in selected normalized, floating-point, sRGB and depth
formats, including mip filtering, seamless cube filtering and shadow comparisons.
Buffer textures support typed integer, floating-point and normalized fetches.
Color targets include selected integer, floating-point, UNORM and sRGB formats.
Up to eight targets support independent write masks and applicable blending or
logic operations. Advanced blend equations reuse Mesa's NIR lowering and run in
the existing tile executor; fifteen targeted equation cases pass on the installed
driver. Integer targets bypass blending. Derivatives in uniform or
reconverged control flow are supported. Where safe, derivatives of immutable
inputs are moved out of divergent branches; other divergent derivative sites
remain unsupported.
Two-, four- and eight-sample rendering and textures, sample shading, color/depth
resolves and scaled/flipped stencil blits are implemented. Depth clamp preserves
unclamped fragment coordinates and clamps the final depth before testing.
Polygon line/point modes reuse Mesa's boundary-index templates and the existing
GPU clip/setup and line/point coverage paths. OVR multiview replays view records
through the same layered executor, preserving instance indices and base layers.
Compute supports direct and GPU-scheduled indirect
dispatch, shared memory, shader buffers and images. Vertex shader buffers reuse
the same bounded descriptors and memory operations. Fragment buffer/image writes
respect helper invocations and explicit early fragment tests. Generic compute
execution requires sufficient HIP occupancy for the requested workgroup;
otherwise the driver waits for its existing shader-specific compilation path.
These features do not establish broader GL/GLES conformance.

Non-power-of-two dimensions are supported by the implemented texture targets.
Mesa exposes OpenGL 4.5 and OpenGL ES 3.2 contexts; these version
strings do not establish conformance or support for every feature of those APIs.
Unsupported rendering operations still fail explicitly.
