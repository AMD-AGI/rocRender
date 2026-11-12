Instinct rendering regressions
==============================

This harness checks native wave operations, sRGB conversion, Vulkan submission
and hazard ordering, and selected offscreen GL/GLES rendering cases against a
matched llvmpipe reference. Boundary-size and held-overlap cases check image
edges and synchronization. These are regression checks, not conformance claims.
Results include executable, compiler-helper and case-selection provenance;
``compare-results.py`` compares completed, identically selected runs across
gfx942, gfx950 and gfx1250 using the same driver and test binaries.

Prerequisites
-------------

Build and install Instinct and llvmpipe with EGL, GLVND and
``-Dbuild-tests=true``. The Vulkan test build also requires the Vulkan loader.
Provide ROCm HIP/hipRTC, Python 3.11+, NumPy, PyOpenGL, Piglit binaries and a usable
GPU. PyYAML is needed for ``test-workflow.py``. Optional GLES CTS coverage needs
the pinned tools built by ``build-cts.sh`` and ``gles2-render.txt``; supply both
``--cts-build`` and ``--cts-cases`` to enable it.

Stage ``instinct-srgb8-test`` and ``instinct-wave-test`` from
``build/src/instinct/kernels/tests/`` and ``instinct-multi-submit-test`` and
``instinct-lanes-hazard-test`` from ``build/src/instinct/vulkan/tests/`` in a
single test-binary directory. The isolated compiler helper defaults to
``PREFIX/libexec/instinct-compiler``. Select a device explicitly; the harness
checks its renderer identity before running GPU tests.

Usage
-----

For example, from the Mesa workspace, with an existing installation and staged
test binaries::

  python3 src/instinct/ci/run-render-regressions.py \
      --prefix /path/to/install --tests-dir /path/to/test-bin \
      --piglit-bin /path/to/piglit/bin --expected-arch gfx1250 \
      --device 0 --output /path/to/results

``test-results.py`` and ``test-workflow.py`` exercise parser and workflow
failure controls without a GPU. ``test-cts-checkout.py --cts-source PATH``
checks the builder source gate against an existing checkout at its pinned
revision without fetching dependencies. Meson registers Vulkan
GPU tests in ``instinct-gpu`` separately from ``instinct``. The opt-in GitHub
workflow runs manually or nightly on protected, approved GPU runners and
preserves logs even when a check fails. Keep generated results outside source
history.
