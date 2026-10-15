`Mesa <https://mesa3d.org>`_ - The 3D Graphics Library
======================================================


Instinct backend
----------------

This fork adds ``instinct``, an experimental Gallium driver that implements
OpenGL/GLES on AMD Instinct MI355X (gfx950) GPUs, which have
no fixed-function graphics hardware. Rendering runs as HIP compute kernels, and
NIR shaders are compiled at runtime with hipRTC. ROCm is loaded at runtime
rather than linked, so building needs no ROCm headers.

See the "Current limitations" section of `docs/drivers/instinct.rst
<docs/drivers/instinct.rst>`_ for what is not yet supported.

Build it in a private prefix so it does not replace the system Mesa. Adding
``llvmpipe`` provides a CPU renderer from the same build for comparison:

.. code-block:: sh

  $ prefix=$HOME/.local/opt/mesa-instinct
  $ meson setup build-instinct --prefix=$prefix --libdir=lib \
      -Dgallium-drivers=instinct,llvmpipe -Dvulkan-drivers= \
      -Degl=enabled -Dglvnd=enabled -Dglvnd-vendor-name=instinct \
      -Dllvm=enabled -Dmesa-clc=system
  $ meson install -C build-instinct

Applications select it through EGL without code changes:

.. code-block:: sh

  $ export LD_LIBRARY_PATH=$prefix/lib
  $ export __EGL_VENDOR_LIBRARY_FILENAMES=$prefix/share/glvnd/egl_vendor.d/50_instinct.json
  $ export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=instinct  # or llvmpipe
  $ export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl               # Python apps
  $ export HIP_VISIBLE_DEVICES=0                             # pick the GPU

``LIBGL_ALWAYS_SOFTWARE`` only selects Mesa's software loader path; rendering
still runs on the GPU. The user needs access to ``/dev/kfd`` and the GPU render
nodes. To render many environments at once, draw them as viewports of one
large framebuffer in a single context.

Tested applications
-------------------

The driver has been tested with unmodified MuJoCo (including LIBERO), Genesis,
Newton and Project Chrono via their OpenGL backends.


Source
------

This repository lives at https://gitlab.freedesktop.org/mesa/mesa.
Other repositories are likely forks, and code found there is not supported.


Build & install
---------------

You can find more information in our documentation (`docs/install.rst
<https://docs.mesa3d.org/install.html>`_), but the recommended way is to use
Meson (`docs/meson.rst <https://docs.mesa3d.org/meson.html>`_):

.. code-block:: sh

  $ meson setup build
  $ ninja -C build/
  $ sudo ninja -C build/ install

Support
-------

Many Mesa devs hang on IRC; if you're not sure which channel is
appropriate, you should ask your question on `OFTC's #dri-devel
<irc://irc.oftc.net/dri-devel>`_, someone will redirect you if
necessary.
Remember that not everyone is in the same timezone as you, so it might
take a while before someone qualified sees your question.
To figure out who you're talking to, or which nick to ping for your
question, check out `Who's Who on IRC
<https://dri.freedesktop.org/wiki/WhosWho/>`_.

The next best option is to ask your question in an email to the
mailing lists: `mesa-dev\@lists.freedesktop.org
<https://lists.freedesktop.org/mailman/listinfo/mesa-dev>`_


Bug reports
-----------

If you think something isn't working properly, please file a bug report
(`docs/bugs.rst <https://docs.mesa3d.org/bugs.html>`_).


Contributing
------------

Contributions are welcome, and step-by-step instructions can be found in our
documentation (`docs/submittingpatches.rst
<https://docs.mesa3d.org/submittingpatches.html>`_).

Note that Mesa uses gitlab for patches submission, review and discussions.
