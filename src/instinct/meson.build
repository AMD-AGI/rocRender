# SPDX-License-Identifier: MIT
# Shared backend for the Gallium and Vulkan frontends.
inc_instinct = include_directories('compiler', 'kernels', 'exec', 'runtime')
subdir('kernels')
subdir('runtime')
if get_option('build-tests')
  subdir('kernels/tests')
endif
subdir('compiler')
libinstinct_core = static_library(
  'instinct_core',
  ir_core_sources,
  files('exec/ir_exec.c'),
  ir_embedded_sources,
  ir_bptc_source_h[1], ir_poly_tess_source_h[1], ir_poly_tess_source_h[3],
  include_directories : [inc_instinct, inc_include, inc_src],
  gnu_symbol_visibility : 'hidden',
  c_args : ['-DIR_COMPILER_PATH="' + join_paths(get_option('prefix'), get_option('libexecdir'), 'instinct-compiler') + '"'],
  dependencies : [idep_nir, idep_mesautil, idep_libpoly, dep_dl],
  link_with : libpoly_nir,
)
idep_instinct_core = declare_dependency(
  include_directories : inc_instinct,
  sources : [ir_embedded_sources, ir_bptc_source_h[1], ir_poly_tess_source_h[1], ir_poly_tess_source_h[3]],
  link_with : libinstinct_core,
  dependencies : [idep_nir, idep_mesautil, idep_libpoly, dep_dl],
)

if with_instinct_vk
  subdir('vulkan')
endif
