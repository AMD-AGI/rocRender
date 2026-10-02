install_headers('instinct_interop.h', 'instinct_batch.h', subdir : 'instinct')

ir_embedded_sources = []
foreach source : [
  ['ir_format.hip', 'ir_format_source.h', 'ir_format_source'],
  ['ir_epoch.h', 'ir_epoch_header.h', 'ir_epoch_header'],
  ['ir_raster.h', 'ir_raster_header.h', 'ir_raster_header'],
  ['ir_raster.hip', 'ir_raster_source.h', 'ir_raster_source'],
  ['ir_clear.hip', 'ir_clear_source.h', 'ir_hip_clear_source'],
  ['ir_texture.h', 'ir_texture_header.h', 'ir_texture_header'],
  ['ir_texture.hip', 'ir_texture_source.h', 'ir_texture_source'],
  ['ir_vertex.h', 'ir_vertex_header.h', 'ir_vertex_header'],
  ['ir_vertex.hip', 'ir_vertex_source.h', 'ir_vertex_source'],
  ['ir_setup.hip', 'ir_setup_source.h', 'ir_setup_source'],
  ['ir_bin.h', 'ir_bin_header.h', 'ir_bin_header'],
  ['ir_bin.hip', 'ir_bin_source.h', 'ir_bin_source'],
  ['ir_fragment.hip', 'ir_fragment_source.h', 'ir_fragment_source'],
  ['ir_memory.hip', 'ir_memory_source.h', 'ir_memory_source'],
  ['ir_geometry.hip', 'ir_geometry_source.h', 'ir_geometry_source'],
  ['ir_generic.h', 'ir_generic_header.h', 'ir_generic_header'],
  ['ir_tess.hip', 'ir_tess_source.h', 'ir_tess_source'],
]
  ir_embedded_sources += custom_target(
    source[1],
    input : [files_xxd, source[0]],
    output : source[1],
    command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', source[2]],
  )
endforeach

ir_poly_tess_source_h = custom_target(
  'ir_poly_tess_source.h',
  input : ['prepare_poly.py', '../../../poly/cl/tessellator.h',
           '../../../poly/tessellator.h', '../../../poly/geometry.h',
           '../../../poly/prim.h', '../../../compiler/shader_enums.h',
           'ir_poly_compat.hip', files_xxd],
  output : ['ir_poly_tess.hip', 'ir_poly_tess_source.h'],
  command : [prog_python, '@INPUT0@', meson.project_source_root(), '@OUTPUT0@', '@OUTPUT1@'],
)

if not cc.has_function('posix_spawn_file_actions_addclosefrom_np',
                       prefix : '#define _GNU_SOURCE\n#include <spawn.h>')
  error('Instinct requires posix_spawn_file_actions_addclosefrom_np')
endif

instinct_compiler = executable(
  'instinct-compiler', 'ir_compiler.c',
  dependencies : [dep_dl],
  install : true,
  install_dir : get_option('libexecdir'),
)

libinstinct = static_library(
  'instinct',
  files('ir_driver.c', 'ir_hip.c', 'ir_nir.c', 'ir_batch.c'),
  ir_embedded_sources,
  ir_poly_tess_source_h[1],
  include_directories : [inc_gallium_aux, inc_gallium, inc_include, inc_src],
  gnu_symbol_visibility : 'hidden',
  c_args : ['-DIR_COMPILER_PATH="' + join_paths(get_option('prefix'), get_option('libexecdir'), 'instinct-compiler') + '"'],
  dependencies : [idep_nir, idep_mesautil, idep_libpoly, dep_dl],
  link_with : libpoly_nir,
)

driver_instinct = declare_dependency(
  compile_args : '-DGALLIUM_INSTINCT',
  link_with : libinstinct,
  dependencies : [dep_dl],
)
