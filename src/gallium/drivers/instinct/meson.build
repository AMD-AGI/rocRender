install_headers('instinct_interop.h', 'instinct_batch.h', subdir : 'instinct')

ir_format_source_h = custom_target(
  'ir_format_source.h',
  input : [files_xxd, 'ir_format.hip'],
  output : 'ir_format_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_format_source'],
)

ir_epoch_header_h = custom_target(
  'ir_epoch_header.h',
  input : [files_xxd, 'ir_epoch.h'],
  output : 'ir_epoch_header.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_epoch_header'],
)

ir_raster_header_h = custom_target(
  'ir_raster_header.h',
  input : [files_xxd, 'ir_raster.h'],
  output : 'ir_raster_header.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_raster_header'],
)

ir_raster_source_h = custom_target(
  'ir_raster_source.h',
  input : [files_xxd, 'ir_raster.hip'],
  output : 'ir_raster_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_raster_source'],
)

ir_clear_source_h = custom_target(
  'ir_clear_source.h',
  input : [files_xxd, 'ir_clear.hip'],
  output : 'ir_clear_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_hip_clear_source'],
)

ir_texture_header_h = custom_target(
  'ir_texture_header.h',
  input : [files_xxd, 'ir_texture.h'],
  output : 'ir_texture_header.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_texture_header'],
)

ir_texture_source_h = custom_target(
  'ir_texture_source.h',
  input : [files_xxd, 'ir_texture.hip'],
  output : 'ir_texture_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_texture_source'],
)

ir_vertex_header_h = custom_target(
  'ir_vertex_header.h',
  input : [files_xxd, 'ir_vertex.h'],
  output : 'ir_vertex_header.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_vertex_header'],
)

ir_vertex_source_h = custom_target(
  'ir_vertex_source.h',
  input : [files_xxd, 'ir_vertex.hip'],
  output : 'ir_vertex_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_vertex_source'],
)

ir_setup_source_h = custom_target(
  'ir_setup_source.h',
  input : [files_xxd, 'ir_setup.hip'],
  output : 'ir_setup_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_setup_source'],
)

ir_bin_header_h = custom_target(
  'ir_bin_header.h',
  input : [files_xxd, 'ir_bin.h'],
  output : 'ir_bin_header.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_bin_header'],
)

ir_bin_source_h = custom_target(
  'ir_bin_source.h',
  input : [files_xxd, 'ir_bin.hip'],
  output : 'ir_bin_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_bin_source'],
)

ir_fragment_source_h = custom_target(
  'ir_fragment_source.h',
  input : [files_xxd, 'ir_fragment.hip'],
  output : 'ir_fragment_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_fragment_source'],
)

ir_memory_source_h = custom_target(
  'ir_memory_source.h',
  input : [files_xxd, 'ir_memory.hip'],
  output : 'ir_memory_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_memory_source'],
)

ir_geometry_source_h = custom_target(
  'ir_geometry_source.h',
  input : [files_xxd, 'ir_geometry.hip'],
  output : 'ir_geometry_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_geometry_source'],
)

ir_generic_header_h = custom_target(
  'ir_generic_header.h',
  input : [files_xxd, 'ir_generic.h'],
  output : 'ir_generic_header.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_generic_header'],
)

ir_poly_tess_source_h = custom_target(
  'ir_poly_tess_source.h',
  input : ['prepare_poly.py', '../../../poly/cl/tessellator.h',
           '../../../poly/tessellator.h', '../../../poly/geometry.h',
           '../../../poly/prim.h', '../../../compiler/shader_enums.h',
           'ir_poly_compat.hip', files_xxd],
  output : ['ir_poly_tess.hip', 'ir_poly_tess_source.h'],
  command : [prog_python, '@INPUT0@', meson.project_source_root(), '@OUTPUT0@', '@OUTPUT1@'],
)
ir_tess_source_h = custom_target(
  'ir_tess_source.h',
  input : [files_xxd, 'ir_tess.hip'],
  output : 'ir_tess_source.h',
  command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', 'ir_tess_source'],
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
  ir_format_source_h,
  ir_generic_header_h,
  ir_memory_source_h,
  ir_epoch_header_h,
  ir_raster_header_h,
  ir_raster_source_h,
  ir_fragment_source_h,
  ir_setup_source_h,
  ir_bin_header_h,
  ir_bin_source_h,
  ir_clear_source_h,
  ir_texture_header_h,
  ir_texture_source_h,
  ir_vertex_header_h,
  ir_vertex_source_h,
  ir_geometry_source_h,
  ir_poly_tess_source_h[1], ir_tess_source_h,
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
