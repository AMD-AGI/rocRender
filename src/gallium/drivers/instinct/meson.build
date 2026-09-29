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

libinstinct = static_library(
  'instinct',
  files('ir_driver.c', 'ir_hip.c', 'ir_nir.c'),
  ir_raster_source_h,
  ir_clear_source_h,
  include_directories : [inc_gallium_aux, inc_gallium, inc_include, inc_src],
  gnu_symbol_visibility : 'hidden',
  dependencies : [idep_nir, idep_mesautil, dep_dl],
)

driver_instinct = declare_dependency(
  compile_args : '-DGALLIUM_INSTINCT',
  link_with : libinstinct,
  dependencies : [dep_dl],
)
