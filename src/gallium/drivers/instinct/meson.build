# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
install_headers('instinct_interop.h', 'instinct_batch.h', subdir : 'instinct')

libinstinct = static_library(
  'instinct',
  files('ir_driver.c', 'ir_batch.c'),
  include_directories : [inc_gallium_aux, inc_gallium, inc_include, inc_src],
  gnu_symbol_visibility : 'hidden',
  dependencies : [idep_instinct_core, idep_nir, idep_mesautil, idep_libpoly, dep_dl],
  link_with : libpoly_nir,
)

driver_instinct = declare_dependency(
  compile_args : '-DGALLIUM_INSTINCT',
  link_with : libinstinct,
  dependencies : [idep_instinct_core, dep_dl],
)
