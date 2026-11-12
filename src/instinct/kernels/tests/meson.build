# SPDX-License-Identifier: MIT
srgb8_test = executable(
  'instinct-srgb8-test',
  'srgb8.c', '../../runtime/ir_target.c',
  ir_embedded_sources,
  include_directories : inc_instinct,
  dependencies : dep_dl,
)
test('instinct-srgb8', srgb8_test, suite : 'instinct')

wave_test = executable(
  'instinct-wave-test',
  'srgb8.c', '../../runtime/ir_target.c',
  ir_embedded_sources,
  include_directories : inc_instinct,
  dependencies : dep_dl,
  c_args : ['-DIR_TEST_WAVE'],
)
test('instinct-wave', wave_test, suite : 'instinct')
