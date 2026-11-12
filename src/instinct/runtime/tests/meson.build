# SPDX-License-Identifier: MIT
target_test = executable(
  'instinct-target-test',
  'target.c', '../ir_target.c',
  dependencies : dep_dl,
)
test('instinct-target', target_test, suite : 'instinct')
