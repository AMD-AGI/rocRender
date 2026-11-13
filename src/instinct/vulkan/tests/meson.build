# SPDX-License-Identifier: MIT
# Explicit GPU suite; not part of meson test --suite instinct.
instinct_test_loader = cc.find_library('vulkan', required : false)
if instinct_test_loader.found()
  foreach name : ['multi_submit', 'lanes_hazard']
    gpu_test = executable(
      'instinct-' + name.replace('_', '-') + '-test',
      'ivk_' + name + '.c',
      include_directories : inc_include,
      dependencies : instinct_test_loader,
    )
    test('instinct-' + name.replace('_', '-'), gpu_test,
         suite : 'instinct-gpu', timeout : 240)
  endforeach
endif
