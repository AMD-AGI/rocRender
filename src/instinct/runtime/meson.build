# SPDX-License-Identifier: MIT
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

if get_option('build-tests')
  subdir('tests')
endif
