# SPDX-License-Identifier: MIT
ivk_entrypoints = custom_target(
  'ivk_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['ivk_entrypoints.h', 'ivk_entrypoints.c'],
  command : [prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
             '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'ivk',
             '--beta', with_vulkan_beta.to_string()],
  depend_files : vk_entrypoints_gen_depend_files,
)

ivk_bvh_encode_args = []
if not with_mesa_ndebug
  ivk_bvh_encode_args += '-DIVK_BVH_DEBUG_DEPTH=1'
endif

ivk_bvh_encoder = custom_target(
  'ivk_bvh_encode.spv.h', input : 'ivk_bvh_encode.comp',
  output : 'ivk_bvh_encode.spv.h',
  command : [prog_glslang, '-V', '--target-env', 'spirv1.5', '-x',
             '-I' + dir_source_root + '/src', '-o', '@OUTPUT@', '@INPUT@'] + ivk_bvh_encode_args,
  depend_files : files('ivk_acceleration_structure.h'),
)

ivk_bvh_copy = custom_target(
  'ivk_bvh_copy.spv.h', input : 'ivk_bvh_copy.comp',
  output : 'ivk_bvh_copy.spv.h',
  command : [prog_glslang, '-V', '--target-env', 'spirv1.5', '-x',
             '-I' + dir_source_root + '/src', '-o', '@OUTPUT@', '@INPUT@'],
  depend_files : files('ivk_acceleration_structure.h'),
)

ivk_bvh_split = []
foreach shader : ['ivk_bvh_split', 'ivk_bvh_split_leaf']
  ivk_bvh_split += custom_target(
    shader + '.spv.h', input : shader + '.comp',
    output : shader + '.spv.h',
    command : [prog_glslang, '-V', '--target-env', 'spirv1.5', '-x',
               '-I' + dir_source_root + '/src',
               '-I' + dir_source_root + '/src/vulkan/runtime/bvh',
               '-o', '@OUTPUT@', '@INPUT@'],
    depend_files : files('ivk_acceleration_structure.h',
                        '../../vulkan/runtime/bvh/leaf.h',
                        '../../vulkan/runtime/bvh/vk_bvh_helpers.h'),
  )
endforeach

libvulkan_instinct = shared_library(
  'vulkan_instinct',
  files('ivk_instance.c', 'ivk_physical_device.c', 'ivk_device.c', 'ivk_sync.c',
        'ivk_device_memory.c', 'ivk_buffer.c', 'ivk_cmd_buffer.c',
        'ivk_shader.c', 'ivk_descriptor_set_layout.c', 'ivk_descriptor_set.c',
        'ivk_nir_lower_descriptors.c', 'ivk_cmd_dispatch.c', 'ivk_image.c', 'ivk_cmd_copy.c',
        'ivk_event.c', 'ivk_buffer_view.c', 'ivk_sampler.c', 'ivk_query.c',
        'ivk_cmd_rendering.c', 'ivk_cmd_draw.c', 'ivk_acceleration_structure.c',
        'ivk_nir_ray_tracing.c', 'ivk_nir_lower_ray_queries.c', 'ivk_rt_pipeline.c',
        'ivk_rt_sample_split.c', 'ivk_hazard.c'),
  ivk_entrypoints, ivk_bvh_encoder, ivk_bvh_copy, ivk_bvh_split,
  # ivk_image.c includes this generated header. idep_vulkan_runtime orders it
  # only for the runtime's own library, so request it before our compiles.
  vk_format_info[1],
  include_directories : [inc_include, inc_src],
  dependencies : [idep_instinct_core, idep_vulkan_runtime, idep_vulkan_util,
                  idep_vulkan_wsi, idep_vulkan_wsi_headers],
  link_args : [ld_args_build_id],
  gnu_symbol_visibility : 'hidden',
  install : true,
)

foreach installed : [true, false]
  ivk_icd = custom_target(
    installed ? 'instinct_icd' : 'instinct_devenv_icd',
    input : [vk_icd_gen, vk_api_xml],
    output : (installed ? 'instinct_icd.' : 'instinct_devenv_icd.') + vulkan_manifest_suffix,
    command : [prog_python, '@INPUT0@', '--api-version', '1.4', '--xml', '@INPUT1@',
               '--icd-lib-path', installed ? vulkan_icd_lib_path : meson.current_build_dir(),
               '--icd-filename', libname_prefix + 'vulkan_instinct.' + libname_suffix,
               '--out', '@OUTPUT@'],
    build_by_default : true,
    install : installed,
    install_dir : with_vulkan_icd_dir,
    install_tag : 'runtime',
  )
  if not installed
    devenv.append('VK_DRIVER_FILES', ivk_icd.full_path())
  endif
endforeach

if get_option('build-tests')
  subdir('tests')
endif
