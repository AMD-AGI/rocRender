# SPDX-License-Identifier: MIT
ir_embedded_sources = []
foreach source : [
  ['ir_state.h', 'ir_state_header.h', 'ir_state_header'],
  ['ir_format.hip', 'ir_format_source.h', 'ir_format_source'],
  ['ir_wave.hip', 'ir_wave_source.h', 'ir_wave_source'],
  ['ir_epoch.h', 'ir_epoch_header.h', 'ir_epoch_header'],
  ['ir_raster.h', 'ir_raster_header.h', 'ir_raster_header'],
  ['ir_raster.hip', 'ir_raster_source.h', 'ir_raster_source'],
  ['ir_clear.hip', 'ir_clear_source.h', 'ir_hip_clear_source'],
  ['ir_transfer.hip', 'ir_transfer_source.h', 'ir_hip_transfer_source'],
  ['ir_blit.h', 'ir_blit_header.h', 'ir_blit_header'],
  ['ir_blit.hip', 'ir_blit_source.h', 'ir_blit_source'],
  ['ir_texture.h', 'ir_texture_header.h', 'ir_texture_header'],
  ['ir_texture.hip', 'ir_texture_source.h', 'ir_texture_source'],
  ['ir_bc.hip', 'ir_bc_source.h', 'ir_bc_source'],
  ['ir_vertex.h', 'ir_vertex_header.h', 'ir_vertex_header'],
  ['ir_vertex.hip', 'ir_vertex_source.h', 'ir_vertex_source'],
  ['ir_device_draw.hip', 'ir_device_draw_source.h', 'ir_device_draw_source'],
  ['ir_setup.hip', 'ir_setup_source.h', 'ir_setup_source'],
  ['ir_bin.h', 'ir_bin_header.h', 'ir_bin_header'],
  ['ir_bin.hip', 'ir_bin_source.h', 'ir_bin_source'],
  ['ir_fragment.hip', 'ir_fragment_source.h', 'ir_fragment_source'],
  ['ir_memory.hip', 'ir_memory_source.h', 'ir_memory_source'],
  ['ir_geometry.hip', 'ir_geometry_source.h', 'ir_geometry_source'],
  ['ir_generic.h', 'ir_generic_header.h', 'ir_generic_header'],
  ['ir_tess.hip', 'ir_tess_source.h', 'ir_tess_source'],
  ['ir_cull.h', 'ir_cull_header.h', 'ir_cull_header'],
  ['ir_cull.hip', 'ir_cull_source.h', 'ir_cull_source'],
]
  ir_embedded_sources += custom_target(
    source[1],
    input : [files_xxd, source[0]],
    output : source[1],
    command : [prog_python, '@INPUT@', '@OUTPUT@', '-n', source[2]],
  )
endforeach

ir_bptc_source_h = custom_target(
  'ir_bptc_source.h',
  input : ['prepare_bptc.py', '../../util/format/texcompress_bptc_tmp.h',
           'ir_bptc_glue.hip', files_xxd],
  output : ['ir_bptc.hip', 'ir_bptc_source.h'],
  command : [prog_python, '@INPUT0@', meson.project_source_root(),
             '@OUTPUT0@', '@OUTPUT1@'],
)

ir_poly_tess_source_h = custom_target(
  'ir_poly_tess_source.h',
  input : ['prepare_poly.py', '../../poly/cl/tessellator.h',
           '../../poly/tessellator.h', '../../poly/geometry.h',
           '../../poly/prim.h', '../../compiler/shader_enums.h',
           'ir_poly_compat.hip', files_xxd],
  output : ['ir_poly_tess.hip', 'ir_poly_tess_source.h', 'ir_poly.hip', 'ir_poly_header.h'],
  command : [prog_python, '@INPUT0@', meson.project_source_root(),
             '@OUTPUT2@', '@OUTPUT3@', '@OUTPUT0@', '@OUTPUT1@'],
)
