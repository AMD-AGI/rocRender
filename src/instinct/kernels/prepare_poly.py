# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Import Mesa's shared topology implementation and ABI types for HIPRTC.
# OpenCL spelling and the Instinct count-only statistic are adapted;
# upstream sources and notices remain unchanged.
import pathlib
import re
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
directory = pathlib.Path(__file__).parent

cl = (root / 'src/poly/cl/tessellator.h').read_text()
cl = re.sub(r'#ifndef __OPENCL_VERSION__\n#error[^\n]*\n#endif\n', '', cl)
cl = re.sub(r'^#include[^\n]*\n', '', cl, flags=re.M)
cl = cl.replace('static inline', 'static __device__ inline')
cl = cl.replace('(uint3)(', 'make_uint3(')
cl = cl.replace('static int\nloop_end', 'static __device__ int\nloop_end')
cl = cl.replace('return NULL;', 'return nullptr;')
# Mesa's COUNT mode skips allocation, hence its statistic is normally zero.
# Record the same domain count at each allocation site without materializing
# any topology. This uses the existing statistic pointer, not an ABI change.
def adapt_once(old, new):
    global cl
    assert cl.count(old) == 1, old
    cl = cl.replace(old, new)

for count, allocation in [
    ('num_points', '      global struct poly_tess_point *points =\n'
                   '         poly_heap_alloc_points(p, patch, num_points);'),
    ('NumPoints', '      ctx.Point = poly_heap_alloc_points(p, patch, NumPoints);'),
]:
    old = '   if (mode != POLY_TESS_MODE_COUNT) {\n' + allocation
    # NumPoints appears once for triangles and once for quads.
    assert cl.count(old) == (2 if count == 'NumPoints' else 1)
    cl = cl.replace(old,
        '   if (mode == POLY_TESS_MODE_COUNT && p->statistic)\n'
        '      atomic_fetch_add((volatile atomic_uint *)p->statistic, ' + count + ');\n'
        + old)
adapt_once('            p->counts[patch] = 3;\n            return;',
           '            p->counts[patch] = 3;\n'
           '            if (p->statistic)\n'
           '               atomic_fetch_add((volatile atomic_uint *)p->statistic, 3);\n'
           '            return;')
adapt_once('         /* Just do minimum tess factor */\n         if (!p->points_mode) {',
           '         /* Just do minimum tess factor */\n'
           '         if (mode == POLY_TESS_MODE_COUNT && p->statistic)\n'
           '            atomic_fetch_add((volatile atomic_uint *)p->statistic, 4);\n'
           '         if (!p->points_mode) {')

cl = cl.replace('global uint32_t *indices = poly_draw(',
                'global uint32_t *indices = (uint32_t *)poly_draw(')

tess = (root / 'src/poly/tessellator.h').read_text()
tess = re.sub(r'^#include[^\n]*\n', '', tess, flags=re.M)
geometry = (root / 'src/poly/geometry.h').read_text()
notice = geometry[:geometry.index('*/') + 2] + '\n'
heap = geometry[geometry.index('struct poly_heap {'):
                geometry.index('static inline global void *\npoly_heap_alloc')]
heap = heap.replace('#ifdef __OPENCL_VERSION__', '')
heap = heap.replace('static inline', 'static __device__ inline')
heap = heap.replace('abort();', '__builtin_trap();')
vertex = geometry[geometry.index('struct poly_vertex_params {'):
                  geometry.index('static inline void\npoly_vertex_params_init')]
compat = (directory / 'ir_poly_compat.hip').read_text()
# Import only the enum and vertex-width helper required by poly/prim.h.
# Do not import u_decomposed_prims_for_vertices: its signed vertex count cannot
# represent the full uint32_t range of indirect draw arguments.
enums = (root / 'src/compiler/shader_enums.h').read_text()
prim_enum = enums[enums.index('enum ENUM_PACKED mesa_prim'):
                  enums.index('/**', enums.index('enum ENUM_PACKED mesa_prim'))]
prim_enum = prim_enum.replace('ENUM_PACKED ', '')
width = enums[enums.index('static inline unsigned\nmesa_vertices_per_prim'):
              enums.index('/**', enums.index('static inline unsigned\nmesa_vertices_per_prim'))]
width = width.replace('static inline', 'static __device__ inline')
width = width.replace('debug_printf("Unrecognized geometry or mesh shader primitive");',
                      '(void)0;')
prim = (root / 'src/poly/prim.h').read_text()
prim = re.sub(r'^#include[^\n]*\n|^#pragma once\n', '', prim, flags=re.M)
prim = prim.replace('static inline', 'static __device__ inline')
# OpenCL permits these signed literals in a uint32_t array initializer; C++
# requires unsigned spelling to avoid narrowing. The modulo-2^32 value is exact.
prim = re.sub(r'(uint32_t offsets\[6\] = \{)(.*?)(\};)',
              lambda m: m[1] + re.sub(r'\b(\d+)\b', r'\1u', m[2]) + m[3],
              prim, flags=re.S)
# Topology and shader ABI types are also used without tessellation. Keep the
# actual tessellator in a separate family so ordinary modules never parse it.
macros = compat[:compat.index('typedef unsigned char')]
cleanup = '\n#undef global\n#undef constant\n#undef private\n#undef DEVICE\n#undef PACKED\n'
for text, output, header, symbol in [
    (notice + compat + prim_enum + width + prim + heap + vertex + tess + cleanup,
     sys.argv[2], sys.argv[3], 'ir_poly_header'),
    (notice + macros + cl + cleanup,
     sys.argv[4], sys.argv[5], 'ir_poly_tess_source'),
]:
    pathlib.Path(output).write_text(text)
    subprocess.run([sys.executable, str(root / 'src/util/xxd.py'), output,
                    header, '-n', symbol], check=True)
