# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Generate the HIP BPTC decoder from Mesa's texcompress_bptc_tmp.h.
# Only the fetch (decode) tables and functions are imported, by name.
import pathlib
import re
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
directory = pathlib.Path(__file__).parent
src = (root / 'src/util/format/texcompress_bptc_tmp.h').read_text()
glue = (directory / 'ir_bptc_glue.hip').read_text()
output, header = sys.argv[2], sys.argv[3]

notice = src[:src.index('*/') + 2] + '\n'

def cut(start, end):
    a = src.index(start)
    return src[a:src.index(end, a)]

# Types, mode tables, partition/anchor tables and the unorm fetch path.
text = cut('#define BLOCK_SIZE', 'static void\ndecompress_rgba_unorm_block')
# Float fetch path.
text += cut('static int\nsigned_unquantize', 'static void\ndecompress_rgb_float_block')

text = re.sub(r'^static const (struct \w+|uint32_t|uint8_t)\n',
              r'static __device__ __constant__ const \1\n', text, flags=re.M)
text = re.sub(r'^static (?!__device__)(?=\w)', 'static __device__ ', text, flags=re.M)
text = text.replace('static const uint8_t weights', 'const uint8_t weights')
text = text.replace('static const uint8_t *weights', 'const uint8_t *weights')
for old, new in [
    ('uint32_t', 'unsigned'), ('int32_t', 'int'), ('uint8_t', 'unsigned char'),
    ('int8_t', 'signed char'), ('MIN2(', 'min('), ('NULL', 'nullptr'),
    ('assert(false)', '__builtin_unreachable()'), ('= ffs(', '= __ffs('),
    ('memset(', '__builtin_memset('), ('util_sign_extend(', 'ir_bc_sign_extend('),
    ('_mesa_half_to_float(', 'ir_half_to_float('),
]:
    text = re.sub(r'\b' + re.escape(old) if old[0].isalpha() or old[0] == '_'
                  else re.escape(old), new, text)

out = notice + glue + text.rstrip('\n') + '\n'
pathlib.Path(output).write_text(out)
subprocess.run([sys.executable, str(root / 'src/util/xxd.py'), output, header,
                '-n', 'ir_bptc_source'], check=True)
