#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Caller-selected GPU/allocation; captures and binaries stay outside source.
# HBM/L2 labels require counter-confirmed hierarchy and working-set scope.
set -euo pipefail
[[ $# -ge 2 && $# -le 4 ]] || {
    printf 'usage: %s ABS_RESULTS_DIRECTORY LARGE_BYTES [CACHE_BYTES] [--smoke]\n' "$0" >&2; exit 2;
}
results=$1
bytes=$2
cache_bytes=${3:-1048576}
mode=${4:-}
[[ $results == /* && $bytes =~ ^[1-9][0-9]*$ && $cache_bytes =~ ^[1-9][0-9]*$ ]] || exit 2
[[ -z $mode || $mode == --smoke ]] || exit 2
: "${HIP_VISIBLE_DEVICES:?select the assigned GPU lane before running ceilings}"
: "${IR_GPU_ARCH:?set the exact assigned GPU architecture, e.g. gfx950}"
[[ -z ${MESA_GL_VERSION_OVERRIDE:-} && -z ${MESA_GLSL_VERSION_OVERRIDE:-} && -z ${MESA_GLES_VERSION_OVERRIDE:-} && -z ${MESA_EXTENSION_OVERRIDE:-} ]] || {
    printf '%s\n' 'version overrides are not benchmark inputs' >&2; exit 2;
}
[[ -d $results ]] || { printf '%s\n' 'results directory must already exist' >&2; exit 2; }
source_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
source_root=$(git -C "$source_dir" rev-parse --show-toplevel)
source_root=$(realpath -e -- "$source_root")
results=$(realpath -e -- "$results")
case "$results/" in
    "$source_root/"*)
        printf '%s\n' 'results must be outside the source tree, including symlink targets' >&2; exit 2 ;;
esac
hipcc -O2 "--offload-arch=$IR_GPU_ARCH" "$source_dir/ceilings.hip" -o "$results/ceilings"
"$results/ceilings" "$bytes" "$cache_bytes" ${mode:+"$mode"} | tee "$results/ceilings.csv"
# Standard profiler recipes, deliberately separate from uninstrumented timing:
# rocprofv3 --kernel-trace --hip-runtime-trace --memory-copy-trace \
#   --output-format csv --output-directory "$results/trace" -- \
#   "$results/ceilings" "$bytes" "$cache_bytes" --smoke
# rocprof-compute profile -n instinct-resource-baselines -- \
#   "$results/ceilings" "$bytes" "$cache_bytes" --smoke
# Use installed-tool metric/help interfaces for architecture-specific HBM/L2/LDS,
# VALU, atomic and cache counters; retain raw reports and generated ISA. Do not
# invent portable counter names or fit an efficiency to make model.py pass.
# CSV demand is logical bytes/operations per iteration; rates are units/second,
# durations nanoseconds. FMA counts 2 FP32 operations; shuffle counts lane ops.
# Per-lane and per-block atomic contention are distinct calibrations. Empty
# launch/graph and pinned H2D event times are device-stream cadence, not host API
# latency. Don't add them atop GPU durations already including that work.
# Smoke checks code paths only; small working sets cannot establish HBM peaks.
# Feed verified measurements + identity/evidence to existing model.py unchanged.
