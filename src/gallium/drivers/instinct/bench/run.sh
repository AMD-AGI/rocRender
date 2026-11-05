#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Thin launcher for existing tools; does not implement metrics or select GPUs.
# Tools resolve through PATH (source the selected Mesa install environment first).
# Example: bash run.sh rocprof -- python3 /external/pinned-app/render_loop.py ...
# Keep captures/results/cache files outside source history. No API overrides.
# Trace mode preserves apitrace replay threading. Pinned apitrace 18cfd388's
# --loop=N repeats only the FINAL FRAME, not the whole capture; restrict this
# recipe to loopable static-frame workloads. Piglit profiling deliberately uses
# its upstream --singlethread workaround for query-after-context-destruction;
# do not compare that mode's throughput with ordinary trace replay.
# Replay requires an existing capture; it neither creates nor downloads assets.
set -euo pipefail
mode=${1:?usage: run.sh live|trace|piglit-profile|rocprof -- command-or-trace ...}
shift
[[ ${1:-} == -- ]] && shift
[[ $# -gt 0 ]] || { printf '%s\n' 'missing application command or trace' >&2; exit 2; }
[[ -z ${MESA_GL_VERSION_OVERRIDE:-} && -z ${MESA_GLSL_VERSION_OVERRIDE:-} && -z ${MESA_GLES_VERSION_OVERRIDE:-} && -z ${MESA_EXTENSION_OVERRIDE:-} ]] || {
    printf '%s\n' 'version overrides are not benchmark inputs' >&2; exit 2;
}
: "${GALLIUM_DRIVER:?select instinct or matched llvmpipe through existing Mesa loader environment}"
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
case $mode in
    live)
        exec "$@"
        ;;
    trace)
        [[ $# == 1 && -f $1 ]] || { printf '%s\n' 'trace mode needs one existing trace path' >&2; exit 2; }
        : "${IR_REPLAY_LOOPS:?set positive final-frame repeat count}"
        [[ $IR_REPLAY_LOOPS =~ ^[1-9][0-9]*$ ]] || exit 2
        exec eglretrace --headless --benchmark "--loop=$IR_REPLAY_LOOPS" "$1"
        ;;
    piglit-profile)
        # Piglit owns GPU-duration collection, loop trimming and result format.
        [[ $# == 1 ]] || exit 2
        : "${PIGLIT_FOLDER:?set existing Piglit checkout}"
        : "${PIGLIT_REPLAY_LOOP_TIMES:?set measured replay loop count}"
        : "${PIGLIT_REPLAY_DEVICE_NAME:?set trace corpus device label}"
        : "${IR_TRACE_DB:?set existing trace data directory}"
        : "${IR_RESULTS_DIR:?set external existing results directory}"
        [[ -d $IR_RESULTS_DIR ]] || exit 2
        exec python3 "$PIGLIT_FOLDER/piglit" replay profile trace \
            --device-name "$PIGLIT_REPLAY_DEVICE_NAME" --db-path "$IR_TRACE_DB" \
            --output "$IR_RESULTS_DIR" "$1"
        ;;
    rocprof)
        : "${IR_RESULTS_DIR:?set external existing results directory}"
        [[ -d $IR_RESULTS_DIR ]] || exit 2
        export INSTINCT_DEBUG=profile
        exec rocprofv3 --hip-runtime-trace --kernel-trace --memory-copy-trace \
            --output-format csv --output-directory "$IR_RESULTS_DIR" \
            --output-file workload -- "$@"
        ;;
    *)
        printf 'unknown mode: %s\n' "$mode" >&2; exit 2
        ;;
esac
