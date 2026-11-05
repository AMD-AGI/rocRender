#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counter-driven lower-bound model; consumes measurements, never runs workloads.

Usage: python3 model.py --ceilings ceilings.json --frame frame.json
Requires Python 3.11+. JSON inputs/results and profiler captures stay uncommitted.
No hardware-spec constants, fitted efficiencies or implicit zero work are used.

ceilings.json schema (all numbers measured on the target device):
  {"device": "<device identity>", "evidence": "<ceiling capture URI>",
   "rates": {"hbm_bytes": {"per_second": <number>, "evidence": "<URI>"}, ...},
   "latencies_ns": {"launch": {"value": <number>, "evidence": "<URI>"}, ...}}
Each rate key names an explicit unit: hbm_bytes, lds_bytes, l2_bytes, fp32_ops,
atomics, or measured workload-specific units such as triangles/bin_entries/
shaded_pixels/texel_fetches. These latter units are NOT hardware spec ceilings:
use calibrated matching microkernels and record specialization/working set.
Launch/replay/copy/compile/module-load can be latency keys, but do not add a
launch latency on top of a GPU duration that already includes that work.

frame.json schema:
  {"device": "<same identity>", "evidence": "<profiler/counter capture URI>",
   "time_domain": "gpu" or "host_wall",
   "stages": [{"name": "setup", "measured_ns": <number>,
     "resources": {"hbm_bytes": <count>, "fp32_ops": <count>},
     "serial": {"launch": <count>}}]}
resources/serial must be present, even when explicitly empty; each stage needs
at least one demand. resources represent concurrent limits within a stage:
max(count/rate). serial demands add count*latency. Stages are a declared serial
partition of the measured frame, so frame prediction is their sum. If stages
overlap across streams, use one aggregate critical-path stage with appropriately
scoped resource demands instead of summing overlapping measured intervals.

Counts must cover actual work (including clipping, helpers, overdraw, resolve,
compressed-upload fallback, transfers). Triangles, shaded pixels and texels are
not interchangeable with bytes/FP32 operations. Count conversions belong in the
measured input, not guessed constants here. Missing input fails closed. Export
measurements using rocprofv3/rocprof-compute/rocprof-sys and existing application
metrics; this module deliberately does not reimplement their metric parsers.
INSTINCT_DEBUG=profile completion_observed_ns is not GPU time. Prior CPU record/flush/
wait measurements and dispatch traces do not calibrate HBM/LDS/VALU ceilings.
The 2x investigation threshold is PLAN policy, not a calibrated hardware value.
A model ratio alone does not establish the other performance gates. Durations
must be positive. A measured duration below the predicted lower bound sets
invalid_calibration_units_or_scope (also propagated from any stage to the frame):
check calibration uncertainty, units and work/time scope; it is not a pass or a
new efficiency gate. Measured ceilings are approximate, not exact physical laws.
"""

import argparse
import json
import math
import sys
from pathlib import Path


def number(value, label, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: expected numeric measurement")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{label}: expected finite {'positive' if positive else 'nonnegative'} value")
    return value


def evidence(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: missing measurement evidence/identity")


def predict(ceilings, frame):
    for document in (ceilings, frame):
        evidence(document.get("device"), "device")
        evidence(document.get("evidence"), "evidence")
    if ceilings["device"] != frame["device"]:
        raise ValueError("ceiling/frame device mismatch")
    if frame.get("time_domain") not in ("gpu", "host_wall"):
        raise ValueError("explicit gpu or host_wall time_domain required")
    rates = ceilings["rates"]
    latencies = ceilings["latencies_ns"]
    stages = frame["stages"]
    if not stages:
        raise ValueError("no stages supplied")
    results = []
    names = set()
    for stage in stages:
        name = stage["name"]
        evidence(name, "stage name")
        if name in names:
            raise ValueError(f"duplicate stage {name}")
        names.add(name)
        measured = number(stage["measured_ns"], name + ".measured_ns", True)
        resources, serial = stage["resources"], stage["serial"]
        if not resources and not serial:
            raise ValueError(f"{name}: missing all model demands")
        bounds = {}
        for unit, count in resources.items():
            rate = rates[unit]  # Missing calibration is an error, never zero cost.
            evidence(rate.get("evidence"), unit + ".evidence")
            bounds[unit] = (number(count, unit) /
                            number(rate["per_second"], unit + ".per_second", True)) * 1e9
        overhead = 0
        for operation, count in serial.items():
            latency = latencies[operation]
            evidence(latency.get("evidence"), operation + ".evidence")
            overhead += number(count, operation) * number(latency["value"], operation + ".value", True)
        predicted = max(bounds.values(), default=0) + overhead
        number(predicted, name + ".predicted_ns", True)
        results.append({"name": name, "predicted_ns": predicted,
                        "measured_ns": measured, "ratio": measured / predicted,
                        "investigate": measured > 2 * predicted,
                        "invalid_calibration_units_or_scope": measured < predicted,
                        "resource_bounds_ns": bounds, "serial_ns": overhead})
    predicted = sum(x["predicted_ns"] for x in results)
    measured = sum(x["measured_ns"] for x in results)
    number(predicted, "frame.predicted_ns", True)
    number(measured, "frame.measured_ns", True)
    return {"device": frame["device"], "time_domain": frame["time_domain"],
            "ceiling_evidence": ceilings["evidence"], "frame_evidence": frame["evidence"],
            "stages": results, "predicted_ns": predicted, "measured_ns": measured,
            "ratio": measured / predicted, "investigate": measured > 2 * predicted,
            "invalid_calibration_units_or_scope":
                any(x["invalid_calibration_units_or_scope"] for x in results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ceilings", type=Path, required=True)
    parser.add_argument("--frame", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = predict(json.loads(args.ceilings.read_text()), json.loads(args.frame.read_text()))
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as error:
        parser.exit(2, f"missing/invalid measured model input: {error}\n")
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
