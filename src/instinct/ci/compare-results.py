#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare completed, identically selected runs; report observations, not causes."""
import argparse
import json
from pathlib import Path

TARGETS = {"gfx942", "gfx950", "gfx1250"}


def compare(reports):
    if set(reports) != TARGETS:
        raise ValueError("one completed run is required for each of gfx942, gfx950 and gfx1250")
    for arch, report in reports.items():
        if report.get("schema") != 2:
            raise ValueError(f"run lacks schema-2 executable/helper provenance: {arch}")
        if report["expected_arch"] != arch or not report.get("finished_utc"):
            raise ValueError(f"incomplete or incorrectly labelled run: {arch}")
        if not report.get("tests"):
            raise ValueError(f"empty run: {arch}")
    for field in ("selection_sha256", "cts_selection_sha256", "cts_requested", "harness_sha256"):
        if field in ("selection_sha256", "harness_sha256") and any(not report.get(field) for report in reports.values()):
            raise ValueError(f"missing selection provenance: {field}")
        if len({json.dumps(report.get(field), sort_keys=True) for report in reports.values()}) != 1:
            raise ValueError(f"unmatched selection: {field}")
    for name in ("libgallium", "libvulkan_instinct"):
        hashes = [{digest for path, digest in report["binary_sha256"].items()
                   if Path(path).name.startswith(name) and ".so" in Path(path).name}
                  for report in reports.values()]
        if any(len(values) != 1 for values in hashes) or len(set.union(*hashes)) != 1:
            raise ValueError(f"unmatched or missing driver binary: {name}")
    helpers = {report.get("compiler_helper", {}).get("sha256") for report in reports.values()}
    if not all(helpers) or len(helpers) != 1:
        raise ValueError("unmatched or missing isolated compiler helper")
    statuses = {arch: {(test["backend"], test["name"]): test["status"]
                       for test in report["tests"]} for arch, report in reports.items()}
    selections = [set(value) for value in statuses.values()]
    if any(value != selections[0] for value in selections[1:]):
        raise ValueError("runs did not execute identical test selections")
    identities = {}
    for arch, report in reports.items():
        identities[arch] = {}
        for test in report["tests"]:
            key = test["backend"], test["name"]
            if key in identities[arch]:
                raise ValueError(f"duplicate logical test identity: {arch}: {key}")
            kind = test.get("kind")
            digest = test.get("executable", {}).get("sha256")
            if not kind or not digest:
                raise ValueError(f"missing executable identity: {arch}: {key}")
            # Probe script/harness hashes already match above. Record, but do
            # not require identical Python interpreter builds across hosts.
            if key[1] == "renderer" and kind == "probe":
                digest = "matched-probe-script"
            identities[arch][key] = kind, digest
    if any(value != identities["gfx1250"] for value in identities.values()):
        raise ValueError("test executable identities differ across targets")
    rows = []
    for backend, name in sorted(selections[0]):
        values = {arch: statuses[arch][backend, name] for arch in sorted(TARGETS)}
        if all(value == "pass" for value in values.values()):
            continue
        rows.append({"backend": backend, "name": name, "statuses": values,
                     "gfx1250_only": values["gfx1250"] != "pass" and
                         values["gfx942"] == values["gfx950"] == "pass"})
    return {"schema": 2, "counts": {arch: report["counts"] for arch, report in reports.items()},
            "renderers": {arch: report["renderers"] for arch, report in reports.items()},
            "nonpassing": rows,
            "qualification_passed": all(test["status"] == "pass" for report in reports.values()
                                        for test in report["tests"]),
            "note": "Driver libraries, isolated compiler helper, test executables and selections match. Runtime/toolchain differences remain in the per-run metadata; a target-only observation does not establish a hardware cause."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="ARCH=RESULTS_JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = {}
    for value in args.run:
        arch, path = value.split("=", 1)
        if arch in reports:
            parser.error(f"duplicate target: {arch}")
        reports[arch] = json.loads(Path(path).read_text())
    result = compare(reports)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["counts"], indent=2))
    for row in result["nonpassing"]:
        print(row["backend"], row["name"], row["statuses"])
    return int(not result["qualification_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
