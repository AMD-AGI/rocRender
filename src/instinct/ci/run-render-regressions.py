#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run installed rendering regressions and retain per-target/reference evidence.

This is a bounded qualification run, not the complete CTS or Piglit GPU profile.
Missing prerequisites, empty selections and unsupported cases never become passes.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def piglit_result(text, code):
    results = []
    for line in text.splitlines():
        if line.startswith("PIGLIT: "):
            item = json.loads(line[len("PIGLIT: "):])
            if "result" in item:
                results.append(item["result"].lower())
    if not results:
        return "error"
    if any(value not in ("pass", "skip") for value in results):
        return "fail"
    if "skip" in results:
        return "skip" if code in (0, 77) else "error"
    return "pass" if code == 0 else "error"


def deqp_results(text):
    results = {}
    for block in re.findall(r"<TestCaseResult\b.*?</TestCaseResult>", text, re.S):
        root = ET.fromstring(block)
        result = root.find("Result")
        if result is None or not root.get("CasePath"):
            raise ValueError("incomplete CTS test result")
        case = root.attrib["CasePath"]
        if case in results:
            raise ValueError(f"duplicate CTS result: {case}")
        results[case] = result.attrib["StatusCode"]
    return results


def cts_result(text, requested, code):
    observed = deqp_results(text)
    if set(observed) != {requested} or code != 0:
        return "error", observed
    status = observed[requested]
    return "pass" if status == "Pass" else "skip" if status == "NotSupported" else "fail", observed


def execute(command, env, log, timeout, cwd=None):
    started = time.monotonic()
    with log.open("w") as output:
        process = subprocess.Popen(command, env=env, cwd=cwd, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            return {"status": "timeout", "seconds": time.monotonic() - started}
    return {"returncode": code, "seconds": time.monotonic() - started}


def compiler_helper(prefix, explicit=None, inherited=None):
    if inherited and explicit is None:
        raise ValueError("unset INSTINCT_COMPILER_PATH or select the helper explicitly with --compiler-helper")
    path = (explicit if explicit is not None else prefix / "libexec/instinct-compiler").resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"compiler helper is missing or not executable: {path}")
    return {"path": str(path), "sha256": sha256(path),
            "selection": "explicit" if explicit is not None else "prefix"}


def held_trace_result(text, trace, mode):
    offsets = re.findall(r"^held fixture measured log starts at byte (\d+)$", text, re.M)
    rehearsals = re.findall(r"^held fixture rehearsal: pixel failures=(\d+)$", text, re.M)
    if len(offsets) != 1 or rehearsals != ["0"]:
        return {"pass": False, "error": "missing or unsuccessful held-fixture rehearsal"}
    offset = int(offsets[0])
    if offset > len(trace):
        return {"pass": False, "measured_offset": offset, "error": "held-fixture offset beyond trace"}
    measured = trace[offset:].decode(errors="replace")
    lane = 3 if mode == "lanes4-held-raw" else 1
    conflicts = measured.count(f"lanes: conflict {lane} <- 0")
    return {"pass": conflicts > 0, "measured_offset": offset,
            "rehearsal_pixels_passed": True, "source_lane": 0, "dependent_lane": lane,
            "measured_conflicts": conflicts}


def run_case(name, backend, command, env, output, timeout, kind="exit", cwd=None, driver_log=False):
    key = f"{backend}-{name}"
    log = output / f"{key}.log"
    item = {"name": name, "backend": backend, "kind": kind,
            "command": [str(x) for x in command], "log": log.name}
    child_env = dict(env, GALLIUM_DRIVER=backend)
    if driver_log:
        path = output.resolve() / f"{key}.driver.log"
        child_env["IVK_LH_LOG_FILE"] = str(path)
        child_env["IVK_LH_VALIDATE"] = "1"
        item["driver_log"] = path.name
    try:
        binary = Path(command[0]).resolve()
        item["executable"] = {"path": str(binary), "sha256": sha256(binary)}
        item.update(execute(item["command"], child_env, log, timeout, cwd))
        if item.get("status") != "timeout":
            code = item["returncode"]
            text = log.read_text(errors="replace")
            item["status"] = piglit_result(text, code) if kind == "piglit" else "pass" if code == 0 else "skip" if code == 77 else "fail"
    except (OSError, ValueError) as error:
        item.update(status="error", error=str(error))
    if driver_log:
        item["driver_log_present"] = path.is_file()
        text = log.read_text(errors="replace") if log.is_file() else ""
        item["validation"] = re.findall(r"^validation: errors=(\d+) warnings=(\d+)$", text, re.M)
        if item.get("status") == "pass" and item["validation"] != [("0", "0")]:
            item.update(status="error", error="missing or nonzero Vulkan validation result")
        if len(command) > 1 and command[1] in ("lanes-held-raw", "lanes4-held-raw"):
            try:
                item["held_trace"] = held_trace_result(log.read_text(errors="replace"), path.read_bytes(), command[1])
            except OSError as error:
                item["held_trace"] = {"pass": False, "error": str(error)}
            if item.get("status") == "pass" and not item["held_trace"]["pass"]:
                item.update(status="error", error="held overlap not proven after rehearsal")
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--tests-dir", type=Path, required=True,
                        help="directory containing the two native and two Vulkan test binaries")
    parser.add_argument("--piglit-bin", type=Path, required=True)
    parser.add_argument("--expected-arch", choices=("gfx942", "gfx950", "gfx1250"), required=True)
    parser.add_argument("--cts-build", type=Path)
    parser.add_argument("--cts-cases", type=Path, help="explicit newline-separated dEQP-GLES2 case names")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--compiler-helper", type=Path, help="explicit isolated compiler helper; defaults to PREFIX/libexec/instinct-compiler")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if bool(args.cts_build) != bool(args.cts_cases):
        parser.error("--cts-build and --cts-cases must be supplied together")
    for key in ("MESA_GL_VERSION_OVERRIDE", "MESA_GLSL_VERSION_OVERRIDE", "MESA_GLES_VERSION_OVERRIDE", "HSA_OVERRIDE_GFX_VERSION"):
        if os.environ.get(key):
            parser.error(f"remove {key}; qualification must use the native target and API")
    prefix, tests = args.prefix.resolve(), args.tests_dir.resolve()
    try:
        helper = compiler_helper(prefix, args.compiler_helper, os.environ.get("INSTINCT_COMPILER_PATH"))
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((HERE / "render-cases.json").read_text())
    if manifest.get("schema") != 1 or not manifest.get("piglit") or not manifest.get("vulkan"):
        parser.error("empty or unsupported rendering manifest")
    report = {"schema": 2, "host": platform.node(), "expected_arch": args.expected_arch,
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "kernel": platform.release(), "os": platform.freedesktop_os_release(),
              "device": args.device, "prefix": str(prefix), "selection_sha256": sha256(HERE / "render-cases.json"),
              "cts_requested": bool(args.cts_build), "tests": [], "renderers": {}, "binary_sha256": {},
              "compiler_helper": helper}
    report["harness_sha256"] = {name: sha256(HERE / name) for name in
                                ("run-render-regressions.py", "probe-egl.py", "render-cases.json")}
    env = dict(os.environ)
    env.update(LD_LIBRARY_PATH=str(prefix / "lib") + ":" + env.get("LD_LIBRARY_PATH", ""),
               __EGL_VENDOR_LIBRARY_FILENAMES=str(prefix / "share/glvnd/egl_vendor.d/50_instinct.json"),
               VK_DRIVER_FILES=str(prefix / "share/vulkan/icd.d/instinct_icd.x86_64.json"),
               LIBGL_ALWAYS_SOFTWARE="1", EGL_PLATFORM="surfaceless", PIGLIT_PLATFORM="surfaceless_egl",
               PIGLIT_NO_WINDOW="1", HIP_VISIBLE_DEVICES=args.device,
               XDG_CACHE_HOME=str(args.output.resolve() / "cache"))
    for key in ("INSTINCT_DEBUG", "INSTINCT_RT_DEBUG", "MESA_LOG_FILE", "MESA_SHADER_CACHE_DISABLE", "IVK_LH_LOG_FILE"):
        env.pop(key, None)
    # Select exactly the recorded helper, even for a relocated installation.
    env["INSTINCT_COMPILER_PATH"] = helper["path"]
    report["environment"] = {key: env[key] for key in (
        "LD_LIBRARY_PATH", "__EGL_VENDOR_LIBRARY_FILENAMES", "VK_DRIVER_FILES",
        "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "EGL_PLATFORM",
        "LIBGL_ALWAYS_SOFTWARE", "PIGLIT_PLATFORM", "XDG_CACHE_HOME", "INSTINCT_COMPILER_PATH") if key in env}

    def save():
        counts = {status: sum(test["status"] == status for test in report["tests"])
                  for status in ("pass", "fail", "skip", "error", "timeout")}
        report["counts"] = counts
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    def run(name, backend, command, kind="exit", cwd=None, driver_log=False):
        key = f"{backend}-{name}"
        item = run_case(name, backend, command, env, args.output, args.timeout, kind, cwd, driver_log)
        if "executable" in item:
            report["binary_sha256"][item["executable"]["path"]] = item["executable"]["sha256"]
        report["tests"].append(item)
        save()
        if kind != "cts":
            print(key, item["status"], flush=True)
        return item

    try:
        for binary in (prefix / "lib").glob("lib*gallium*.so*"):
            if binary.is_file():
                report["binary_sha256"][str(binary)] = sha256(binary)
        vk = prefix / "lib/libvulkan_instinct.so"
        if vk.is_file():
            report["binary_sha256"][str(vk)] = sha256(vk)
        for backend in ("llvmpipe", "instinct"):
            probe = run("renderer", backend, [sys.executable, HERE / "probe-egl.py"], "probe")
            if probe["status"] != "pass":
                continue
            identity = json.loads((args.output / probe["log"]).read_text().splitlines()[-1])
            renderer = identity["renderer"]
            if backend not in renderer or (backend == "instinct" and args.expected_arch not in renderer):
                probe.update(status="error", error=f"wrong renderer: {renderer}")
                save()
                continue
            report["renderers"][backend] = identity
            for case in manifest["piglit"]:
                run(case["name"], backend, [args.piglit_bin / case["binary"], *case["args"], "-auto"], "piglit")
            if args.cts_build:
                cases = [line.strip() for line in args.cts_cases.read_text().splitlines()
                         if line.strip() and not line.lstrip().startswith("#")]
                if not cases or len(cases) != len(set(cases)) or any("*" in case for case in cases):
                    raise ValueError("CTS selection must contain unique, explicit case names")
                report["cts_selection_sha256"] = sha256(args.cts_cases)
                for case in cases:
                    qpa = args.output.resolve() / f"{backend}-{case}.qpa"
                    binary = args.cts_build.resolve() / "modules/gles2/deqp-gles2"
                    item = run(case, backend, [binary, f"--deqp-case={case}", f"--deqp-log-filename={qpa}",
                               "--deqp-surface-width=256", "--deqp-surface-height=256", "--deqp-surface-type=pbuffer",
                               "--deqp-gl-config-name=rgba8888d24s8ms0", "--deqp-visibility=hidden"], "cts", cwd=args.cts_build.resolve())
                    if item["status"] != "timeout":
                        try:
                            item["status"], item["cases"] = cts_result(qpa.read_text(), case, item.get("returncode"))
                        except (OSError, ValueError, KeyError, ET.ParseError) as error:
                            item.update(status="error", error=str(error))
                        save()
                    print(backend, case, item["status"], flush=True)
        if "instinct" in report["renderers"]:
            for binary in ("instinct-srgb8-test", "instinct-wave-test"):
                run(binary, "instinct", [tests / binary])
            for case in manifest["vulkan"]:
                run(case["name"], "instinct", [tests / case["binary"], *case["args"]],
                    driver_log=case["binary"] == "instinct-lanes-hazard-test")
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        report["tests"].append({"name": "runner", "backend": "host", "status": "error", "error": str(error)})
    finally:
        save()
    statuses = {(test["backend"], test["name"]): test["status"] for test in report["tests"]}
    report["reference_regressions"] = [name for (backend, name), status in statuses.items()
                                       if backend == "instinct" and status != "pass"
                                       and statuses.get(("llvmpipe", name)) == "pass"]
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps(report["counts"]), flush=True)
    return int(not report["tests"] or any(test["status"] != "pass" for test in report["tests"]))


if __name__ == "__main__":
    raise SystemExit(main())
