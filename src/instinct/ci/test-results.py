#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Negative controls for the qualification result parsers; no GPU required."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location("render_runner", Path(__file__).with_name("run-render-regressions.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
spec = importlib.util.spec_from_file_location("matrix", Path(__file__).with_name("compare-results.py"))
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)


class Results(unittest.TestCase):
    def test_boundary_cases_are_in_normal_selection(self):
        manifest = json.loads(Path(__file__).with_name("render-cases.json").read_text())
        cases = {case["name"]: case for case in manifest["vulkan"]}
        for extent in (31, 33, 65):
            case = cases[f"hazards-extent{extent}"]
            self.assertEqual(case["binary"], "instinct-lanes-hazard-test")
            self.assertEqual(case["args"], ["all", str(extent)])
        for name in ("hazards", "batch-raw", "batch-disjoint", "lanes-held-raw", "lanes4-held-raw"):
            self.assertIn(name, cases)

    def test_rehearsal_conflict_cannot_satisfy_held_gate(self):
        rehearsal = b"lanes: conflict 3 <- 0\n"
        measured = b"lanes: completed lane=0\n"
        text = f"held fixture rehearsal: pixel failures=0\nheld fixture measured log starts at byte {len(rehearsal)}\n"
        self.assertFalse(runner.held_trace_result(text, rehearsal + measured, "lanes4-held-raw")["pass"])
        result = runner.held_trace_result(text, rehearsal + b"lanes: conflict 3 <- 0\n", "lanes4-held-raw")
        self.assertTrue(result["pass"])
        self.assertEqual(result["measured_conflicts"], 1)
        self.assertFalse(runner.held_trace_result(text, rehearsal + b"lanes: conflict 1 <- 0\n", "lanes4-held-raw")["pass"])

    def test_held_gate_rejects_missing_failed_and_invalid_rehearsal(self):
        trace = b"lanes: conflict 3 <- 0\n"
        for text in ("", "held fixture rehearsal: pixel failures=1\nheld fixture measured log starts at byte 0\n",
                     "held fixture rehearsal: pixel failures=0\nheld fixture measured log starts at byte 999\n"):
            self.assertFalse(runner.held_trace_result(text, trace, "lanes4-held-raw")["pass"])

    def test_successful_exit_without_held_trace_is_error(self):
        def fake_execute(command, env, log, timeout, cwd):
            log.write_text("claimed success without trace\n")
            return {"returncode": 0}
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(runner, "execute", fake_execute):
            item = runner.run_case("held", "instinct", [sys.executable, "lanes4-held-raw"],
                                   dict(os.environ), Path(directory), 2, driver_log=True)
            self.assertEqual(item["status"], "error")
            self.assertFalse(item["held_trace"]["pass"])

    def test_empty_piglit_is_error(self):
        self.assertEqual(runner.piglit_result("", 0), "error")

    def test_piglit_skip_is_not_pass(self):
        self.assertEqual(runner.piglit_result('PIGLIT: {"result":"skip"}', 77), "skip")

    def test_piglit_failure_beats_pass(self):
        text = 'PIGLIT: {"result":"fail"}\nPIGLIT: {"result":"pass"}'
        self.assertEqual(runner.piglit_result(text, 0), "fail")

    def test_abnormal_exit_is_not_pass(self):
        self.assertEqual(runner.piglit_result('PIGLIT: {"result":"pass"}', -11), "error")

    def test_cts_status_is_preserved(self):
        text = '<TestCaseResult CasePath="case"><Result StatusCode="Fail"/></TestCaseResult>'
        self.assertEqual(runner.deqp_results(text), {"case": "Fail"})

    def test_empty_cts_is_empty(self):
        self.assertEqual(runner.deqp_results("no cases executed"), {})
        self.assertEqual(runner.cts_result("", "requested", 0)[0], "error")

    def test_wrong_cts_case_is_error(self):
        text = '<TestCaseResult CasePath="other"><Result StatusCode="Pass"/></TestCaseResult>'
        self.assertEqual(runner.cts_result(text, "requested", 0)[0], "error")

    def test_cts_skip_is_not_pass(self):
        text = '<TestCaseResult CasePath="case"><Result StatusCode="NotSupported"/></TestCaseResult>'
        self.assertEqual(runner.cts_result(text, "case", 0)[0], "skip")

    def test_cts_exit_disagrees_with_pass(self):
        text = '<TestCaseResult CasePath="case"><Result StatusCode="Pass"/></TestCaseResult>'
        self.assertEqual(runner.cts_result(text, "case", -11)[0], "error")

    def test_duplicate_cts_is_error(self):
        case = '<TestCaseResult CasePath="case"><Result StatusCode="Pass"/></TestCaseResult>'
        with self.assertRaises(ValueError):
            runner.deqp_results(case + case)

    def reports(self):
        return {arch: {"schema": 2, "expected_arch": arch, "finished_utc": "complete",
                       "selection_sha256": "same", "cts_requested": False,
                       "harness_sha256": {"probe-egl.py": "same-probe"},
                       "binary_sha256": {"/lib/libgallium-1.so": "gpu", "/lib/libvulkan_instinct.so": "vk"},
                       "compiler_helper": {"path": "/libexec/instinct-compiler", "sha256": "helper"},
                       "tests": [{"backend": "instinct", "name": "case", "status": "pass", "kind": "exit",
                                  "executable": {"path": "/bin/test", "sha256": "test"}}],
                       "counts": {"pass": 1}, "renderers": {}} for arch in matrix.TARGETS}

    def test_matrix_accepts_matching_provenance(self):
        self.assertTrue(matrix.compare(self.reports())["qualification_passed"])

    def test_matrix_rejects_incomplete_run(self):
        reports = self.reports()
        reports["gfx1250"].pop("finished_utc")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            matrix.compare(reports)

    def test_matrix_rejects_unmatched_selection(self):
        reports = self.reports()
        reports["gfx1250"]["selection_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "unmatched selection"):
            matrix.compare(reports)

    def test_matrix_rejects_unmatched_driver(self):
        reports = self.reports()
        reports["gfx1250"]["binary_sha256"]["/lib/libgallium-1.so"] = "different"
        with self.assertRaisesRegex(ValueError, "driver binary"):
            matrix.compare(reports)

    def test_matrix_preserves_target_only_failure(self):
        reports = self.reports()
        reports["gfx1250"]["tests"][0]["status"] = "fail"
        result = matrix.compare(reports)
        self.assertFalse(result["qualification_passed"])
        self.assertTrue(result["nonpassing"][0]["gfx1250_only"])

    def test_matrix_rejects_changed_test_binary(self):
        reports = self.reports()
        reports["gfx1250"]["tests"][0]["executable"]["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "test executable identities"):
            matrix.compare(reports)

    def test_matrix_allows_relocated_test_binary(self):
        reports = self.reports()
        reports["gfx1250"]["tests"][0]["executable"]["path"] = "/other/test"
        self.assertTrue(matrix.compare(reports)["qualification_passed"])

    def test_matrix_rejects_missing_test_identity(self):
        reports = self.reports()
        reports["gfx1250"]["tests"][0].pop("executable")
        with self.assertRaisesRegex(ValueError, "missing executable identity"):
            matrix.compare(reports)

    def test_matrix_rejects_changed_helper(self):
        reports = self.reports()
        reports["gfx1250"]["compiler_helper"]["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "compiler helper"):
            matrix.compare(reports)

    def test_matrix_allows_relocated_helper(self):
        reports = self.reports()
        reports["gfx1250"]["compiler_helper"]["path"] = "/other/compiler"
        self.assertTrue(matrix.compare(reports)["qualification_passed"])

    def test_matrix_rejects_legacy_provenance(self):
        reports = self.reports()
        reports["gfx1250"]["schema"] = 1
        with self.assertRaisesRegex(ValueError, "schema-2"):
            matrix.compare(reports)

    def test_helper_override_must_be_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            helper = prefix / "libexec/instinct-compiler"
            helper.parent.mkdir()
            helper.write_text("#!/bin/sh\nexit 0\n")
            helper.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "--compiler-helper"):
                runner.compiler_helper(prefix, inherited="/unrecorded/compiler")
            selected = runner.compiler_helper(prefix, helper, "/unrecorded/compiler")
            self.assertEqual(selected["sha256"], runner.sha256(helper))
            self.assertEqual(selected["selection"], "explicit")

    def test_cli_rejects_inherited_helper_before_starting_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "results"
            command = [sys.executable, str(Path(__file__).with_name("run-render-regressions.py")),
                       "--prefix", str(root), "--tests-dir", str(root), "--piglit-bin", str(root),
                       "--expected-arch", "gfx1250", "--output", str(output)]
            result = subprocess.run(command, env=dict(os.environ, INSTINCT_COMPILER_PATH="/unrecorded/compiler"),
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("--compiler-helper", result.stderr)
            self.assertFalse(output.exists())

    def test_probe_interpreters_can_differ_when_script_matches(self):
        reports = self.reports()
        for arch, report in reports.items():
            report["tests"].append({"backend": "instinct", "name": "renderer", "kind": "probe",
                                    "status": "pass", "executable": {"path": "/python", "sha256": arch}})
        self.assertTrue(matrix.compare(reports)["qualification_passed"])
        reports["gfx1250"]["harness_sha256"]["probe-egl.py"] = "changed-probe"
        with self.assertRaisesRegex(ValueError, "unmatched selection"):
            matrix.compare(reports)

    @unittest.skipUnless(os.name == "posix", "POSIX subprocess groups")
    def test_driver_log_survives_failure_abort_and_timeout(self):
        for ending, expected in (("sys.exit(3)", "fail"),
                                 ("resource.setrlimit(resource.RLIMIT_CORE,(0,0)); os.abort()", "fail"),
                                 ("time.sleep(60)", "timeout")):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                code = ("import os,sys,time,resource; from pathlib import Path; "
                        "Path(os.environ['IVK_LH_LOG_FILE']).write_text('retained diagnostic'); " + ending)
                item = runner.run_case("hazard", "instinct", [sys.executable, "-c", code],
                                       dict(os.environ), output, 2, driver_log=True)
                self.assertEqual(item["status"], expected)
                self.assertTrue(item["driver_log_present"])
                self.assertEqual((output / item["driver_log"]).read_text(), "retained diagnostic")

    @unittest.skipUnless(os.name == "posix", "POSIX subprocess groups")
    def test_boundary_case_retains_distinct_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            code = ("import os; from pathlib import Path; "
                    "Path(os.environ['IVK_LH_LOG_FILE']).write_text('boundary trace'); "
                    "print('validation: errors=0 warnings=0')")
            for extent in (31, 33, 65):
                item = runner.run_case(f"hazards-extent{extent}", "instinct", [sys.executable, "-c", code],
                                       dict(os.environ), output, 2, driver_log=True)
                self.assertEqual(item["status"], "pass")
                self.assertTrue(item["driver_log_present"])
            self.assertEqual(len(list(output.glob("*.driver.log"))), 3)

    @unittest.skipUnless(os.name == "posix", "POSIX subprocess groups")
    def test_hazard_success_requires_zero_validation(self):
        for message, expected in (("validation: errors=0 warnings=0", "pass"),
                                  ("validation: errors=1 warnings=0", "error"),
                                  ("validation: errors=0 warnings=1", "error"), ("", "error")):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                code = ("import os; from pathlib import Path; "
                        "Path(os.environ['IVK_LH_LOG_FILE']).write_text('trace'); print(" + repr(message) + ")")
                item = runner.run_case("hazard", "instinct", [sys.executable, "-c", code],
                                       dict(os.environ), Path(directory), 2, driver_log=True)
                self.assertEqual(item["status"], expected)


if __name__ == "__main__":
    unittest.main()
