#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the persistent-runner entry points and fault-inject the final status gate."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = yaml.load((ROOT / ".github/workflows/instinct-gpu.yml").read_text(), Loader=yaml.BaseLoader)
JOB = WORKFLOW["jobs"]["rendering"]
STEPS = {step["id"]: step for step in JOB["steps"] if "id" in step}


class Workflow(unittest.TestCase):
    def test_persistent_workers_have_only_trusted_entry_points(self):
        self.assertEqual(set(WORKFLOW["on"]), {"workflow_dispatch", "schedule"})
        self.assertEqual(JOB["runs-on"]["group"], "instinct-gpu")
        self.assertEqual(JOB["environment"]["name"], "instinct-gpu")
        checkout = next(step for step in JOB["steps"] if step.get("uses", "").startswith("actions/checkout@"))
        self.assertEqual(checkout["with"]["ref"], "${{ needs.source.outputs.sha }}")
        source = WORKFLOW["jobs"]["source"]
        self.assertEqual(source["runs-on"], "ubuntu-latest")
        self.assertEqual(source["steps"][0]["with"]["ref"], "vulkan")
        self.assertIn("github.event.repository.default_branch", JOB["if"])

    @unittest.skipUnless(os.name == "posix", "Bash workflow steps")
    def test_meson_and_render_failures_are_independent(self):
        self.assertEqual(STEPS["meson"]["continue-on-error"], "true")
        self.assertEqual(STEPS["rendering"]["continue-on-error"], "true")
        self.assertNotIn("steps.meson", STEPS["rendering"]["if"])
        gate = next(step["run"] for step in JOB["steps"] if step.get("name") == "Preserve all test outcomes")
        for meson_code, rendering_code in ((0, 0), (7, 0), (0, 9)):
            with self.subTest(meson=meson_code, rendering=rendering_code), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                binary = root / "bin"
                binary.mkdir()
                (binary / "meson").write_text('#!/bin/sh\nexit "$FAKE_MESON_EXIT"\n')
                (binary / "python3").write_text(
                    '#!/bin/sh\nmkdir -p "$RUNNER_TEMP/render-results"\n'
                    'printf "rendering collected\\n" > "$RUNNER_TEMP/render-results/evidence"\n'
                    'exit "$FAKE_RENDERING_EXIT"\n')
                for path in binary.iterdir():
                    path.chmod(0o755)
                env = dict(os.environ, PATH=str(binary) + ":" + os.environ["PATH"], RUNNER_TEMP=str(root),
                           ROCM_PATH="/sdk", GPU_DEVICE="0", PIGLIT_BIN="/piglit", CTS_BUILD="/cts",
                           SOURCE_SHA="tested", FAKE_MESON_EXIT=str(meson_code), FAKE_RENDERING_EXIT=str(rendering_code))
                meson = subprocess.run(["bash", "-c", STEPS["meson"]["run"]], env=env)
                rendering = subprocess.run(["bash", "-c", STEPS["rendering"]["run"].replace("${{ matrix.arch }}", "gfx1250")], env=env)
                env.update(GUARDS_OUTCOME="success", MESON_OUTCOME="success" if meson.returncode == 0 else "failure",
                           RENDERING_OUTCOME="success" if rendering.returncode == 0 else "failure")
                result = subprocess.run(["bash", "-c", gate], env=env)
                self.assertTrue((root / "render-results/evidence").is_file())
                self.assertEqual(result.returncode == 0, meson_code == rendering_code == 0)


if __name__ == "__main__":
    unittest.main()
