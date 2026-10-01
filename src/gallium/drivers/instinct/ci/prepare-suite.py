#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare a deqp-runner suite; this never executes tests.

Requires Python 3.11+ (stdlib tomllib); independent of driver build requirements.
The standard deqp-runner version_check field enforces backend-neutral minimum
API versions: GL4.1 + GLES3.1 for gl41 (GLES31 is explicitly included), GL4.5 +
GLES3.2 for gl45. Higher reference versions are accepted. These are prerequisite
gates, not proof of conformance; unsupported-case skips cannot replace them.

Example (run from the Mesa workspace with an existing install directory):
  python3 src/gallium/drivers/instinct/ci/prepare-suite.py \
      --root /path/to/reference-tools --gl-target gl41

Without --root, keep Mesa CI's /deqp-gles, /deqp-gl and /piglit paths.
The default output is install/deqp-$DEQP_SUITE.toml (DEQP_SUITE=instinct).
Use the existing deqp-runner suite command or Mesa deqp-runner.sh; select the
backend via GALLIUM_DRIVER, LIBGL_ALWAYS_SOFTWARE=1, EGL_PLATFORM=surfaceless,
LD_LIBRARY_PATH and LIBGL_DRIVERS_PATH. Do not use GL/GLSL version overrides.

Generate the same suite with --backend llvmpipe for the reference. Build both
backends from the same Mesa source revision/frontend; the old pinned reference
install is not automatically a matched baseline. Keep identical case lists,
arguments, NIR_DEBUG and Piglit environment. Supply the upstream llvmpipe
fails/skips/flakes lists to the standard runner and preserve observed results
outside source history. Add reasoned instinct exceptions only after diagnosis;
this package defines no new failures or blanket skips.

This is surfaceless GL/GLES + Piglit gpu coverage, not complete EGL coverage:
X11/Wayland dEQP-EGL needs the corresponding builds and native display servers.
Piglit GLX cases cannot supply that coverage on surfaceless EGL.
"""

import argparse
import json
import os
from pathlib import Path
import tomllib


def prepare(template, root=None, backend="instinct", gl_target="gl45"):
    text = template.read_text()
    if gl_target == "gl41":
        text = text.replace(
            '    "/deqp-gl/mustpass/gl45-main.txt",\n'
            '    "/deqp-gl/mustpass/gl45-khr-single.txt",',
            '    "/deqp-gl/mustpass/gl41-main.txt",')
        text = text.replace('    "/deqp-gles/mustpass/gles32-khr-main.txt",\n', "")
        text = text.replace("(3[.][2-9]|", "(3[.][1-9]|")
        text = text.replace("(4[.][5-9]|", "(4[.][1-9]|")
    text = text.replace('renderer_check = "instinct"',
                        f"renderer_check = {json.dumps(backend)}")
    if root is not None:
        root = Path(root).resolve()
        # Substitute only TOML path strings, preserving proper escaping.
        import re
        text = re.sub(r'"/(deqp-gles|deqp-gl|piglit)([^"\n]*)"',
                      lambda m: json.dumps(str(root / (m[1] + m[2]))), text)
    suite = tomllib.loads(text)
    if root is not None:
        for entry in suite["deqp"]:
            if not Path(entry["deqp"]).is_file():
                raise FileNotFoundError(entry["deqp"])
            for caselist in entry["caselists"]:
                # Mesa CI compresses lists; local reference installs may not.
                if not Path(caselist).is_file() and not Path(caselist + ".zst").is_file():
                    raise FileNotFoundError(caselist)
        if not Path(suite["piglit"][0]["piglit_folder"]).is_dir():
            raise FileNotFoundError(suite["piglit"][0]["piglit_folder"])
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="directory containing deqp-gles, deqp-gl, piglit")
    parser.add_argument("--backend", choices=("instinct", "llvmpipe"), default="instinct")
    parser.add_argument("--gl-target", choices=("gl41", "gl45"), default="gl45")
    parser.add_argument("--output", type=Path,
                        default=Path("install") / f"deqp-{os.environ.get('DEQP_SUITE', 'instinct')}.toml")
    args = parser.parse_args()
    template = Path(__file__).with_name("deqp-instinct.toml")
    text = prepare(template, args.root, args.backend, args.gl_target)
    args.output.write_text(text)
    print(args.output)


if __name__ == "__main__":
    main()
