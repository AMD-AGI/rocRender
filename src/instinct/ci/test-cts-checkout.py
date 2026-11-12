#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exercise the real CTS builder's tracked-source gate without fetching dependencies."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cts-source", type=Path, required=True, help="existing checkout at the builder's pinned revision")
    parser.add_argument("--builder", type=Path, default=Path(__file__).with_name("build-cts.sh"))
    args = parser.parse_args()
    builder = args.builder.resolve()
    revision = re.search(r"^revision=([0-9a-f]{40})$", builder.read_text(), re.M).group(1)
    source = args.cts_source.resolve()
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        parser.error("CTS checkout does not match the builder's pin")
    with tempfile.TemporaryDirectory(prefix="instinct-cts-guard-") as directory:
        root = Path(directory)
        checkout = root / "source"
        subprocess.run(["git", "clone", "--quiet", "--shared", str(source), str(checkout)], check=True)
        tools = root / "tools"
        tools.mkdir()
        marker = root / "fetch-reached"
        stub = tools / "python3"
        stub.write_text('#!/bin/sh\nprintf reached > "$CTS_GUARD_MARKER"\nexit 73\n')
        stub.chmod(0o755)
        env = dict(os.environ, PATH=str(tools) + ":" + os.environ["PATH"], CTS_GUARD_MARKER=str(marker))

        def check(phase, clean=False):
            marker.unlink(missing_ok=True)
            result = subprocess.run(["bash", str(builder), str(root)], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if clean:
                assert result.returncode == 73 and marker.exists(), result.stdout
            else:
                assert result.returncode != 0 and result.returncode != 73 and not marker.exists(), phase + ": source gate accepted modified content"
            print(phase, "PASS", flush=True)

        check("clean tracked source reaches the dependency step", clean=True)
        file = checkout / "CMakeLists.txt"
        file.write_text(file.read_text() + "\n# staged guard negative control\n")
        subprocess.run(["git", "-C", str(checkout), "add", "CMakeLists.txt"], check=True)
        check("staged tracked change rejected")
        subprocess.run(["git", "-C", str(checkout), "reset", "--quiet", "HEAD", "--", "CMakeLists.txt"], check=True)
        check("unstaged tracked change rejected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
