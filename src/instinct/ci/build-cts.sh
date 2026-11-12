#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build the pinned upstream tools, without installing packages or changing Mesa.
set -euo pipefail
root=${1:?usage: build-cts.sh NEW_TOOL_DIRECTORY [JOBS]}
jobs=${2:-8}
mkdir -p "$root"
root=$(cd "$root" && pwd)
revision=ed5729a4e50de78f577cc043627aef93af8f16f6
if [[ ! -d "$root/source/.git" ]]; then
    git clone --depth 1 --branch opengl-es-cts-3.2.14.0 \
        https://github.com/KhronosGroup/VK-GL-CTS.git "$root/source"
fi
[[ $(git -C "$root/source" rev-parse HEAD) == "$revision" ]]
git -C "$root/source" diff --quiet HEAD --
(cd "$root/source" && python3 external/fetch_sources.py)
gles=$(pkg-config --variable=libdir glesv2)/libGLESv2.so
cmake -S "$root/source" -B "$root/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DDEQP_TARGET=surfaceless \
    '-DSELECTED_BUILD_TARGETS=deqp-gles2;deqp-gles3;deqp-gles31;glcts' \
    -DGLES3_LIBRARIES="$gles"
cmake --build "$root/build" -j "$jobs"
printf '%s\n' "$revision" > "$root/build/revision.txt"
