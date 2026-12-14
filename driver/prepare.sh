#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:?Pass an empty build directory}
src=${DX_SOURCE:-/usr/src/dxrt-driver-dkms-2.7.0-2}
test -f "$src/modules/rt/dxrt_drv.c"
mkdir -p "$out"
out=$(cd "$out" && pwd)
if [[ -n $(ls -A "$out") ]]; then
    echo "Build directory must be empty" >&2
    exit 1
fi
cp -R "$src/modules" "$src/release.ver" "$out/"
if [[ -f "$src/build.ver" ]]; then cp "$src/build.ver" "$out/"; fi
for patch in "$here"/patches/*.patch; do
    git -C "$out" apply --check --whitespace=error-all "$patch"
    git -C "$out" apply "$patch"
done
cp "$here/dkms.conf" "$out/"
