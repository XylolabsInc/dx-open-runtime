#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
# Optional DKMS install for a clean kernel only. Never unload or replace a driver.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
kernel=$(uname -r)
name=dxm1-open
version=3.0.0
src=/usr/src/$name-$version
test "$EUID" = 0 || { echo "Run as root" >&2; exit 1; }
command -v dkms >/dev/null
command -v modinfo >/dev/null
test -d "/lib/modules/$kernel/build"
for m in dxrt_driver dx_dma; do
    if [[ -d /sys/module/$m ]] || modinfo -k "$kernel" -n "$m" >/dev/null 2>&1; then
        echo "Found $m. Keep the installed driver and use the temporary build." >&2
        exit 1
    fi
done
if [[ -e $src || -L $src || -e /var/lib/dkms/$name/$version ]]; then
    echo "Existing $name source or DKMS registration. Check dkms status." >&2
    exit 1
fi
mkdir -m 0755 "$src"
bash "$here/prepare.sh" "$src"
dkms add -m "$name" -v "$version"
dkms build -m "$name" -v "$version" -k "$kernel"
dkms install -m "$name" -v "$version" -k "$kernel"
dkms status -m "$name" -v "$version"
