#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
# Install dxm1-open DKMS modules, replacing any older dxrt-driver-dkms or dxm1-open registration.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
kernel=$(uname -r)
name=dxm1-open
version=3.1.0
src=/usr/src/$name-$version

test "$EUID" = 0 || { echo "Run as root" >&2; exit 1; }
for cmd in dkms modinfo depmod modprobe rmmod; do
    command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 1; }
done
test -d "/lib/modules/$kernel/build" || { echo "Install kernel headers for $kernel" >&2; exit 1; }

if command -v fuser >/dev/null 2>&1; then
    for dev in /dev/dxrt* /dev/dx_dma*; do
        if [[ -e $dev ]] && fuser "$dev" >/dev/null 2>&1; then
            echo "Active client holds $dev. Close all DX-M1 clients first." >&2
            exit 1
        fi
    done
fi

# Stage patched sources before removing any previous /usr/src/dxrt-driver-dkms-* tree.
stage=$(mktemp -d /tmp/dxm1-open-dkms.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
bash "$here/prepare.sh" "$stage"

if [[ -d /sys/module/dxrt_driver ]]; then
    rmmod dxrt_driver
fi
if [[ -d /sys/module/dx_dma ]]; then
    rmmod dx_dma
fi

while IFS=/ read -r pkg ver; do
    [[ -n $pkg && -n $ver ]] || continue
    dkms remove -m "$pkg" -v "$ver" --all
done < <(dkms status 2>/dev/null | awk -F'[,:/ ]+' '$1 == "dxrt-driver-dkms" || $1 == "dxm1-open" {print $1 "/" $2}' | sort -u)

rm -rf /usr/src/dxrt-driver-dkms-* /usr/src/"$name"-*
mv "$stage" "$src"
chmod 0755 "$src"
chown -R root:root "$src"

dkms add -m "$name" -v "$version"
dkms build -m "$name" -v "$version" -k "$kernel"
dkms install -m "$name" -v "$version" -k "$kernel"
depmod -a "$kernel"
modprobe dxrt_driver

dkms status -m "$name" -v "$version"
modinfo -n dx_dma dxrt_driver
ls -l /dev/dxrt* 2>/dev/null || true
