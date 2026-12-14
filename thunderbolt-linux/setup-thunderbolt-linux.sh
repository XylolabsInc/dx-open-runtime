#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
set -euo pipefail

die() { printf '%s\n' "$*" >&2; exit 1; }
usage() {
    echo "Usage: $0 --enroll UUID | --authorize UUID | --no-bolt"
    echo "Use --no-bolt only when the PCIe tunnel is already authorized."
}

mode=${1:-}
uuid=${2:-}
case $mode in
    --enroll|--authorize)
        [[ $# == 2 && $uuid =~ ^[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] ||
            die "Supply the full enclosure UUID from boltctl list."
        ;;
    --no-bolt) [[ $# == 1 ]] || die "Unexpected argument" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

[[ $(uname -s) == Linux && $EUID == 0 ]] || die "Run as root on Linux."
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
driver_install=$base/../driver/install.sh
rules=99-dxm1-thunderbolt.rules
for tool in dkms udevadm getent groupadd install flock; do
    command -v "$tool" >/dev/null || die "Missing $tool"
done
exec 9>/run/lock/dxm1-thunderbolt.lock
flock -n 9 || die "Another DX-M1 setup is running."
[[ -r $driver_install && -r $base/$rules ]] || die "Incomplete driver package."
if [[ $mode != --no-bolt ]]; then
    command -v boltctl >/dev/null || die "Install bolt."
    boltctl info "$uuid"
fi

read -r -a args < /proc/cmdline
for flag in pcie_aspm.policy=performance pcie_port_pm=off \
    pci=realloc,hpmmiosize=64M,hpmmioprefsize=512M,hpbussize=0x20; do
    if [[ " ${args[*]} " != *" $flag "* ]]; then
        printf 'Kernel command line missing %s\n' "$flag" >&2
    fi
done

bash "$driver_install"

getent group dxnpu >/dev/null || groupadd --system dxnpu
install -D -m 0644 "$base/$rules" "/etc/udev/rules.d/$rules"
udevadm control --reload-rules
case $mode in
    --enroll) boltctl enroll --policy auto "$uuid" ;;
    --authorize) boltctl authorize "$uuid" ;;
esac
udevadm trigger --action=change --subsystem-match=pci \
    --attr-match=vendor=0x1ff4 --attr-match=device=0x0100
for class in dxrt dx_dma; do
    udevadm trigger --action=change --subsystem-match="$class"
done
udevadm settle --timeout=15
echo "Installed dxm1-open 3.0.0 and Thunderbolt udev rules. Run verify-thunderbolt-hotplug.sh to check."
