#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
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
name=dxrt-driver-dkms
version=2.7.0-2
src=/usr/src/$name-$version
kernel=$(uname -r)
rules=99-dxm1-thunderbolt.rules
patch_file=$base/patches/0001-dxm1-thunderbolt-usb4-resilience.patch
for tool in dkms patch udevadm getent groupadd install flock; do
    command -v "$tool" >/dev/null || die "Missing $tool"
done
exec 9>/run/lock/dxm1-thunderbolt.lock
flock -n 9 || die "Another DX-M1 setup is running."
[[ -r /lib/modules/$kernel/build/Makefile ]] || die "Install headers for $kernel."
[[ -r $patch_file && -r $base/$rules ]] || die "Incomplete driver package."
if ! grep -Fxq "PACKAGE_NAME=\"$name\"" "$src/dkms.conf" ||
   ! grep -Fxq "PACKAGE_VERSION=\"$version\"" "$src/dkms.conf"; then
    die "Expected $src/dkms.conf for $name $version."
fi
if [[ -L /var/lib/dkms/$name/$version/source ]]; then
    [[ /var/lib/dkms/$name/$version/source -ef $src ]] ||
        die "DKMS points at a different source tree."
fi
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

# Both checks use zero fuzz. Never stack a second copy or patch a mixed tree.
apply=(patch -d "$src" -p1 --fuzz=0 --no-backup-if-mismatch)
if "${apply[@]}" --forward --dry-run < "$patch_file" >/dev/null; then
    "${apply[@]}" --forward < "$patch_file"
elif "${apply[@]}" --reverse --force --dry-run < "$patch_file" >/dev/null; then
    echo "Patch already applied."
else
    die "Patch does not match $src. Restore the matching vendor source first."
fi

# The vendor's PRE_INSTALL and POST_INSTALL hooks check this variable
# before stopping dxrt or changing loaded modules.
export DKMS_PACKAGE_UPDATE=1
dkms build -m "$name" -v "$version" -k "$kernel" --force
dkms install -m "$name" -v "$version" -k "$kernel" --force
dkms status -m "$name" -v "$version" -k "$kernel"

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
echo "Reboot to use the rebuilt pair, then run verify-thunderbolt-hotplug.sh."
