#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
# Observe an operator-controlled idle hotplug. Never open the NPU or write sysfs.
set -euo pipefail
shopt -s nullglob

die() { printf '%s\n' "$*" >&2; exit 1; }
usage() { echo "Usage: $0 [--watch SECONDS] [dddd:bb:dd.f]"; }
watch=0
case ${1:-} in
    --watch)
        [[ ${2:-} =~ ^[1-9][0-9]{0,3}$ ]] || die "Expected 1 to 9999 seconds."
        watch=$2
        shift 2 ;;
    --help|-h) usage; exit 0 ;;
esac
(( $# <= 1 )) || { usage >&2; exit 2; }
bdf=${1:-}
[[ -z $bdf || $bdf =~ ^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]$ ]] ||
    die "Expected a full PCI address such as 0000:05:00.0"
[[ $(uname -s) == Linux ]] || die "Linux sysfs required."

value() {
    local v
    if read -r v 2>/dev/null < "$1"; then printf '%s' "$v"; else printf '?'; fi
}
enumerate() {
    local dev
    devices=()
    for dev in /sys/bus/pci/devices/*; do
        [[ $(value "$dev/vendor") == 0x1ff4 && $(value "$dev/device") == 0x0100 ]] || continue
        devices+=("$dev")
    done
}
check() {
    local path=$1 wanted=$2 actual
    actual=$(value "$path")
    printf '%s = %s\n' "$path" "$actual"
    if [[ $actual != "$wanted" ]]; then
        printf 'Expected %s\n' "$wanted" >&2
        failed=1
    fi
}
inspect() {
    local dev=$1 parent node perm start end flags
    local -a irqs nodes
    local failed=0
    printf 'DX-M1 %s on %s\n' "${dev##*/}" "$(uname -r)"
    [[ -d /sys/bus/pci/drivers/dx_dma_pcie/${dev##*/} ]] || die "dx_dma_pcie is not bound."
    check "$dev/power/control" on
    check "$dev/power/runtime_status" active
    check "$dev/d3cold_allowed" 0
    printf 'Link %s x%s\n' "$(value "$dev/current_link_speed")" "$(value "$dev/current_link_width")"
    [[ -L $dev/iommu_group ]] || echo "No IOMMU group visible." >&2
    read -r start end flags < "$dev/resource" || die "Cannot read PCI resources."
    printf 'BAR0 %s..%s (%s)\n' "$start" "$end" "$flags"
    if (( start == 0 || end - start + 1 != 8 * 1024 * 1024 )); then
        echo "Expected an assigned 8 MiB BAR0." >&2
        failed=1
    fi
    irqs=("$dev"/msi_irqs/*)
    printf 'MSI vectors %d\n' "${#irqs[@]}"
    (( ${#irqs[@]} )) || failed=1
    parent=$(readlink -f "$dev") || die "Endpoint disappeared."
    while [[ -r $parent/class ]]; do
        parent=${parent%/*}
        if [[ $(value "$parent/class") == 0x0604* ]]; then
            check "$parent/power/control" on
        fi
    done
    nodes=(/dev/dxrt[0-9]*)
    (( ${#nodes[@]} )) || die "No dxrt character devices."
    for node in "${nodes[@]}" /dev/dx_dma[0-9]*; do
        [[ -c $node ]] || die "Unexpected device node $node"
        perm=$(stat -c '%G %a' "$node")
        printf '%s %s\n' "$node" "$perm"
        [[ $perm == 'dxnpu 660' ]] || failed=1
    done
    for node in /sys/class/dxrt/dxrt*/recovery/link_state; do
        printf '%s = %s\n' "$node" "$(value "$node")"
    done
    (( failed == 0 )) || die "DX-M1 checks failed."
}

for domain in /sys/bus/thunderbolt/devices/domain*; do
    printf '%s security=%s iommu_dma_protection=%s\n' "${domain##*/}" \
        "$(value "$domain/security")" "$(value "$domain/iommu_dma_protection")"
done
enumerate
(( ${#devices[@]} )) || die "No 1ff4:0100 endpoint. Check boltctl list and lspci -tvnn."
if [[ -n $bdf ]]; then
    target=/sys/bus/pci/devices/${bdf,,}
    [[ " ${devices[*]} " == *" $target "* ]] || die "No DX-M1 at $bdf."
else
    (( ${#devices[@]} == 1 )) || die "Select one of ${devices[*]} by address."
    target=${devices[0]}
fi
inspect "$target"
(( watch )) || exit 0
(( ${#devices[@]} == 1 )) || die "Watch mode requires a single DX-M1."
runtime=(/sys/class/dxrt/dxrt*/recovery/link_state)
(( ${#runtime[@]} == 1 )) || die "Watch mode requires one DXRT recovery status file."
[[ $(value "${runtime[0]}") == ready ]] || die "DXRT is not ready."
echo "Waiting for idle disconnect and reconnect within $watch seconds."
deadline=$((SECONDS + watch))
while [[ -e $target ]]; do
    (( SECONDS < deadline )) || die "No disconnect observed."
    sleep 0.25
done
echo "Disconnect observed."
while (( SECONDS < deadline )); do
    enumerate
    (( ${#devices[@]} <= 1 )) || die "Ambiguous replacement."
    if (( ${#devices[@]} )); then
        target=${devices[0]}
        if [[ -d /sys/bus/pci/drivers/dx_dma_pcie/${target##*/} ]]; then
            if command -v udevadm >/dev/null; then udevadm settle --timeout=5; fi
            if [[ $(value "${runtime[0]}") != ready ]]; then
                sleep 0.5
                continue
            fi
            inspect "$target"
            echo "Re-enumeration, binding and DXRT readiness verified."
            exit 0
        fi
    fi
    sleep 0.5
done
die "DX-M1 did not return with DXRT ready before timeout."
