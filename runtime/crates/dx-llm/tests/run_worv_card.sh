#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
# Use the dxcc-sim built with the kit's compiler. --check never opens a device.
set -euo pipefail
[[ $# == 2 ]] || { echo "Usage: $0 /path/to/dx_open_rt|--check byte-kit" >&2; exit 2; }
kit=$(realpath "$2")
sim=${DXCC_SIM:-dxcc-sim}
models=(
    norm delta attention4096 attention8192 embed2 embed4 embed8 gate swiglu qk
    dot8-g4096 dot4-g4096 dot2-g64 dot2-g128 dot2-g256 kv8-pack kv8-expand center2-g256-4096
)

# A truncated export can have a valid SHA256SUMS of its own. Recompute
# exactly the 18 triples that will run and check each graph off device.
(
    cd "$kit"
    export LC_ALL=C
    sha256sum "${models[@]/%/.dxnn}" "${models[@]/%/.in}" "${models[@]/%/.out}" | sort | cmp - <(sort SHA256SUMS)
)
for name in "${models[@]}"; do
    "$sim" run "$kit/$name.dxnn" "$kit/$name.in" /dev/stdout | cmp - "$kit/$name.out"
done
echo "Verified ${#models[@]} WoRV fixtures with dxcc-sim"
if [[ $1 == --check ]]; then exit 0; fi

rt=$(realpath "$1")
[[ -x "$rt" ]]
command -v fuser >/dev/null
scratch=$(mktemp -d "${TMPDIR:-/tmp}/worv-check.XXXXXXXX")
cleanup() {
    local name io
    for name in "${models[@]}"; do
        io="$scratch/$name"
        [[ -d "$io" ]] || continue
        if [[ -L "$io/x_0.bin" ]]; then unlink "$io/x_0.bin"; fi
        if [[ -f "$io/y_0.bin" ]]; then unlink "$io/y_0.bin"; fi
        rmdir "$io"
    done
    rmdir "$scratch"
}
trap cleanup EXIT
for name in "${models[@]}"; do
    mkdir "$scratch/$name"
    ln -s "$kit/$name.in" "$scratch/$name/x_0.bin"
done
mkdir -p /tmp/dx-m1-lfm3
exec 9>/tmp/dx-m1-lfm3/device.lock
flock -x -w 300 9
timeout -k 5s 155s nice -n 19 bash -euc '
    [[ -c /dev/dxrt0 ]]
    if fuser /dev/dxrt0; then echo "DX-M1 busy" >&2; exit 1; fi
    rt=$1 kit=$2 scratch=$3
    shift 3
    for name in "$@"; do
        io="$scratch/$name"
        "$rt" --model "$kit/$name.dxnn" --inputs "$io" --outputs "$io" --frames 1 --fast
        cmp "$kit/$name.out" "$io/y_0.bin"
        echo "byte match $name"
    done
' bash "$rt" "$kit" "$scratch" "${models[@]}"
flock -u 9
