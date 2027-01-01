#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
set -euo pipefail

if [[ $# != 3 && $# != 5 ]]; then
    echo "usage: $0 CHECK_BINARY KIT_ROOT text-check|vision-check|text-speed|vision-speed [448|640 CAPACITY]" >&2
    exit 2
fi

binary=$(realpath "$1")
kit=$(realpath "$2")
case "$3" in
    text-check)   test_name=qwen3_vl_port_text_bytes ;;
    vision-check) test_name=qwen3_vl_port_vision_bytes ;;
    text-speed)   test_name=qwen3_vl_port_text_speed ;;
    vision-speed) test_name=qwen3_vl_port_vision_speed ;;
    *) echo "unknown run mode $3" >&2; exit 2 ;;
esac

[[ -x "$binary" ]] || { echo "build the Linux card test binary first" >&2; exit 2; }
command -v fuser >/dev/null || { echo "fuser is required for the device-busy check" >&2; exit 2; }

export DEVICE_QWEN3VL_FULL_KIT="$kit/text-kit"
export DEVICE_QWEN3VL_VISION_KIT="$kit/vision-kit"
export DEVICE_QWEN3VL_PORT_ORACLE="$kit/oracle"
export DEVICE_QWEN3VL_PORT_PLAN="$kit/oracle/held-out.plan"
if [[ $# == 5 ]]; then
    [[ $3 == vision-* && ( $4:$5 == 448:256 || $4:$5 == 640:320 ) ]] || {
        echo "invalid camera profile, text capacity or run mode" >&2; exit 2;
    }
    export DEVICE_QWEN3VL_FULL_KIT="$kit/text-$5"
    export DEVICE_QWEN3VL_VISION_KIT="$kit/vision-$4"
    export DEVICE_QWEN3VL_PORT_ORACLE="$kit/oracle-$4"
fi
[[ -f "$DEVICE_QWEN3VL_FULL_KIT/manifest.json" ]] || { echo "missing text kit" >&2; exit 2; }
if [[ $3 == vision-* ]]; then
    [[ -f "$DEVICE_QWEN3VL_VISION_KIT/vision.json" ]] || { echo "missing vision kit" >&2; exit 2; }
else
    [[ -f "$DEVICE_QWEN3VL_PORT_PLAN" ]] || { echo "missing text plan" >&2; exit 2; }
fi
if [[ $# == 5 ]]; then
    [[ -f "$DEVICE_QWEN3VL_VISION_KIT/image.plan" ]] || { echo "missing camera text plan" >&2; exit 2; }
    if [[ $3 == vision-check ]]; then
        image_tokens=196
        [[ $4 != 640 ]] || image_tokens=300
        features="$DEVICE_QWEN3VL_PORT_ORACLE/features.bin"
        predictions="$DEVICE_QWEN3VL_PORT_ORACLE/vision.bin"
        [[ -f "$features" && -f "$predictions" &&
            $(stat -c %s "$features") == "$((4 * image_tokens * 2048 * 4))" &&
            $(stat -c %s "$predictions") == "$((5 * (2048 * 4 + 4)))" ]] || {
            echo "missing or incomplete exact simulator oracle" >&2; exit 2;
        }
    fi
fi

lock=/tmp/dx-m1-lfm3/device.lock
mkdir -p "$(dirname "$lock")"
# Lock wait happens before the timer starts. Including the kill grace, the
# process has at most 160 seconds under the lock. Build and stage outside it.
run_locked() {
    "$binary" --list --format terse | grep -Fx "port::$1: test" >/dev/null || {
        echo "card test binary does not contain the selected test" >&2
        return 2
    }
    flock -x -w 60 "$lock" timeout -k 5s 155s bash -euc '
        [[ -c /dev/dxrt0 ]] || { echo "DX-M1 device node missing" >&2; exit 1; }
        if fuser /dev/dxrt0 >/dev/null 2>&1; then
            echo "DX-M1 device is busy" >&2
            exit 1
        fi
        exec "$1" "port::$2" --exact --ignored --test-threads=1 --nocapture
    ' bash "$binary" "$1"
}

if [[ $# == 3 ]]; then
    run_locked "$test_name"
    exit
fi

# Each hold begins with a new session. The byte checkpoints in temporary
# storage hold the live vision tensors needed by the next block group.
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
blocks=1
[[ $4 != 448 ]] || blocks=2
for ((start=0; start<24; start+=blocks)); do
    export DEVICE_QWEN3VL_FIRST_BLOCK="$start"
    export DEVICE_QWEN3VL_END_BLOCK="$((start + blocks))"
    export DEVICE_QWEN3VL_CHECKPOINT_IN="$scratch/$start"
    export DEVICE_QWEN3VL_CHECKPOINT_OUT="$scratch/$DEVICE_QWEN3VL_END_BLOCK"
    run_locked qwen3_vl_port_vision_segment
    if (( start > 0 )); then rm -rf -- "$DEVICE_QWEN3VL_CHECKPOINT_IN"; fi
done
export DEVICE_QWEN3VL_CHECKPOINT_IN="$scratch/24"
if [[ $3 == vision-check ]]; then
    run_locked qwen3_vl_port_vision_checkpoint_bytes
else
    run_locked qwen3_vl_port_vision_checkpoint_speed
fi
