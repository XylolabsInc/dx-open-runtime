#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
# Run a single bounded check or measurement after the operator releases the board.
set -euo pipefail
usage() {
    echo "usage: $0 [--sim] --check | --ling-suite LING_KIT | [--sim] {greedy,sample,moe,kda,mla,ling0,ling3,generate,camera,prefix,vattn,flow,road,cabin,english,korean,prompt,enids,koids}-{check,speed} [BASE_KIT | LAYER]" >&2
    exit 2
}
[[ $# -ge 1 ]] || usage
sim=0
if [[ $1 == --sim ]]; then sim=1; shift; [[ $# -gt 0 ]] || usage; fi
mode=$1
base=
if [[ $# == 2 && $mode != kda-* && $mode != mla-* ]]; then base=$(realpath "$2"); fi
cd -- "$(dirname -- "$0")"
root=$PWD
sha256sum --quiet -c SHA256SUMS
select_test() {
    case "$1" in
        greedy-*) binary=$root/qwen; test_name=qwen3_vl_port_text ;;
        sample-*) binary=$root/qwen; test_name=qwen3_vl_port_sample ;;
        moe-*) binary=$root/dispatch; test_name=ling3_dispatch ;;
        kda-*) binary=$root/mixer; test_name=ling3_kda ;;
        mla-*) binary=$root/attention; test_name=ling3_mla ;;
        generate-*) binary=$root/decoder; test_name=ling3_generate ;;
        prefix-*) binary=$root/conditioning; test_name=smolvla_prefix ;;
        ling0-*|ling3-*) binary=$root/decoder; test_name=ling3_full ;;
        vattn-*) binary=$root/vattention; test_name=smolvla_attention ;;
        road-*|cabin-*) binary=$root/pilot; test_name=openpilot_${1%-*} ;;
        camera-*) binary=$root/capture; test_name=smolvla_camera ;;
        flow-*) binary=$root/policy; test_name=smolvla_flow ;;
        prompt-*) binary=$root/text; test_name=tts_prompt ;;
        enids-*|koids-*) binary=$root/text; test_name=tts_text ;;
        english-*|korean-*) binary=$root/speech; test_name=tts_resident ;;
        *) usage ;;
    esac
    case "${1#*-}" in
        check) test_name=${test_name}_bytes ;;
        speed) test_name=${test_name}_speed ;;
        *) usage ;;
    esac
    if ((sim)); then
        binary=$root/simulator
        test_name=$("$binary" --list --format terse | awk -v name="$test_name" '
            $0 ~ "^tests::[[:alnum:]_]+::" name ": test$" {sub(/: test$/, ""); print; ++n}
            END {exit n!=1}')
        return
    fi
    "$binary" --list --format terse | awk -v expect="port::$test_name: test" '$0==expect {n++} END{exit n!=1}'
}
if [[ $mode == --check && $# == 1 ]]; then
    for t in {greedy,sample,moe,kda,mla,ling0,ling3,generate,camera,prefix,vattn,flow,road,cabin,english,korean,prompt,enids,koids}-{check,speed}; do select_test "$t"; done
    for entry in segment checkpoint_bytes checkpoint_speed; do
        ./qwen --list --format terse | awk -v expect="port::qwen3_vl_port_vision_$entry: test" '$0==expect {n++} END{exit n!=1}'
    done
    bash -n run_qwen3_vl_card.sh
    echo "Kit digests and all Linux check and timing entries verified (sim=$sim)"
    exit
fi
if ((!sim)) && [[ $mode == --ling-suite && $# == 2 ]]; then
    # Release the device lock between runs and stop at the first error.
    for run in moe-check ling0-check ling3-check generate-check \
               moe-speed ling0-speed ling3-speed generate-speed \
               generate-speed ling3-speed ling0-speed moe-speed; do
        printf '%s %s\n' "$(date -u +%FT%TZ)" "$run"
        bash "$root/run_hostops_card.sh" "$run" "$base"
    done
    exit
fi
select_test "$mode"
unset DEVICE_QWEN3VL_WRITE_ORACLE LING3_TABLES TTS_WRITE_ORACLE SMOLVLA_WRITE_ATTN LING3_WRITE_FULL
case "$mode" in
    greedy-*|sample-*)
        [[ $# == 2 ]] || usage
        export DEVICE_QWEN3VL_FULL_KIT="$base/text-kit"
        export DEVICE_QWEN3VL_PORT_ORACLE="$root/oracle"
        export DEVICE_QWEN3VL_PORT_PLAN="$root/oracle/held-out.plan"
        export DEVICE_QWEN3VL_SAMPLE="$root/sample"
        (cd "$DEVICE_QWEN3VL_FULL_KIT/g" && sha256sum --quiet -c "$root/sample/base.sha256")
        ;;
    moe-*)
        [[ $# == 2 ]] || usage
        export LING3_KIT="$base" LING3_DISPATCH="$root/ling"
        (cd "$base" && sha256sum --quiet -c "$root/ling/base.sha256")
        ;;
    ling0-*|ling3-*|generate-*)
        [[ $# == 2 ]] || usage
        export LING3_KIT="$base" LING3_RESIDENT="$root"
        if [[ $mode == ling0-* ]]; then export LING3_CASE=w0; else export LING3_CASE=w3; fi
        (cd "$base" && sha256sum --quiet -c "$root/full/base.sha256")
        ;;
    road-*|cabin-*)
        [[ $# == 1 ]] || usage
        export OPENPILOT_KIT="$root/cases"
        ;;
    prefix-*)
        [[ $# == 1 ]] || usage
        export SMOLVLA_RESIDENT="$root"
        ;;
    vattn-*)
        [[ $# == 1 ]] || usage
        export SMOLVLA_ATTN="$root/vattn"
        ;;
    camera-*)
        [[ $# == 1 ]] || usage
        export SMOLVLA_CAMERA="$root/camera"
        ;;
    flow-*)
        [[ $# == 1 ]] || usage
        export SMOLVLA_FLOW="$root/flow"
        ;;
    prompt-*)
        [[ $# == 1 ]] || usage
        export TTS_PROMPT="$root"
        ;;
    enids-*|koids-*|english-*|korean-*)
        [[ $# == 2 ]] || usage
        export TTS_KIT="$base" TTS_RESIDENT="$root/tts" TTS_PROMPT="$root"
        if [[ $mode == english-* || $mode == enids-* ]]; then export TTS_CASE=en_02; else export TTS_CASE=ko_02; fi
        sums=$root/tts/base.sha256
        if [[ $mode == enids-* || $mode == koids-* ]]; then sums=$root/prompt/base.sha256; fi
        (cd "$base" && sha256sum --quiet -c "$sums")
        ;;
    mla-*)
        [[ $# -le 2 ]] || usage
        layer=${2:-03}
        [[ $layer =~ ^[0-9]{1,2}$ ]] && (( 10#$layer < 24 && 10#$layer % 4 == 3 )) || usage
        printf -v LING3_MLA '%s/mla/l%02d' "$root" "$((10#$layer))"
        export LING3_MLA
        ;;
    kda-*)
        [[ $# -le 2 ]] || usage
        layer=${2:-01}
        [[ $layer =~ ^[0-9]{1,2}$ ]] && (( 10#$layer < 24 && 10#$layer % 4 != 3 )) || usage
        printf -v LING3_KDA '%s/kda/l%02d' "$root" "$((10#$layer))"
        export LING3_KDA
        ;;
esac
if ((sim)); then
    exec "$binary" "$test_name" --exact --ignored --test-threads=1 --nocapture
fi
command -v fuser >/dev/null
mkdir -p /tmp/dx-m1-lfm3
exec 9>/tmp/dx-m1-lfm3/device.lock
flock -x -w 60 9
[[ -c /dev/dxrt0 ]] || { echo "Missing /dev/dxrt0" >&2; exit 1; }
idle() {
    local users status=0
    users=$(timeout 3s fuser /dev/dxrt0 2>&1) || status=$?
    [[ $status == 1 && -z $users ]] || { echo "Cannot confirm idle device ($status) $users" >&2; exit 9; }
}
snapshot() {
    printf 'Host load %s\n' "$(cat /proc/loadavg)"
    local vendor=/var/tmp/dx-tools/vendor
    if [[ -x "$vendor/bin/dxcli" ]]; then
        LD_LIBRARY_PATH="$vendor/lib" timeout 5s "$vendor/bin/dxcli" -s
    fi
}
idle
snapshot
timeout -k 5s 135s nice -n 19 "$binary" "port::$test_name" --exact --ignored --test-threads=1 --nocapture
idle
snapshot
