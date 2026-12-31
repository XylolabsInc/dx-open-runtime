#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Download a published Hugging Face .n40pack bundle and run it with npu40-rt pack-llm.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
REPO="Xylolabs/Qwen3-1.7B-NPU40"
# The card's Global8 file (needs npu40-rt >= v0.1.1); --s8 picks the single-core S8 file.
GLOBAL8_FILE="qwen3_1p7b_w8a16o16_global8.n40pack"
S8_FILE="qwen3_1p7b_w8a16o16_s8.n40pack"
FILE="$GLOBAL8_FILE"
PROMPT="What is the capital of France? Answer in one word."
MAX_TOKENS=64
CACHE_ROOT="${NPU40_CACHE_DIR:-$HOME/.cache/npu40-open}"
NPU40_RT="${NPU40_RT:-}"
EXTRA_ARGS=()
CHAT=1

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] [-- extra npu40-rt pack-llm args]

Options:
  --repo REPO        Hugging Face repo ID (default: $REPO)
  --file PATH        .n40pack filename inside repo (default: $FILE)
  --s8               Use the S8 W8A16 file ($S8_FILE) instead of Global8
  --prompt TEXT      Prompt text (default: "$PROMPT")
  --max-tokens N     Maximum new tokens to generate (default: $MAX_TOKENS)
  --no-chat          Disable --chat template wrapping (needed for base models)
  --mock             Run against MockDevice (no hardware required)
  --cpu-sim          Run exact host CPU simulation (no hardware required)
  --json             Print JSON output
  --cache-dir DIR    Download cache root (default: $CACHE_ROOT)
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo) REPO="${2:?Missing repo}"; FILE=""; shift 2 ;;
        --file) FILE="${2:?Missing file}"; shift 2 ;;
        --s8) FILE="$S8_FILE"; shift ;;
        --prompt) PROMPT="${2:?Missing prompt}"; shift 2 ;;
        --max-tokens) MAX_TOKENS="${2:?Missing max-tokens}"; shift 2 ;;
        --no-chat) CHAT=0; shift ;;
        --mock|--cpu-sim|--json) EXTRA_ARGS+=("$1"); shift ;;
        --cache-dir) CACHE_ROOT="${2:?Missing cache dir}"; shift 2 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z $NPU40_RT ]]; then
    if command -v npu40-rt >/dev/null 2>&1; then
        NPU40_RT=$(command -v npu40-rt)
    elif [[ -x "${PREFIX:-$HOME/.local}/bin/npu40-rt" ]]; then
        NPU40_RT="${PREFIX:-$HOME/.local}/bin/npu40-rt"
    elif [[ -x "$HERE/target/release/npu40-rt" ]]; then
        NPU40_RT="$HERE/target/release/npu40-rt"
    elif [[ -n ${CARGO_TARGET_DIR:-} && -x "$CARGO_TARGET_DIR/release/npu40-rt" ]]; then
        NPU40_RT="${CARGO_TARGET_DIR}/release/npu40-rt"
    else
        echo "npu40-rt not found. Run ./scripts/install.sh first." >&2
        exit 1
    fi
fi

if [[ -z $FILE ]]; then
    echo "Specify --file <name.n40pack> when using a custom --repo." >&2
    exit 2
fi

MODEL_DIR="$CACHE_ROOT/${REPO//\//__}"
LOCAL_FILE="$MODEL_DIR/$FILE"
mkdir -p "$(dirname "$LOCAL_FILE")"

if [[ ! -f $LOCAL_FILE ]]; then
    echo "Downloading $REPO/$FILE -> $LOCAL_FILE" >&2
    if command -v hf >/dev/null 2>&1; then
        hf download "$REPO" "$FILE" --local-dir "$MODEL_DIR" >&2
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$REPO" "$FILE" --local-dir "$MODEL_DIR" >&2
    elif command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 -o "$LOCAL_FILE.part" "https://huggingface.co/$REPO/resolve/main/$FILE"
        mv "$LOCAL_FILE.part" "$LOCAL_FILE"
    else
        echo "Install huggingface_hub (hf / huggingface-cli) or curl to download $REPO/$FILE." >&2
        exit 1
    fi
fi

CMD=("$NPU40_RT" pack-llm "$LOCAL_FILE" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS")
if [[ $CHAT -eq 1 ]]; then
    CMD+=(--chat)
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

exec "${CMD[@]}"
