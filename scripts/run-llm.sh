#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# One-command download, tokenize, run, and decode helper for dx_open_llm.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
MODEL="Xylolabs/LFM3-1.7B-DEEPX"
PROMPT="What is the capital of France? Answer in one word."
IDS_FILE=""
MAX_NEW=64
CTX=1280
CACHE_ROOT="${DX_CACHE_DIR:-$HOME/.cache/dx-open}"
DX_OPEN_LLM="${DX_OPEN_LLM:-}"
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] [-- extra dx_open_llm args]

Options:
  --model PATH|REPO  Local model directory or Hugging Face repo ID (default: $MODEL)
  --prompt TEXT      Prompt text encoded with pack/tokenizer.json (default: "$PROMPT")
  --ids FILE         Pre-tokenized space-separated token IDs file (skips Python tokenizer)
  --max-new N        Maximum new tokens to generate (default: $MAX_NEW)
  --ctx N            KV context length (default: $CTX)
  --cache-dir DIR    Download cache root for HF repos (default: $CACHE_ROOT)
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="${2:?Missing model path or HF repo}"; shift 2 ;;
        --prompt) PROMPT="${2:?Missing prompt}"; shift 2 ;;
        --ids) IDS_FILE="${2:?Missing ids file}"; shift 2 ;;
        --max-new) MAX_NEW="${2:?Missing max-new}"; shift 2 ;;
        --ctx) CTX="${2:?Missing ctx}"; shift 2 ;;
        --cache-dir) CACHE_ROOT="${2:?Missing cache dir}"; shift 2 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z $DX_OPEN_LLM ]]; then
    if command -v dx_open_llm >/dev/null 2>&1; then
        DX_OPEN_LLM=$(command -v dx_open_llm)
    elif [[ -x "${PREFIX:-$HOME/.local}/bin/dx_open_llm" ]]; then
        DX_OPEN_LLM="${PREFIX:-$HOME/.local}/bin/dx_open_llm"
    elif [[ -x "${DX_TARGET_DIR:-${CARGO_TARGET_DIR:-/tmp/dx-build}}/release/dx_open_llm" ]]; then
        DX_OPEN_LLM="${DX_TARGET_DIR:-${CARGO_TARGET_DIR:-/tmp/dx-build}}/release/dx_open_llm"
    elif [[ -x "$HERE/runtime/target/release/dx_open_llm" ]]; then
        DX_OPEN_LLM="$HERE/runtime/target/release/dx_open_llm"
    else
        echo "dx_open_llm not found. Run ./scripts/install.sh first." >&2
        exit 1
    fi
fi

if [[ -d $MODEL ]]; then
    MODEL_DIR=$MODEL
else
    MODEL_DIR="$CACHE_ROOT/${MODEL//\//__}"
    if [[ ! -d "$MODEL_DIR/pack" || ! -d "$MODEL_DIR/graphs" ]]; then
        mkdir -p "$MODEL_DIR"
        echo "Downloading $MODEL -> $MODEL_DIR" >&2
        if command -v hf >/dev/null 2>&1; then
            hf download "$MODEL" --local-dir "$MODEL_DIR"
        elif command -v huggingface-cli >/dev/null 2>&1; then
            huggingface-cli download "$MODEL" --local-dir "$MODEL_DIR"
        else
            echo "Install huggingface_hub (pip install huggingface-hub) or pass a local --model directory." >&2
            exit 1
        fi
    fi
fi

PACK_DIR="$MODEL_DIR/pack"
GRAPHS_DIR="$MODEL_DIR/graphs"
test -d "$PACK_DIR" && test -d "$GRAPHS_DIR" || {
    echo "Expected $PACK_DIR and $GRAPHS_DIR under $MODEL_DIR." >&2
    exit 1
}

WORK=$(mktemp -d "${TMPDIR:-/tmp}/dx-run-llm.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

if [[ -n $IDS_FILE ]]; then
    RUN_IDS=$IDS_FILE
else
    TOK_JSON="$PACK_DIR/tokenizer.json"
    test -f "$TOK_JSON" || {
        echo "Missing $TOK_JSON; pass --ids <file> instead." >&2
        exit 1
    }
    RUN_IDS="$WORK/prompt.ids"
    python3 - "$TOK_JSON" "$PROMPT" "$RUN_IDS" <<'PY'
import sys
try:
    from tokenizers import Tokenizer
except ImportError:
    sys.stderr.write("Install the tokenizers package (pip install \"tokenizers<1\") or pass --ids <file>.\n")
    sys.exit(1)
tok = Tokenizer.from_file(sys.argv[1])
ids = tok.encode(sys.argv[2], add_special_tokens=True).ids
if not ids:
    sys.stderr.write("Prompt produced zero tokens.\n")
    sys.exit(1)
with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write(" ".join(str(i) for i in ids) + "\n")
PY
fi

CMD=("$DX_OPEN_LLM" --pack "$PACK_DIR" --graphs "$GRAPHS_DIR" --ids "$RUN_IDS" --max-new "$MAX_NEW" --ctx "$CTX" --output "$WORK/out")
if [[ -f "$PACK_DIR/layout.txt" ]]; then
    CMD+=(--lfm3)
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

"${CMD[@]}"

STEM=$(basename "${RUN_IDS%.*}")
TOK_OUT="$WORK/out/${STEM}.tokens"
if [[ -f $TOK_OUT && -f "$PACK_DIR/tokenizer.json" ]]; then
    python3 - "$PACK_DIR/tokenizer.json" "$TOK_OUT" <<'PY'
import sys
try:
    from tokenizers import Tokenizer
except ImportError:
    print(open(sys.argv[2], encoding="utf-8").read().strip())
    sys.exit(0)
tok = Tokenizer.from_file(sys.argv[1])
ids = [int(x) for x in open(sys.argv[2], encoding="utf-8").read().split() if x.strip()]
print(tok.decode(ids, skip_special_tokens=True))
PY
elif [[ -f $TOK_OUT ]]; then
    cat "$TOK_OUT"
fi
