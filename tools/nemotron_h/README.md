<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Nemotron-H FP32 checkpoint gate

Compares `dx_open_vlm --host-fp32` with Transformers on the CPU. It needs x86-64 Linux, 32 GiB of RAM, 32 GiB free on a disk-backed temporary directory and Transformers 5.27.1 or newer. Run it from the repository root:

```sh
set -eu
NEMOTRON_GATE=$(mktemp -d "${TMPDIR:-/tmp}/nemotron-h-gate.XXXXXX")
export UV_CACHE_DIR="$NEMOTRON_GATE/uv-cache"
uv venv --python 3.14 "$NEMOTRON_GATE/venv"
NEMOTRON_PY="$NEMOTRON_GATE/venv/bin/python"
uv pip install --python "$NEMOTRON_PY" --index https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
uv pip install --python "$NEMOTRON_PY" 'transformers==5.27.1' 'numpy==2.5.5'
export CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 RAYON_NUM_THREADS=16

curl -fsSL 'https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext&config=wikitext-2-raw-v1&split=test&offset=0&length=50' \
  -o "$NEMOTRON_GATE/wiki.json"
"$NEMOTRON_PY" -B - "$NEMOTRON_GATE" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = json.loads((root / "wiki.json").read_text())["rows"]
assert len(rows) == 50
for i, start in enumerate((0, 25)):
    text = "".join(row["row"]["text"] for row in rows[start:start + 25])
    (root / f"wiki-{i:02}.txt").write_text(text, encoding="utf-8")
PY

"$NEMOTRON_PY" -B tools/nemotron_h/prep_nemotron_h.py \
  --work "$NEMOTRON_GATE/export" --cache-dir "$NEMOTRON_GATE/checkpoint-cache" \
  --wikitext-window "$NEMOTRON_GATE/wiki-00.txt" \
  --wikitext-window "$NEMOTRON_GATE/wiki-01.txt" \
  --chat-prompt 'Explain why the Moon has phases in three sentences.' \
  --chat-prompt 'Give two ways to make a bread dough rise more slowly.' \
  --prompt-tokens 257 --decode-steps 8 --threads 16

export CARGO_TARGET_DIR=/tmp/dxm1-nemotronh-target
cargo build --locked --release --manifest-path runtime/Cargo.toml -p dx-cli --bin dx_open_vlm
"$NEMOTRON_PY" -B tools/nemotron_h/check_logits.py \
  --bin "$CARGO_TARGET_DIR/release/dx_open_vlm" --work "$NEMOTRON_GATE/export" \
  --output "$NEMOTRON_GATE/traces" --ctx 2048 --threads 16 --max-abs 2e-3 --max-rms 2e-4
```

The exporter uses the [checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/config.json) at `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f` and the [WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/d2aad4e8c2e761345360926487e081c41c50d1e1/wikitext-2-raw-v1/test). `--cache-dir` with `--local-files-only` uses a Hub cache you already have.

The checker runs token by token, with 16 rows, with 128 rows and with both. Every logit row must be finite, within `2e-3` maximum and `2e-4` RMS error, and have the same argmax. Otherwise it exits nonzero.
