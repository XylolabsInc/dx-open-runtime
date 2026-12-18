<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Nemotron-H FP32 checkpoint gate

Run from the repository root on x86-64 Linux. The exporter uses native Transformers `NemotronHForCausalLM` on CPU PyTorch and requires Transformers 5.27.1+ (5.22.1 clamps Mamba2 `time_step_limit` to `(time_step_min, inf)` instead of this checkpoint's `[0, infinity)`, which the exporter rejects).

The pinned BF16 checkpoint widens to 15,894,227,328 bytes of FP32 parameters (14.80 GiB), and the runtime maps 14,244,765,696 bytes of FP32 projections (13.27 GiB) plus BF16 embeddings and host state. Run export and comparison sequentially with at least 32 GiB RAM and 32 GiB free space on a disk-backed temporary directory.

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

The exporter pins `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f` ([checkpoint config](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/config.json), [WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/d2aad4e8c2e761345360926487e081c41c50d1e1/wikitext-2-raw-v1/test)) and supports a pre-staged Hub cache via `--cache-dir` and `--local-files-only`. WikiText-2 cases take the next tokens in the window (or an explicit second line in the IDs file, whose last ID labels the final row) as continuation targets; chat cases use greedy Transformers continuations.

The checker runs the FP32 backend token by token, with `p16`, with `p128`, and with both sizes, checking every prompt and cached decode row for expected shape, finite logits, max absolute error `<= 2e-3`, per-row RMS error `<= 2e-4`, and identical argmax. Any failed row or missing trace exits nonzero.
