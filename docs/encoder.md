<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Resident encoders

Use the matching compiler's `tools/encoder/export.py` for each model and
input geometry. Keep the graph files, tables, calls and manifest together.
An encoder plan has no generation entry point. The runner checks graph
shapes, table and activation ranges, readbacks and total device allocation
before loading. The examples below run offline.

```sh
dx_open_llm --embed --pack "$TEXT" --plan
dx_open_llm --embed --pack "$TEXT" --ids ids.txt --output unit.f32 --simulate "$SIM"
dx_open_encoder --pack "$SPEECH" --plan
dx_open_encoder --pack "$SPEECH" --input features.f32 --output ids.u32 --simulate "$SIM"
dx_open_encoder --pack "$VISION" --plan
dx_open_encoder --pack "$VISION" --input patches.f32 --output projected.f32 --simulate "$SIM"
```

Set SIM to the path of dxcc-sim. Omitting `--simulate` selects the device
except for `--plan`. Use `--hybrid` to compare host math with the same
packed projections. Both paths need an encoder bank. They do not accept
decoder prefill packs.

* Qwen3-Embedding-4B and EmbeddingGemma 2 take exactly the compiled count
  of unpadded text IDs. The only output is a little-endian FP32 vector.
* Granite Speech TurboCTC and Nemotron 3.5 ASR Streaming take FP32 feature
  rows and emit little-endian uint32 IDs. Preserve blank IDs. The latter
  emits one ID per joint decision and may emit several per frame. The
  default prompt, lookahead and symbol limit are fixed during export.
* Granite Vision and Gemma 4 E2B take patch rows in their model's input
  layout. The command line exports final FP32 rows for comparison. Read
  each layer's rows consecutively in manifest order. The number of rows
  in each group is `frames`, the width is `output`.

In Rust, obtain `Plan::vision_spans()` before consuming the plan with
`Plan::run(input, false)`. This skips the export suffix. Keep the returned
ResidentSession alive. Each span pairs a decoder layer index with a byte
range relative to that session's arena. The ranges are local to one
session and cannot be reused after loading a different graph bank. This
API does not change the multimodal decoder or splice generated features
into a new session. For transfers and residency see
[encoder plans](../runtime/crates/dx-llm/src/resident/encoder.rs).
