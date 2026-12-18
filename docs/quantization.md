<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Quantization and packed projections

## Weight and scale layout

Weight width and activation format are separate. DX-M1 executes signed W2, W4, W6, and W8 tiles with INT8 activations; `Session` uploads blobs opaquely ([`session.rs`](../runtime/crates/dx-rt/src/session.rs), [compiler FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md)).

Full-width linear weight sections hold FP32 output scales and biases followed by 64-output-channel tiled groups, one row per input channel: width `w` packs signed two's-complement lanes LSB-first in `8 * w` bytes/row ([compiler FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md#3a-packed-weights), [`dxnn`](../runtime/crates/dxnn/src/lib.rs)).

Per-projection host scales: scaled paths multiply inputs by channel scales, divide by row absmax gain, and invert both after the graph. Fused decode FFNs and `raw.txt` graphs consume normed states directly (input scales folded into norm). Fused 128-row prompt FFNs take host two-plane INT8 inputs and return real outputs. Scale files (`balanced.f32`, `balanced_prefill.f32`, `head_scale.f32`, `scales.f32`, `prefill_scales.f32`) must match their graphs ([`dense.rs`](../runtime/crates/dx-llm/src/dense.rs), [`lfm3.rs`](../runtime/crates/dx-llm/src/lfm3.rs), [`vlm/mod.rs`](../runtime/crates/dx-llm/src/vlm/mod.rs)).

## INT8 input and outliers

`FORMATTED` INT8 inputs bypass device-side conversion (the host writes INT8 codes directly; [compiler FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md#4c-many-pixels)). `device_input_q` (scalar/AVX2/NEON) reproduces DX-M1's fixed `[-1, 1]` input conversion grid (`INV = 127.498046875`, `OFF = -0.5019378662`), where exact zero maps to code `-1` rather than `0`. Two-plane prompts use static `inv_x` and `k` to encode a coarse INT8 plane plus a scaled residual INT8 plane (FP24 product, ties-to-even, clamped per plane) inside each 64-channel block ([`quant.rs`](../runtime/crates/dx-llm/src/quant.rs), [`vlm/project.rs`](../runtime/crates/dx-llm/src/vlm/project.rs)).

Split down projections handle input spikes by ranking channels by `abs(x * scale)` per token, zeroing top-`k` channels before NPU gain, and adding BF16 weight columns in host FP32 (`outlier_k.txt` + `down_wt.bf16` for dense; `--outliers` with `outliers.txt` + `outliers_wt.bf16` for VLM and matching scaled prefill twins). Fused FFNs cannot apply per-token host outliers because intermediates stay on device.

In Qwen3-VL-2B (8 host outlier channels per split down projection), fusing layer 27 alone raised every-row chat KL from 0.0789 to 0.1502; the 15-fused-layer pack gave 0.1683 every-row chat KL vs 0.1312 for Q4_K_M due to static grid clipping on chat-template spikes. Keeping 16-row prompt graphs scaled gave 0.0325 continuation chat KL vs 0.0875 for Q4_K_M and 30/33 greedy answers ([accuracy checks](vlm-and-prefill.md#accuracy-checks)).

## Packed weight measurements

Silicon parity: LFM3 `gate_up`/`down` packed tiles, 114 LFM3 W4/W6 graphs, and 40 GPTQ W6 attention/head graphs matched INT8 storage of identical integer weights byte for byte. Single-core firmware time vs 3-core concurrent throughput ([execution-and-latency.md](execution-and-latency.md#multiplier-and-dram-limits)):

| LFM3 graph or metric | W8 | W6 | W4 | W2 |
| --- | ---: | ---: | ---: | ---: |
| `gate_up` firmware time (µs) | 756 | 614 | 600 | 543 |
| `down` firmware time (µs) | 489 | 416 | 409 | 381 |
| `gate_up` throughput (graphs/s) | 1,368 | 1,819 | 2,668 | 3,858 |
| `down` throughput (graphs/s) | 2,705 | 3,520 | 4,890 | 6,615 |

LFM3 emulator sweep (per-channel GPTQ, INT8 activations, two-plane FFNs, chat calib): WikiText/chat KL was 0.016/0.0075 (W8), 0.046/0.040 (W6), 0.308/0.314 (W4), and 0.080/0.081 for a 5.22-bit mix (41% W4). Silicon W6 accuracy: [vlm-and-prefill.md](vlm-and-prefill.md#accuracy-checks).

In DX-COM 2.5.1, `wbit` changes no command word and models store INT8 weights (the local weight probe in `tools/README.md` covers INT8 only); use `dxcc pack` for packed 6-, 4-, and 2-bit tile storage ([dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler), [weight probe](../tools/README.md#weight-layout-probe)).
