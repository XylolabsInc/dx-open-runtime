<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# LLM decode

Per token, the host reads the embedding, normalizes the hidden state, runs resident layer projections on DX-M1, updates the token mixer and residuals, projects the LM head to logits, and samples the next token ([`dense.rs`](../runtime/crates/dx-llm/src/dense.rs), [`lfm3.rs`](../runtime/crates/dx-llm/src/lfm3.rs), [`driver.rs`](../runtime/crates/dx-llm/src/driver.rs)).

## Dense decoder

Runs `qkv`, `o`, `mlp_in`, and `mlp_out` per layer with host Q/K norms, RoPE, causal GQA or ShortConv, and SwiGLU. Any layer with `lXX_ffn` fuses gate/up, SiLU, and down into one call while spike-heavy layers can stay split. W4/W6 packed graphs use the same `Session` API as INT8; keep graphs paired with their scale tables ([`dense.rs`](../runtime/crates/dx-llm/src/dense.rs)).

`dims.txt` / `zoo.txt` packs supply FP16 embeddings, FP32 norms and RoPE (`rotary.f32`, extrapolating up to 4,096 positions in zoo format), `balanced.f32`, optional `head_scale.f32`, `qkv_scales.f32`, `qkv_bias.f32`, and ShortConv weights ([pack layouts](runtime-reference.md#pack-layouts)).

KV caches are head-major FP32 (`context` contiguous `head_dim` rows per KV head). `--threads` parallelizes heads starting at 64 live positions while preserving per-head reduction order; `--fast-math` changes rounding via faster reductions, softmax, and SwiGLU ([`kernels.rs`](../runtime/crates/dx-llm/src/kernels.rs)).

## LFM3 decoder

LFM3-1.7B has 24 layers (13 ShortConv, 11 gated attention). Pack files: `layout.txt`, `embed.bf16`, `host.f32`, `scales.f32`. Optional `lXX_conv` fuses `operator_in`+`operator_out` (host keeps 6 prior `B*x` rows) and `lXX_ffn` fuses the FFN; the released W6 decode set uses both ([`lfm3.rs`](../runtime/crates/dx-llm/src/lfm3.rs), [LFM3 tools](../tools/README.md#lfm3-17b)).

Attention layers keep head-major FP32 rings (256 positions sliding, full context otherwise), 4 query heads per KV head, threaded from 4 live positions. `--compat-3.0` selects 3.0 f64 attention and libm SwiGLU ([parity](runtime-reference.md#parity-with-30)). LFM3-VL-2B text decode uses `--lfm3` with 128-row prefill graphs; separate image encoders run via the tensor API ([vlm-and-prefill.md](vlm-and-prefill.md)).

## Vocabulary projection

Head shards share one normalized input and hold contiguous vocabulary slices (Qwen3-0.6B: 19 shards; LFM3-1.7B: 18). `Session` batches them via `EXEC_BATCH` when DMA extents allow (`--no-batch` forces serial) and stitches logits in shard order. FFN intermediate slices sum partial residual outputs in slice order; output-channel tiles concatenate ranges. `with_groups` installs batch plans up front, switching to registered I/O above the coherent window ([`session.rs`](../runtime/crates/dx-rt/src/session.rs), [`lfm3.rs`](../runtime/crates/dx-llm/src/lfm3.rs)).

Compare teacher-forced logits before greedy answers when changing packs ([parity.sh](../tools/README.md#c-parity), [accuracy checks](vlm-and-prefill.md#accuracy-checks)).
