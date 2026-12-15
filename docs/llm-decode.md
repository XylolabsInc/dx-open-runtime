<!-- SPDX-License-Identifier: Apache-2.0 -->

# LLM decode

For one token, the decoder reads its embedding on the host, normalizes the hidden state, runs the layer projections, updates the token mixer, adds the residuals, and passes the state to the next layer. The head projects the final normalized state to logits. The host picks the next token from those logits and feeds it into the next forward step. Compile and load a graph pack once for repeated tokens. [Dense forward](../runtime/crates/dx-llm/src/dense.rs), [LFM3 forward](../runtime/crates/dx-llm/src/lfm3.rs), and [generation driver](../runtime/crates/dx-llm/src/driver.rs)

## Dense decoder

The dense path runs `qkv`, `o`, `mlp_in` and `mlp_out` graphs per layer. Between projections it applies model-specific Q/K norms, RoPE and causal attention or ShortConv, and computes the gate/up product on the host. Packs with `lXX_ffn` can fuse gate/up, SiLU and down into one graph. The host still owns norms and residual additions. Packed W4 and W6 graphs follow the same session API as INT8-weight graphs. Match the graph and host scale table together. [Graph selection and layer math](../runtime/crates/dx-llm/src/dense.rs)

Qwen3 packs use the dense path with Q/K normalization. The `dims.txt` and `zoo.txt` variant supplies shapes and per-layer mix choices, and `qkv_scales.f32`, `qkv_bias.f32`, or ShortConv weights can supply model-specific data. A dense pack uses FP16 embeddings, FP32 norm and RoPE data, and `balanced.f32` and optional `head_scale.f32` for projection scaling. The extended RoPE path derives frequencies from the pack's own table for positions past it, up to 4,096 positions for the zoo format. [Dimensions and pack loading](../runtime/crates/dx-llm/src/dense.rs) and [pack layouts](../runtime/README.md#pack-layouts)

Keys and values each occupy a head-major FP32 cache per attention layer. For a dense KV head, its `context` rows are contiguous, with `head_dim` scalars per row. Q and K receive RoPE before insertion or use. Grouped-query attention reuses the matching KV head for its query group. `--threads` parallelizes independent heads from 64 live positions in the dense path and preserves each head's reduction order. The parity mode and `--fast-math` choice control the arithmetic separately. `--fast-math` changes rounding through different reductions and softmax and SwiGLU kernels. [Cache writes and thread selection](../runtime/crates/dx-llm/src/dense.rs) and [host kernels](../runtime/crates/dx-llm/src/kernels.rs)

## LFM3 decoder

LFM3-1.7B uses 24 layers, with 13 ShortConv mixers and 11 gated attention mixers. The pack contains `layout.txt`, `embed.bf16`, `host.f32`, and `scales.f32`. The runtime uses split `operator_in` and `operator_out` graphs around host ShortConv or attention. For convolution layers an optional `lXX_conv` graph runs the whole operator with the host maintaining the prior six `B*x` rows. Optional `lXX_ffn` graphs implement the whole FFN. The released packed decode set uses those fused operators and FFNs with W6 weights, paired with different prompt graphs. [LFM3 layout and graph discovery](../runtime/crates/dx-llm/src/lfm3.rs) and [model preparation](../tools/README.md#lfm3-17b)

Each LFM3 attention layer stores FP32 K and V in head-major rings. A sliding layer keeps up to 256 positions, and a full layer keeps the configured context. The default attention kernel processes four query heads per KV head, with per-head score and value accumulation in FP32. Threaded attention starts at four live positions in the default path. `--compat-3.0` selects the earlier f64 attention and host SwiGLU for comparison with the C++ 3.0 build. [Ring and numeric kernels](../runtime/crates/dx-llm/src/lfm3.rs) and [parity conditions](../runtime/README.md#parity-with-30)

The LFM3-VL-2B text decoder runs through the same `--lfm3` path with its own compiled pack. Its released text-prefill numbers use 128-row projections. Separate image encoder graphs can run through the tensor API. See the [VLM guide](vlm-and-prefill.md) for the boundary between those pieces.

## Vocabulary projection

The head shards read the same normalized embedding-sized input when their pack scales are shared, with each shard holding a contiguous vocabulary range. The runtime makes shared-input batches that fit the plan and DMA extent, then assembles the logits in shard order before sampling. Compatible graphs fall back to serial execution when a batch cannot fit. `--no-batch` is a serial comparison. Qwen3-0.6B uses 19 head shards in the documented pack, including a shorter last shard. The released LFM3-1.7B uses 18. [Dense head and dimensions](../runtime/crates/dx-llm/src/dense.rs) and [LFM3 pack](../runtime/README.md#pack-layouts)

For an FFN split over intermediate channels, every slice consumes the same input and emits a partial result at residual width. Sum those partial outputs in slice order after completion. For output-channel tiles of one projection, concatenate the declared logical output ranges. The `with_groups` session path installs these plans up front, with registered I/O when the full span cannot fit the coherent window. [Grouped execution](../runtime/crates/dx-rt/src/session.rs) and [LFM3 prefill slices](../runtime/crates/dx-llm/src/lfm3.rs)

Use the pack's tokenizer and chat template to produce the IDs. For an LFM3 pack, the [reference export](../tools/README.md#lfm3-17b) builds the host files and reference data, and the package command builds the projection set. When modifying a pack, compare teacher-forced rows before comparing greedy outputs. The [parity script](../tools/README.md#c-parity) describes the reference build, and [accuracy checks](vlm-and-prefill.md#accuracy-checks) cover FP32 comparisons.
