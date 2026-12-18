<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# VLM text decode and prompt prefill

`dx_open_vlm` (`dx-llm::vlm`) runs VLM and hybrid text decode, batched prefill, and scoped vision or audio encoders: projections and LM head run on DX-M1, while embeddings, norms, RoPE, attention or recurrent state, and greedy selection run on host. Standalone vision encoders also run via `dx_open_rt` ([`dx_open_vlm.rs`](../runtime/crates/dx-cli/src/bin/dx_open_vlm.rs), [vision CLI](../runtime/README.md#vision-and-openpilot)).

| Decoder | Host state and graph boundary |
| --- | --- |
| `qwen3` (Qwen3-VL) | Host Q/K norms, RoPE, causal GQA; split or fused FFNs; optional host outliers on down projections ([`qwen3.rs`](../runtime/crates/dx-llm/src/vlm/qwen3.rs)) |
| `qwen35` (Qwen3.5) | Full-attention K/V cache plus Gated DeltaNet conv history and recurrent state matching `dims.txt` ([`qwen35.rs`](../runtime/crates/dx-llm/src/vlm/qwen35.rs)) |
| `gemma4` (Gemma 4) | BF16 per-layer embeddings + projection; separate global/sliding KV dims and RoPE; shared caches via `kv_source`; batched prefix then last-row KV-sharing suffix ([`gemma4.rs`](../runtime/crates/dx-llm/src/vlm/gemma4.rs)) |
| LFM3-VL-2B | Uses `dx_open_llm --lfm3` ([llm-decode.md](llm-decode.md#lfm3-decoder)) |

Pack tables ([`vlm/mod.rs`](../runtime/crates/dx-llm/src/vlm/mod.rs)): `graphs.txt` (`NAME IN OUT`), `ffn.txt` (`lLL_ffn D F`, disabled by `--no-fused-ffn`), `graph_map.txt` (`NAME FILE [BITS]`), `raw.txt` (raw norm input / real output).

## Multimodal input and encoders

- [Qwen3-VL-2B-Vision-DEEPX](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Vision-DEEPX): 448 x 448 input, four FP32 outputs of 196 x 2,048 (image embeddings + 3 DeepStack features).
- [LFM3-VL-2B-Vision-DEEPX](https://huggingface.co/Xylolabs/LFM3-VL-2B-Vision-DEEPX): 384 x 384 input, 144 x 2,048 embeddings post-projector.

Both `dx_open_vlm` (`qwen3`, `qwen35`, `gemma4`) and `dx_open_llm` (`dense`, `--lfm3`) accept multimodal soft-token inputs alongside token prompts ([`multimodal.rs`](../runtime/crates/dx-llm/src/multimodal.rs)):

- Precomputed embeddings: `--embeds FILE --splice-token ID` or repeatable `--splice ID:FILE` (`.f32`, `.bf16`, or NumPy `.npy`), plus `--deepstack LAYER:FILE` for per-layer Qwen3-VL visual residuals. Multiple placeholder token IDs (image and audio) can be spliced into one prompt in both decode and batched prefill.
- Scoped DX-M1 encoders: `--vision-graph FILE --image FILE [--image-token ID] [--vision-preset qwen3-vl|lfm3-vl|lfm25-vl|gemma4|siglip]` for `.ppm` or pre-normalized tensors, and `--audio-graph FILE --audio FILE [--audio-token ID] [--audio-preset qwen3-asr|whisper|gemma4]` for `.wav` or precomputed Mel tensors. Each encoder honors `.dxnn` v9 `xylo_ext` `IoHints` when present, runs in a scoped session, and releases device DRAM before the resident LLM decoder loads.

## Host math and dispatch paths

Default runs keep the reference reduction order and bit-exact greedy argmax. `dx_open_vlm` and `dx_open_llm` share three host-side optimizations ([`host_simd.rs`](../runtime/crates/dx-llm/src/host_simd.rs), [`session.rs`](../runtime/crates/dx-rt/src/session.rs)):

- Zero-copy projection and head dispatch: `Projector::run`, `Projector::run_raw`, `Projector::head`, `dense`, and `lfm3` write normalized inputs and read outputs directly in the coherent window via `Session::run_f32_with` and `Session::run_shared_f32_with`. Greedy decoding without `--trace` fuses output scaling with argmax (`head_argmax`) without writing or rescanning the full logit vector.
- Exact structural speedups: precomputed `RopeTable` caches `sincosf` values once at open, and `vlm::math::attend` splits ring-buffer KV slices into contiguous spans using 4-way `dot4`.
- Optional `--fast-math` (`Numerics::Fast`): enables NEON (`aarch64`) and runtime-dispatched AVX2+FMA (`x86_64`) 4-way attention, SIMD RMSNorm, branchless Cephes SwiGLU/GeGLU/SiLU/sigmoid activations, and SIMD BF16 dots (`cargo run --release -p dx-llm --example host_bench`).

## Prompt graph sets

Prefill runs fixed-row chunks (padding the final tail), updates host state on real rows only, and runs the head on the last real row ([`dense.rs`](../runtime/crates/dx-llm/src/dense.rs), [`vlm/project.rs`](../runtime/crates/dx-llm/src/vlm/project.rs)):

| Path | Graph discovery and scales |
| --- | --- |
| Dense `dx_open_llm` | `--prefill-dir` `pXX_{qkv,o,mlp_in,mlp_out}` (typically 16 rows) + optional `balanced_prefill.f32`; swaps prefill+head and decode banks above ~3.82 GiB |
| LFM3 `dx_open_llm --lfm3` | 32 or 128-row `pXX` or shared-input tiles; optional `prefill_scales.f32`; `pXX_ffn_tT_J` + `pffn_manifest.json` run fused two-plane slices summed on host |
| VLM static copies (`prefill.txt`) | `NAME_pS IN OUT S` (typically 16 rows) + `scales_prefill.f32`; scaled twin of a `raw.txt` decode graph divides its input scale by the norm-folded scale |
| Qwen VLM 128-row (`prefill128.txt`) | 128-row in/out projections + fused FFN (`inv_x`, low-plane scale) + `scales_prefill128.f32`, over registered I/O |

When both `prefill.txt` and `prefill128.txt` are present, `--prefill-split-rows T` (default 64; `0` = 128-only, `129` = 16-only) routes full 128-token chunks to 128-row graphs and tails `< T` to 16-row graphs ([pack layouts](runtime-reference.md#pack-layouts), [`vlm/mod.rs`](../runtime/crates/dx-llm/src/vlm/mod.rs)). On Qwen3.5-0.8B, 128-row graphs cut 128-token TTFT from 478 to 303 ms, while pure 128-row graphs raised 25-token TTFT from 115 to 191 ms ([performance.md](performance.md#prompt-size-and-graph-size)).

## Qwen prompt mixers

Graph width and host mixer are independent. Qwen3 defaults to exact batched causal attention. Qwen3.5 defaults to the recurrent token-by-token mixer (`--prefill-reference` forces it explicitly); opt-in `--prefill-chunked` runs 16-row DeltaNet tiles and batched full attention. Heads parallelize via `--threads` ([`vlm/mod.rs`](../runtime/crates/dx-llm/src/vlm/mod.rs), [`delta.rs`](../runtime/crates/dx-llm/src/vlm/qwen35/delta.rs), [`prefill_tests.rs`](../runtime/crates/dx-llm/src/vlm/prefill_tests.rs)).

On Qwen3.5-2B (5 paired rounds, 128-token prompt, 16-row graphs, 4 threads), chunked vs reference gave 700.4 vs 748.3 ms TTFT and 0.01015/0.00677 vs 0.01018/0.00775 continuation WikiText/chat KL, but last-bit rounding crossed INT8 boundaries and lost one near-tied greedy item (20/33 vs 21/33), so the recurrent order stays default ([`496a7ac`](https://github.com/XylolabsInc/dx-open-runtime/commit/496a7ac)).

## Accuracy checks

Fix tokenizer, template, token sequence, and alignment; teacher-force identical tokens to score `KL(reference || device)`, top-1 agreement, and NLL on every-row and continuation-only sets under deployment flags. `dx_open_vlm --trace [--continuation-only]` dumps FP32 logits or scores against `--ref DIR` (`<stem>.lp16` + `.arg` -> `<stem>.stats`); `--fp32 dense.bf16` checks host math in BF16 ([`dx_open_vlm.rs`](../runtime/crates/dx-cli/src/bin/dx_open_vlm.rs), [LFM3 tools](../tools/README.md#lfm3-17b)).

Released LFM3-1.7B silicon scores: WikiText-2 / chat KL `0.0474 / 0.0360` (decode) and `0.0310 / 0.0283` (prefill), matching all 8/8 FP32 greedy chat answers at a 384-token budget. Bit-exact C++ regression checks: [parity.sh](../tools/README.md#c-parity).
