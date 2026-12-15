<!-- SPDX-License-Identifier: Apache-2.0 -->

# VLM text decode and prompt prefill

`dx_open_vlm` consumes token ID files through `dx-llm::vlm`. It runs decoder projections and vocabulary shards on the NPU, and embeddings, normalization, RoPE, attention or recurrent state, and greedy token selection on the host. Its CLI accepts text token IDs. Separate compiled vision encoders use `dx_open_rt` or the tensor API. The results here cover text prompts. [VLM CLI](../runtime/crates/dx-cli/src/bin/dx_open_vlm.rs) and [tensor API](../runtime/README.md#vision-and-openpilot)

| Decoder | Host state and graph boundary in the code |
| --- | --- |
| Qwen3-VL and Qwen3-style VLM packs | The `qwen3` decoder runs Q/K normalization, RoPE and causal grouped-query attention on the host. It reads separate or fused FFNs. The Qwen3-VL mixed-weight pack uses host outliers on selected down projections. [Qwen3 implementation](../runtime/crates/dx-llm/src/vlm/qwen3.rs) |
| Qwen3.5 | Full-attention layers maintain K/V, and Gated DeltaNet layers keep convolution history and recurrent state. The graph outputs and `dims.txt` must match the layout for each layer type. [Qwen3.5 implementation](../runtime/crates/dx-llm/src/vlm/qwen35.rs) |
| Gemma 4 | The text decoder combines the BF16 per-layer embedding table with a projected input. Global and sliding-window layers use different KV dimensions and rotate queries and keys for their layer type. Shared layers use the source cache selected by `kv_source`. The prefill code uses the batched prefix, then runs the KV-sharing suffix on the last prompt row. [Gemma 4 implementation](../runtime/crates/dx-llm/src/vlm/gemma4.rs) |
| LFM3-VL-2B | The text decoder uses `dx_open_llm --lfm3`, with the attention and ShortConv state described in [LLM decode](llm-decode.md#lfm3-decoder). |

The projector reads `graphs.txt` as `NAME IN OUT` records with scale blocks in graph order. Add `lLL_ffn D F` to `ffn.txt` to replace a layer's decode gate/up and down graphs, or use `--no-fused-ffn` to compare both graph sets when the split files are available. `graph_map.txt` supports `NAME FILE [BITS]` to select a compatible alternate graph. `raw.txt` selects projections that take the norm output directly and return real values. [Pack parsing and projection calls](../runtime/crates/dx-llm/src/vlm/mod.rs)

## Standalone vision encoders

The Qwen3-VL-2B encoder card gives a C++ runner and image preprocessing for its 448 × 448 graph pack. It emits four FP32 blocks of 196 × 2,048, comprising image embeddings and three DeepStack features. The LFM3-VL-2B encoder card gives a separate C++ runner for 384 × 384 inputs, with 144 embeddings of width 2,048 after the projector. The published checks compare encoder outputs against the host reference. The Rust text entry points still take token IDs, so image-feature injection and a full image-to-token benchmark remain open here. [Qwen3-VL-2B vision pack](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Vision-DX-M1) and [LFM3-VL-2B vision pack](https://huggingface.co/Xylolabs/LFM3-VL-2B-Vision-DX-M1)

## Prompt graph sets

Prefill batches a fixed number of prompt rows through each projection, updates the host token state for those rows, and normally runs the head on the final real row. The graph runs at its compiled row count, including a padded tail. Keep the host-state update limited to real rows. This behavior follows from the dense and VLM chunk loops. [Dense prefill](../runtime/crates/dx-llm/src/dense.rs) and [VLM row packing](../runtime/crates/dx-llm/src/vlm/project.rs)

| Path | Graph discovery and scales |
| --- | --- |
| Dense `dx_open_llm` | `--prefill-dir` points to `pXX_{qkv,o,mlp_in,mlp_out}` graphs, typically 16 rows in the released zoo packs. `balanced_prefill.f32` can replace the prefill scale blocks. The decode head supplies the last row's logits. When graph estimates exceed about 3.82 GiB, the session loads prefill plus the head in one bank and loads the decode bank afterwards. |
| LFM3 `dx_open_llm --lfm3` | Its `pXX` projections can have 32 or 128 rows or load shared-input tiles. `prefill_scales.f32` lets prompt projections use their own calibration. If present, `pXX_ffn_tT_J` and `pffn_manifest.json` select fused two-plane slices whose outputs are summed on the host. |
| VLM static copies | `prefill.txt` lists `NAME_pS IN OUT S` records, normally 16 rows, with `scales_prefill.f32` in the same order. For a `raw.txt` decode graph with a scaled prefill twin, divide that twin's input scale block by the scale folded into the norm. |
| Qwen VLM 128-row set | `prefill128.txt` names the input and output projection and one fused FFN for every layer. The FFN record includes `inv_x` and the low-plane scale. The code loads `scales_prefill128.f32`, uses registered I/O for these graphs, and prefers the 128-row set when both sets exist. |

The [pack layout guide](../runtime/README.md#pack-layouts), [VLM projector](../runtime/crates/dx-llm/src/vlm/mod.rs), and [128-row loader](../runtime/crates/dx-llm/src/vlm/project.rs) define the file and graph checks. The larger graphs amortize projection calls on long prompts. On the released Qwen3.5-0.8B build, silicon TTFT for a 128-token prompt fell from 478 to 303 ms with the larger set. On a 25-token prompt it rose from 115 to 191 ms because the larger set still runs 128 rows. Automatic selection by prompt length is an open extension at this revision. [Measurement conditions](performance.md#prompt-size-and-graph-size)

## Qwen prompt mixers

The 128-row graph choice and the host mixer choice are independent. `--prefill-reference` uses the token-by-token mixer inside the batch. Qwen3 defaults to batched causal attention with the same per-row reduction order, which matched the reference in the prefill tests. Qwen3.5 defaults to the recurrent reference mixer. The opt-in `--prefill-chunked` changes the evaluation order of Gated DeltaNet over chunks of 16 rows, and uses batched attention on its full-attention layers. Independent heads run on the `--threads` pool in both prefill and decode. [Mixer selection](../runtime/crates/dx-llm/src/vlm/mod.rs), [DeltaNet implementation](../runtime/crates/dx-llm/src/vlm/qwen35/delta.rs), and [prefill tests](../runtime/crates/dx-llm/src/vlm/prefill_tests.rs)

On Qwen3.5-2B, measured after-prompt WikiText and chat KL were 0.01015 and 0.00677 with the chunked mixer, and 0.01018 and 0.00775 with the reference. In a paired five-round run with a 128-token prompt, 16-row graphs and four host threads, the two mixers took 700.4 and 748.3 ms to first token, respectively. The chunked path moved last bits across INT8 quantization boundaries and lost one near-tied greedy answer in the 33-item set. The reference path scored 21/33, against 20/33 for chunked. This silicon result is why the shipped default preserves the recurrent order. [Default change](https://github.com/XylolabsInc/dx-open-runtime/commit/496a7ac)

## Accuracy checks

Use a fixed tokenizer, prompt template, token sequence and next-token alignment. Teacher forcing feeds the same tokens to the FP32 reference and to DX-M1. Score mean `KL(reference || device)` over the vocabulary, next-token top-1 agreement, and target NLL or perplexity where the scorer provides it. Run prompt and decode with the same flags as deployment. Keep every-row token-by-token scores alongside continuation-only scores and compare a common row set when isolating the prompt path. A Q4_K_M comparison also needs the same rows and a specified evaluation path. The model-card experiments used a llama.cpp run or a model loaded with dequantized weights, depending on the pack and row set.

For `dx_open_vlm`, `--trace` writes FP32 logits, or `--ref DIR` with `--trace` reads matching `<stem>.lp16` and `<stem>.arg` references and writes statistics. With `--prefill --continuation-only`, the prompt runs through the prefill graphs and later teacher-forced rows through decode. `--fp32 dense.bf16` exercises the host decoder with BF16 weights widened on the host. The external PyTorch FP32 evaluation is the model reference. Use a separate greedy answer pass and record wrong, newly lost, near-tied and malformed responses. Small changes in KL can move a near-tied answer, as the Qwen3.5 experiment showed. [VLM scoring code](../runtime/crates/dx-cli/src/bin/dx_open_vlm.rs) and [LFM3 reference generation and evaluation](../tools/README.md#lfm3-17b)

The LFM3-1.7B release measured WikiText-2 KL of 0.0474 and chat KL of 0.0360 on the decode path, and 0.0310 and 0.0283 with prefill graphs. Its eight greedy chat answers matched the FP32 model's eight correct answers at a 384-token budget. This result covers that pack, reference and fixture set. For code changes that should preserve numerics, the [parity check](../tools/README.md#c-parity) compares entire logits and generated token IDs with the matching C++ build.
