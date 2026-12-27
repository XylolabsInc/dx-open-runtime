<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# VLM text decode and prompt prefill

`dx_open_vlm` runs projections and the LM head on the DX-M1; embeddings, norms, RoPE, attention, recurrent state and token selection run on the host. `kind` in `dims.txt` selects the decoder:

| `kind` | Models | Notes |
| --- | --- | --- |
| `qwen3` | Qwen3-VL | split or fused FFNs, `--outliers` for down projections |
| `qwen35` | Qwen3.5 | attention cache plus Gated DeltaNet state |
| `gemma4` | Gemma 4 | BF16 per-layer embeddings, separate global and sliding attention, shared caches |
| `nemotron_h` | Nemotron-H | [NEMOTRON_H.md](../runtime/NEMOTRON_H.md) |

LFM3-VL runs with [`dx_open_llm --lfm3`](llm-decode.md#lfm3-decoder).

| Pack table | Record |
| --- | --- |
| `graphs.txt` | `NAME IN OUT` |
| `ffn.txt` | `lLL_ffn D F`, a fused FFN; `--no-fused-ffn` ignores it |
| `graph_map.txt` | `NAME FILE [BITS]`, another file for a graph |
| `raw.txt` | graphs that take the normalized input directly and return real outputs |

## Multimodal input and encoders

`dx_open_vlm` (`qwen3`, `qwen35`, `gemma4`) and `dx_open_llm` (dense, `--lfm3`) take image and audio embeddings in place of placeholder tokens, in decode and in batched prefill.

| Options | Input |
| --- | --- |
| `--embeds FILE --splice-token ID`, or `--splice ID:FILE` (repeatable) | embeddings as `.f32`, `.bf16` or `.npy` |
| `--deepstack LAYER:FILE` (repeatable) | Qwen3-VL visual features for a layer; belongs to the `--splice` or `--embeds` before it |
| `--vision-graph FILE --image FILE [--image-token ID] [--vision-preset qwen3-vl\|lfm3-vl\|lfm25-vl\|gemma4\|siglip]` | `.ppm` or a normalized tensor |
| `--audio-graph FILE --audio FILE [--audio-token ID] [--audio-preset qwen3-asr\|whisper\|gemma4]` | `.wav` or a Mel tensor |

An encoder runs first and frees its device memory before the decoder loads. It follows the `IoHints` in the graph's `xylo_ext`, if there are any. Give each image and layer its own filename:

```sh
--splice 151655:front-embeds.f32 --deepstack 0:front-layer-00.f32 --deepstack 1:front-layer-01.f32 \
--splice 151656:side-embeds.f32 --deepstack 0:side-layer-00.f32 --deepstack 1:side-layer-01.f32
```

Published encoders:

- [Qwen3-VL-2B-Vision-DEEPX](https://huggingface.co/Xylolabs/Qwen3-VL-2B-Vision-DEEPX): 448 x 448 input, four FP32 outputs of 196 x 2,048 (image embeddings and three DeepStack features).
- [LFM3-VL-2B-Vision-DEEPX](https://huggingface.co/Xylolabs/LFM3-VL-2B-Vision-DEEPX): 384 x 384 input, 144 x 2,048 embeddings.

DeepStack with dense mega graphs needs a boundary after layer 0: export `l00_mega.dxnn` with only the residual output, `l01_qkv.dxnn` with the next projection, and a `balanced.f32` with one scale block per standalone QKV, starting with layer 0. Such packs cannot have batched prefill graphs. Keep a fully fused `l00_mega.dxnn` in another graph directory.

## Prompt graph sets

`--prefill` runs the prompt in chunks of a fixed number of rows and the head on the last row.

| Path | Files |
| --- | --- |
| Dense `dx_open_llm` | `pXX_{qkv,o,mlp_in,mlp_out}` (usually 16 rows), optional `balanced_prefill.f32`; with `--prefill-dir`, prompt and decode graphs above about 3.82 GiB together are loaded in turn |
| `dx_open_llm --lfm3` | 32- or 128-row `pXX` graphs or tiles, optional `prefill_scales.f32`; `pXX_ffn_tT_J` with `pffn_manifest.json` for fused FFN slices |
| VLM | `prefill.txt` with `NAME_pS IN OUT S` (usually 16 rows) and `scales_prefill.f32` |
| Qwen VLM, 128 rows | `prefill128.txt` and `scales_prefill128.f32`; needs registered buffers |

For dense `dx_open_llm` text inference with `--prefill`, the runtime can pair two complete
32-, 64- or 128-row chunks. Pairing uses FP32 KV, checked execution ABI 4, and co-resident
prompt and decode banks. It is selected when the graph layouts and device memory allow it.
Set `DX_PIPELINE_PREFILL=0` to use serial prefill. The pair shares the original weights and
uses separate inputs, outputs and scratch. Projections that exceed the coherent window can
use registered DMA. Attention and ShortConv still process rows in token order. A remaining
single chunk uses the ordinary prefill path.

The `prefill_pipeline` startup line and `run.json` report the selected path, the number of
installed pairs, and the reason for a serial fallback. The runtime checks room for weights,
commands, ordinary activations and the pair arena on the opened device before upload. The
ordinary graphs register their DMA buffers first. If the locked memory limit then leaves no
room for a pair, the runtime releases the pair arena and gives the reason `pair_dma`. Raise
`ulimit -l` to use pairs. Short prompts, per-row traces, split prompt banks and multimodal
inputs use the ordinary path.

When a pack has `prefill.txt` and `prefill128.txt`, full chunks of 128 tokens use the 128-row graphs. `--prefill-split-rows T` sends a shorter rest to the 16-row graphs if it has fewer than `T` tokens (default 64; `0` uses only 128 rows, `129` only 16). 128-row graphs are faster for long prompts and slower for short ones ([timings](performance.md#prompt-size-and-graph-size)).

Qwen3.5 updates its recurrent state token by token. CPUs with AVX2 or NEON use faster host code for this by default. On x86-64 it gives the same values as the reference code, bit for bit. `--prefill-reference` selects the reference code for the prompt, `DX_QWEN35_FAST_HOST=0` for the whole run. `--prefill-chunked` updates the state in tiles of 16 rows, which lowers the time to the first token slightly but can change a token when two are nearly tied.

### Gemma 4 prompt graphs

The VLM CLI takes token IDs. It warns if a configured `bos_token_id` is absent at the start
of the prompt. The runtime keeps the IDs as supplied. For chat, apply the pack's chat
template and tokenize its result before writing the IDs file.

With the [Gemma 4 E4B pack](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX), pass `--prefill` and point `--graphs` at the directory containing both sets of graphs:

```sh
dx_open_vlm --pack e4b/pack --graphs e4b/graphs --ids prompt.ids \
  --prefill --ctx 512 --max-new 128 --fast --spin-us 2000 --fast-math --threads 4 --output out
```

List each 16-row graph as `NAME_p16 IN OUT 16` in `pack/prefill.txt`. Include `ple_proj_p16` and the QKV, attention output, FFN, PLE gate and PLE up graphs for each layer that owns its K/V in `dims.txt`. The fused `lLL_ffn_p16` entry has the model width in both dimension fields. Write the FP32 input and output scales in manifest order to `pack/scales_prefill.f32`, skipping the fused FFNs. The runtime uses the decode graphs for the shared-KV layers on the last row and for a final chunk of one token.

The E4B text decoder uses 3,581,407,232 bytes (3.34 GiB) of device memory with prefill and the three-core graphs. The earlier pack uses 3,525,488,640 bytes (3.28 GiB) with prefill and 3,511,566,336 bytes (3.27 GiB) without it. Byte-identical WEIGHT sections share the decode allocations. The additional memory covers command lists and the execution buffer. The BF16 embedding tables stay on the host. Omit `--prefill` to run token by token with the same pack.

### Gemma 4 fused decode

Device packs with `pack/gemma4_decode.txt` set to `row-gain-v1` use fused
decode by default. Supply one `lLL_row_gain.dxnn` graph per layer and keep
`l00_qkv.dxnn` for token-by-token decode. With `--prefill`, supply the QKV
graph at `first_shared` and the ordinary prompt graphs. Use the pack's original
projection scales. For intermediate-layer splices, set `DX_GEMMA4_FUSED_DECODE=0`
and supply the ordinary decode graphs.

## Accuracy checks

Compare a pack with an FP32 reference on the same token IDs, with the options you deploy. `--trace` feeds the reference continuation (line 2 of the IDs file) and writes FP32 logits. With a reference folder it writes KL, top-1 agreement and NLL to `<stem>.stats` instead: `--ref DIR` in `dx_open_vlm`, `--ref-topk DIR` in `dx_open_llm`, with `<stem>.lp16` and `<stem>.arg` in `DIR`. `--continuation-only` leaves out the prompt rows. `dx_open_vlm --fp32 dense.bf16` runs the projections on the host from BF16 weights, to check the host side alone.

[LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) on the card has a KL of 0.0474 (WikiText-2) and 0.0360 (chat) with decode graphs, and 0.0310 and 0.0283 with prefill graphs. All 8 greedy chat answers match FP32 at a limit of 384 tokens.
