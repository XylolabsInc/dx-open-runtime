<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Performance measurements

TTFT is the time from prompt start to the first token, and TPOT is the time per later token. LLM and VLM rows use 128 input tokens and 128 greedy output tokens at batch 1, starting at 70 °C or below (runs that throttled below 1000 MHz or ended at 85 °C or above are left out). VLMs run without a picture. Graph reloads fall after the first token. TPOT measures the decode steps.

Hosts: AMD Ryzen 5 9600X (6C/12T), AMD B850, 2 TB NVMe SSD (PCIe 5.0 x4), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic), with 64 GB (2x32 GB) DDR5-5200 on the primary benchmark and vision host and 32 GB DDR5-5200 on the secondary LLM and speech host (from 2026-12-15 on). Card: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 3.92 GiB usable LPDDR5), firmware 2.7.6 or 2.8.1, `dxm1-open` 3.2.2 or 3.2.3. The DEEPX columns are the 10-run medians DEEPX published for its [v0.4.3 alpha](https://community.deepx.ai/t/dx-m1-llm-vlm-benchmark-results-alpha-dx-m1-llm-software-v0-4-3/88) on an Intel Core Ultra 7 265K.

The [README](../README.md#llm-and-vlm-benchmarks) lists every published pack, [BENCHMARKS.md](../BENCHMARKS.md) compares single-stream runs with stock DX-RT on the same graphs, and [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md) holds the full accuracy tables and raw CSV.

## Released text LLM packs

Published Hugging Face packs with a DEEPX v0.4.3 alpha figure, ordered by decode speed:

| Pack | Build | NPU memory | Decode (tok/s) | TPOT (ms) | TTFT (ms) | DEEPX v0.4.3 (tok/s) | DEEPX TTFT (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | published pack | 0.57 GiB | 41.62 | 24.03 | 175.67 | 44.20 | 260.0 |
| MiniCPM5-1B | published pack | 1.12 GiB | 41.41 | 24.15 | 220.5 | 37.80 | 259.0 |
| Llama-3.2-1B-Instruct (`w6/`) | published pack | 0.89 GiB | 34.05 | 29.37 | 482.3 | 30.80 | 249.0 |
| Llama-3.2-1B-Instruct (main build) | published pack | 1.29 GiB | 27.97 | 35.75 | 269.1 | 30.80 | 249.0 |
| LFM2.5-1.2B-Instruct | published pack | 1.11 GiB | 27.77 | 36.00 | 290.7 | 33.20 | 188.0 |
| LFM2.5-1.2B-Thinking | published pack | 1.11 GiB | 27.65 | 36.16 | 288.1 | 33.20 | 187.0 |
| LFM3-1.7B | published pack | 2.41 GiB | 24.92 | 40.13 | 267.7 | 22.20 | 286.0 |
| Qwen3-1.7B (main build) | published pack | 2.55 GiB | 23.77 | 42.07 | 415.2 | 21.30 | 373.0 |
| MiniCPM5-2B | published pack | 3.10 GiB | 17.88 | 55.94 | 537.0 | 16.30 | 527.0 |
| LFM2.5-2.6B | published pack | 2.77 GiB | 13.23 | 75.57 | 584.7 | 15.00 | 380.0 |
| Llama-3.2-3B-Instruct | published pack | 3.24 GiB | 11.40 | 87.74 | 699.5 | 12.60 | 590.0 |
| Qwen3-4B (`t6/`) | published pack | 2.91 GiB | 11.12 | 89.90 | 1,583.8 | 11.30 | 803.0 |
| Qwen3-4B (main build, INT8) | published pack | 3.76 GiB | 7.94 | 125.90 | 1,434.4 | 11.30 | 803.0 |

The rows of LFM2.5, MiniCPM5, Llama-3.2-3B and the main builds of Llama-3.2-1B and Qwen3-1.7B are from 28 December 2026 with `dx-open-runtime` v0.7.4, which runs two prompt graphs at a time.

All rows above except the `Qwen3-4B` main INT8 build stay resident in one 3.92 GiB bank together with their prompt graphs (the 2B to 4B packs share weights between prompt and decode graphs). `Qwen3-4B` main does not fit with its prompt graphs and swaps in its decode bank after the first token (3.23 s).

Across 19 published packs, 12 have lower TPOT, 6 have lower TTFT, and 4 have both against DEEPX v0.4.3 alpha. [Comparison data](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/stock-vs-ours.md#deepx-dx-m1).

Other published text packs without a DEEPX v0.4.3 figure (`kanana-2-o-1.3b` 19.12 tok/s, `Qwen2.5-3B-Instruct` 11.49 tok/s, `kanana-2-3b-instruct` 11.23 tok/s, `Qwen2.5-Coder-3B-Instruct` 11.10 tok/s, `Nemotron-3-Nano-4B` 10.53 tok/s `t6/` and 9.16 tok/s main, `Phi-4-mini-instruct` 10.12 tok/s, `Qwen3-4B-Thinking-2507` 9.77 tok/s, `Phi-4-mini-reasoning` 9.76 tok/s, `Qwen3-4B-Instruct-2507` 9.34 tok/s and `Nanbeige4.3-3B` 4.28 tok/s) are in the [README](../README.md#llm-and-vlm-benchmarks) and [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md#text-models).

## Released VLM text decoders

Text decoder without an image. For `Qwen3.5-0.8B`, TTFT comes from `dx-open-runtime` v0.7.0 and decode speed from v0.5.0 (firmware 2.8.1, `dxm1-open` 3.2.2). LFM3-VL-2B, Qwen3-VL-2B-Instruct and Qwen3.5-2B use the 27 December v0.7.2 retests.

| Pack | Build | NPU memory | Decode (tok/s) | TPOT (ms) | TTFT (ms) | DEEPX v0.4.3 (tok/s) | DEEPX TTFT (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PaddleOCR-VL-1.8 | published pack | 0.34 GiB | 78.95 | 12.67 | 1,167 | - | - |
| Qwen3.5-0.8B | published pack | 1.42 GiB | 45.48 | 21.99 | 243.4 | 39.80 | 372.0 |
| LFM3-VL-2B | published pack | 2.62 GiB | 23.34 | 42.84 | 293.99 | 22.20 | 286.0 |
| Qwen3-VL-2B-Instruct | published pack | 2.43 GiB | 22.42 | 44.61 | 615.33 | 21.90 | 349.0 |
| Qwen3.5-2B | published pack | 2.73 GiB | 21.15 | 47.29 | 743.52 | 20.20 | 462.0 |
| granite-docling-v2-2b | published pack | 1.62 GiB | 20.96 | 47.70 | 5,058 | - | - |
| gemma-4-E2B-it | published pack | 2.69 GiB | 14.40 | 69.46 | 424.7 | 15.40 | 747.0 |
| Qwen3-VL-4B-Instruct | published pack | 2.78 GiB | 11.45 | 87.31 | 1,635.7 | 11.40 | 751 |
| Qwen3.5-4B | published pack | 2.98 GiB | 10.85 | 92.19 | 1,582.9 | 10.60 | 1,113 |
| gemma-4-E4B-it | published pack | 3.34 GiB | 9.67 | 103.39 | 915.1 | 9.40 | 1,093 |

`PaddleOCR-VL-1.8` and `granite-docling-v2-2b` read the prompt token by token. DEEPX v0.4.3 alpha reports lower TTFT for `LFM3-VL-2B`, `Qwen3-VL-2B-Instruct`, `Qwen3.5-2B` and `Qwen3.5-4B`.

Qwen3.5-4B's decode figure uses 32 output tokens. Its first-token time uses the 16-row prompt graphs. Gemma 4 E4B uses the three-core graphs of 27 December, medians of four runs with a test build of v0.7.3; one run with the release gave 917.9 ms and 102.99 ms per token. The graphs before that took 1,026.8 ms and 107.5 to 108.2 ms.

On 26 December, a pre-v0.7.2 `dx_open_vlm` build with `--prefill` lowered Gemma-4-E2B's decode time from 78.40 to 69.46 ms/token. The first token took 424.7 ms, down from 428.6 ms. Each value is the median of two runs with 128 input and 128 greedy output tokens, on firmware 2.8.1 and `dxm1-open` 3.2.3. All six runs, including the two warm-ups, produced the same token IDs. DEEPX reports 15.40 tok/s and 747.0 ms TTFT on its PC host. [Pack benchmarks](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX/blob/main/BENCHMARKS.md)

On 27 December, two runs of v0.7.2 with the fused pack gave 69.68 ms per token and 425.5 ms TTFT, with the same 128 greedy output tokens in both runs.

## Vision throughput (3 NPU cores)

5 s cool-gated runs across all three NPU cores on the 64 GB host (`dxm1-open` 3.2.2, firmware 2.7.6), alongside DEEPX's published figures and DX-RT 3.5.1 on the same PC. Single-stream vision and openpilot comparisons on the same `.dxnn` files are in [BENCHMARKS.md](../BENCHMARKS.md).

| Model | Build | Open runtime (FPS) | DEEPX public (FPS) | DX-RT same-host (FPS) |
| --- | --- | ---: | ---: | ---: |
| YOLOv8n | Q-Lite | 506.02 | 447 | 458.14 |
| YOLOv8s | Q-Lite | 365.06 | 380 | 364.15 |
| YOLO11n | Q-Lite | 432.86 | 439 | 420.90 |
| ResNet-50 | `dxcc cnn` (GPTQ+BC) | 1,159.9-1,163.4 | 1,096 | 1,048.3-1,077.0 |
| MobileNetV2 | `dxcc cnn` (GPTQ+BC) | 4,001.4-4,002.1 | 3,604 | 3,479.4-3,488.5 |

DEEPX's published figures on its own host are higher than ours on `YOLOv8s` (380 vs 365.06 FPS) and `YOLO11n` (439 vs 432.86 FPS); on the same PC, the open runtime is ahead of DX-RT 3.5.1 on all five models.

## Prompt size and graph size

Controlled prompt-width and thread comparison from an earlier `dxm1-open` 3.2.2, firmware 2.7.6 series (before the v0.7.0 prefill update):

| Pack and prompt | Prompt graphs, host threads | TTFT (ms) | Decode (tok/s) | TPOT (ms) |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-0.8B, 128 tokens | 16 rows, 4 | 478 | 44.64 | 22.40 |
| Qwen3.5-0.8B, 128 tokens | 128 rows, 4 | 303 | 44.01 | 22.72 |
| Qwen3.5-0.8B, 25 tokens | 16 rows, 4 | 115 | 44.90 | 22.27 |
| Qwen3.5-0.8B, 25 tokens | 128 rows, 4 | 191 | 44.37 | 22.54 |
| LFM3-1.7B, 128 tokens | 128 rows, 1 | 303.4 | 24.68 | 40.52 |
| LFM3-1.7B, 128 tokens | 128 rows, 4 | 278.4 | 24.94 | 40.09 |

## Rerunning a comparison

Keep graphs, prompt IDs and decode length the same, warm up both sides the same way and alternate their order. Record driver, firmware, CPU, compile target, `--threads`, `--spin-us`, prompt graph size and the card's temperature at start and end. Leave `--trace` and `DX_CHECK_OUTPUTS` off.

| CSV column | Time |
| --- | --- |
| `npu_ms` | sum of the graphs' run times on the card |
| `head_ms` | elapsed time of the LM head |
| `head_npu_sum_ms` | sum over the head shards on the card |
| `host_cpu_ms` | CPU time of all threads, including spinning |

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.

## Packed group readback

The LFM3 decoder packs the outputs of eligible fused prompt FFN slices. The dense decoder does the same for eligible three-way FFN2 decode shards, including when the decode bank is loaded after prefill. Set `DX_PACKED_GROUPS=0` to disable this default. `--batch-packed` selects the group-capable decoder when the CLI would otherwise select its resident companion. Use `--batch-packed --plan` to inspect the standalone dense decode bank. LFM3 planning uses `--lfm3 --prefill --plan`.

The runtime validates and relocates copies of the existing DXNN command lists. A group whose lists or memory budget fail the checks uses its original layout. The runtime reads the published DXNN files as-is. The existing `DX_COMPACT_PREFILL_GROUPS` and `DX_COMPACT_DECODE_GROUPS` controls apply independently to optional compaction. Set both to `0` as well when collecting all-plain measurements.
