<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Performance measurements

TTFT is the time from prompt start to the first token, TPOT the mean time per later token. Prompts have 128 tokens and 128 tokens are decoded greedily unless a table says otherwise; VLMs run without a picture. Model load and bank swaps are not included.

Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 32 GB DDR5-5200 (from 2026-12-15 on), 2 TB NVMe SSD (PCIe 5.0 x4), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Card: DEEPX DX-M1 (4 GB, PCIe 3.0 x4), firmware 2.7.6. The DEEPX columns are the 10-run medians that DEEPX published for its [v0.4.3 alpha](https://community.deepx.ai/t/dx-m1-llm-vlm-benchmark-results-alpha-dx-m1-llm-software-v0-4-3/88) on a Core Ultra 7 265K.

The [README](../README.md#llm-and-vlm-benchmarks) lists the current speed of every published pack, and [BENCHMARKS.md](../BENCHMARKS.md) compares the runtime with DX-RT.

## Released text and VLM packs

| Pack | Driver, prompt rows, host threads | Open TTFT (ms) | Open TPOT (ms) | DEEPX TTFT (ms) | DEEPX TPOT (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B, INT8 | 3.1.0, 16, 6 | 318.2 | 25.36 | 260 | 22.6 |
| Qwen3-1.7B, packed decode | 3.2.2, 16, 6 | 634 | 41.82 | 373 | 46.9 |
| Qwen3.5-0.8B, packed decode and GPTQ prompt FFN | 3.2.2, 128, 4 | 303 | 22.72 | 372 | 25.1 |
| Qwen3.5-2B, packed decode | 3.2.2, 16, 1 | 828 | 47.25 | 462 | 49.5 |
| Qwen3-VL-2B, mixed weights with selected fused FFNs | 3.2.2, 16, 6 | 712 | 44.86 | 349 | 45.6 |
| LFM3-1.7B, packed decode | 3.2.2, 128, 4 | 278.4 | 40.09 | 286 | 45.1 |
| LFM3-VL-2B, packed decode | 3.2.2, 128, 4 | 298.5 | 42.89 | 286 | 45.1 |
| Gemma-4-E2B, INT8 | 3.1.0, 16 | 483.2 | 83.20 | 747 | 64.7 |

Qwen3-0.6B and Gemma-4-E2B are 10-run medians, LFM3-1.7B is a 5-run median, and the others are 5-run means. Runs on driver 3.2.2 started at 70 °C or below; runs that throttled or ended at 85 °C or more are left out.

Qwen3-VL-4B-Instruct as a sharded W6 build decodes in 87.9 ms per token (median of 5 cooled runs, driver 3.2.2, `--fast --spin-us 2000 --fast-math --threads 4 --async-reap`).

## Dense packs with bank swaps

16-row prefill on driver 3.2.2 under sustained load. The decode graphs load after the prompt; that time is not part of TPOT.

| Pack | Open TTFT (ms) | Open TPOT (ms) | Decode-bank load (s) | DEEPX TTFT (ms) | DEEPX TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5-2B | 875.9 | 71.12 | 1.96 | 527 | 61.2 |
| LFM2.5-2.6B | 1,005.3 | 86.79 | 2.45 | 380 | 66.7 |
| Llama-3.2-3B-Instruct | 1,080.8 | 99.49 | 3.00 | 590 | 79.4 |
| Qwen3-4B (DEEPX: W6) | 1,434.4 | 125.90 | 3.23 | 803 | 88.6 |

## Prompt size and graph size

| Pack and prompt | Prompt graphs, host threads | TTFT (ms) | TPOT (ms) |
| --- | --- | ---: | ---: |
| Qwen3.5-0.8B, 128 tokens | 16 rows, 4 | 478 | 22.40 |
| Qwen3.5-0.8B, 128 tokens | 128 rows, 4 | 303 | 22.72 |
| Qwen3.5-0.8B, 25 tokens | 16 rows, 4 | 115 | 22.27 |
| Qwen3.5-0.8B, 25 tokens | 128 rows, 4 | 191 | 22.54 |
| LFM3-1.7B, 128 tokens | 128 rows, 1 | 303.4 | 40.52 |
| LFM3-1.7B, 128 tokens | 128 rows, 4 | 278.4 | 40.09 |

## Rerunning a comparison

Keep graphs, prompt IDs and decode length the same, warm up both sides the same way and alternate their order. Note driver, firmware, CPU, compile target, `--threads`, `--spin-us`, prompt graph size and the card's temperature at start and end. Leave `--trace` and `DX_CHECK_OUTPUTS` off.

| CSV column | Time |
| --- | --- |
| `npu_ms` | sum of the graphs' run times on the card |
| `head_ms` | elapsed time of the LM head |
| `head_npu_sum_ms` | sum over the head shards on the card |
| `host_cpu_ms` | CPU time of all threads, including spinning |
