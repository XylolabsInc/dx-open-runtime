<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Performance measurements

TTFT is wall time from prompt start to first generated token; TPOT is mean wall time over later tokens (127 steps for 128 generated tokens). Model load and bank swaps are timed separately. CSV columns: `npu_ms` (firmware sum), `head_ms` (elapsed head), `head_npu_sum_ms` (summed shard firmware), `host_cpu_ms` (all process threads via `CLOCK_PROCESS_CPUTIME_ID`, includes spin; [`driver.rs`](../runtime/crates/dx-llm/src/driver.rs), [`dx_open_vlm.rs`](../runtime/crates/dx-cli/src/bin/dx_open_vlm.rs)).

## Released text and VLM packs

Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Accelerator: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), FW 2.7.6. Prompt: 128 tokens; decode: 128 greedy tokens (VLM rows use text input). DEEPX columns are published v0.4.3 alpha PC 10-run medians on Core Ultra 7 265K (PCIe 3.0 x4, 128/128; Qwen3-4B uses W6; [DEEPX v0.4.3](https://community.deepx.ai/t/dx-m1-llm-vlm-benchmark-results-alpha-dx-m1-llm-software-v0-4-3/88)).

| Pack | Open driver, prompt rows, host threads | Open TTFT (ms) | Open TPOT (ms) | DEEPX TTFT (ms) | DEEPX TPOT (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B, INT8 | 3.1.0, 16, 6 | 318.2 | 25.36 | 260 | 22.6 |
| Qwen3-1.7B, packed decode | 3.2.2, 16, 6 | 634 | 41.82 | 373 | 46.9 |
| Qwen3.5-0.8B, packed decode and GPTQ prompt FFN | 3.2.2, 128, 4 | 303 | 22.72 | 372 | 25.1 |
| Qwen3.5-2B, packed decode | 3.2.2, 16, 1 | 828 | 47.25 | 462 | 49.5 |
| Qwen3-VL-2B, mixed weights with selected fused FFNs | 3.2.2, 16, 6 | 712 | 44.86 | 349 | 45.6 |
| LFM3-1.7B, packed decode | 3.2.2, 128, 4 | 278.4 | 40.09 | 286 | 45.1 |
| LFM3-VL-2B, packed decode | 3.2.2, 128, 4 | 298.5 | 42.89 | 286 | 45.1 |
| Gemma-4-E2B, INT8 | 3.1.0, 16 | 483.2 | 83.20 | 747 | 64.7 |

Qwen3-0.6B and Gemma-4-E2B are 10-run medians (Gemma TPOT is decode-only); 3.2.2 Qwen and LFM3-VL are 5-run means starting `<= 70 °C` with alternating order; LFM3-1.7B is a 5-run individually cool-gated median. All release runs excluded clock throttling or end temps `>= 85 °C`; Qwen3-1.7B prewarmed BF16 outlier weights ([pack list](../README.md#llm-and-vlm-benchmarks)).

## Dense packs with bank swaps

3.2.2 Rust 16-row prefill under sustained load (swap time separated from steady TPOT; [`dense.rs`](../runtime/crates/dx-llm/src/dense.rs)):

| Pack | Open TTFT (ms) | Open TPOT (ms) | Decode-bank load (s) | DEEPX TTFT (ms) | DEEPX TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5-2B | 875.9 | 71.12 | 1.96 | 527 | 61.2 |
| LFM2.5-2.6B | 1,005.3 | 86.79 | 2.45 | 380 | 66.7 |
| Llama-3.2-3B-Instruct | 1,080.8 | 99.49 | 3.00 | 590 | 79.4 |
| Qwen3-4B | 1,434.4 | 125.90 | 3.23 | 803 | 88.6 |

## Prompt size and graph size

Qwen3.5-0.8B at `496a7ac` (`--threads 4 --fast --spin-us 2000`, reference mixer, same decode graphs); LFM3-1.7B with 128-row prefill graphs:

| Pack and prompt | Configuration | TTFT (ms) | TPOT (ms) |
| --- | --- | ---: | ---: |
| Qwen3.5-0.8B, 128 tokens | 16-row prompt graphs | 478 | 22.40 |
| Qwen3.5-0.8B, 128 tokens | 128-row prompt graphs | 303 | 22.72 |
| Qwen3.5-0.8B, 25 tokens | 16-row prompt graphs | 115 | 22.27 |
| Qwen3.5-0.8B, 25 tokens | 128-row prompt graphs | 191 | 22.54 |
| LFM3-1.7B, 128 tokens | One thread, cool | 303.4 | 40.52 |
| LFM3-1.7B, 128 tokens | Four threads, cool | 278.4 | 40.09 |
| LFM3-1.7B, 128 tokens | Four threads, warm paired runs | 276.7 | 40.12 |

## Single-stream vision

Same host, DXNN graphs, and FW 2.7.6: 10 warmups, 100 synchronous requests on frame 0 (excluding file I/O and load; byte-identical replay). Stock: driver 2.7.0 + DX-RT 3.5.0 Python. Open: `dxm1-open 3.0.0` + C++ runtime ([README](../README.md#vs-stock-dx-rt)).

| Graph | Stock DX-RT (FPS) | Open runtime (FPS) |
| --- | ---: | ---: |
| ResNet-50 | 415.719 | 464.045 |
| MobileNetV2 | 987.044 | 1,234.318 |
| YOLO11n | 73.740 | 96.034 |
| openpilot Springbock | 79.480 | 95.638 |
| openpilot Super Leicht 2 | 79.546 | 98.455 |

## Rerunning a comparison

Hold graphs, prompt IDs, and decode length fixed; warm up consistently and alternate order. Log driver, firmware, CPU, compile target, threads, spin budget, prefill size, swap duration, page-cache state, and start/end temperature. Keep `--trace` off for timing. Single-graph probe: [`dispatch_bench`](../tools/README.md#dx-m1-dispatch-benchmark); phase attribution: [execution-and-latency.md](execution-and-latency.md#what-the-traces-measure).
