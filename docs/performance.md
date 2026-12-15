<!-- SPDX-License-Identifier: Apache-2.0 -->

# Performance measurements

TTFT is elapsed time from prompt execution to the first generated token. TPOT is the mean elapsed time for the later decode tokens in a run, 127 steps for 128 generated tokens. The runtime writes per-stage timings to CSV and separately reports model residency and loading, so a bank swap or cold load needs its own measurement. `npu_ms` sums firmware durations. `head_ms` is elapsed head time and `head_npu_sum_ms` adds firmware durations across head shards. `host_cpu_ms`, when available, measures the calling thread and includes spin. [Timing code](../runtime/crates/dx-llm/src/driver.rs) and [VLM timing code](../runtime/crates/dx-cli/src/bin/dx_open_vlm.rs)

## Released text and VLM packs

The open results below were measured on silicon on a Ryzen 5 9600X with a DX-M1 M.2 over PCIe Gen3 ×4, using 128 prompt tokens and 128 greedy output tokens. VLM rows use text input. DEEPX's comparison columns are the published v0.4.3 alpha PC figures, measured on a Core Ultra 7 265K over PCIe Gen3 ×4 with 128 input and 128 output tokens and a ten-run median. They compare end-to-end stacks and host conditions. DEEPX's Qwen3-4B row uses W6. [DEEPX benchmark and methodology](https://community.deepx.ai/t/dx-m1-llm-vlm-benchmark-results-alpha-dx-m1-llm-software-v0-4-3/88)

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

The Qwen3-0.6B and Gemma results are ten-run medians from the INT8 model-card tests. Gemma's TPOT is the decode-only measurement. The 3.2.2 Qwen and LFM3-VL releases use means of five runs. The first run of each round started at or below 70 °C, with order alternated for paired comparisons. The separate LFM3-1.7B median uses five individually cool-gated runs and rotates configurations and prompts. These release runs excluded clock throttling or end temperatures at or above 85 °C. Record the flags, build revision, context and whether the weight files are in the host page cache when comparing a rerun. Qwen3-1.7B prewarmed the BF16 outlier weights. [Release pack list](../README.md#llm-and-vlm-benchmarks)

## Dense packs with bank swaps

The earlier 3.2.2 Rust runs on the same host class used 16-row prefill and report the following silicon results for packs that exchange a prefill bank for the decode bank. The post-first-token load is given separately from steady TPOT. These runs were taken under sustained load. Compare with the cool-gated runs above only with their conditions in view. [Runtime benchmark table](../README.md#llm-and-vlm-benchmarks) and [bank selection code](../runtime/crates/dx-llm/src/dense.rs)

| Pack | Open TTFT (ms) | Open TPOT (ms) | Decode-bank load (s) | DEEPX TTFT (ms) | DEEPX TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5-2B | 875.9 | 71.12 | 1.96 | 527 | 61.2 |
| LFM2.5-2.6B | 1,005.3 | 86.79 | 2.45 | 380 | 66.7 |
| Llama-3.2-3B-Instruct | 1,080.8 | 99.49 | 3.00 | 590 | 79.4 |
| Qwen3-4B | 1,434.4 | 125.90 | 3.23 | 803 | 88.6 |

## Prompt size and graph size

The Qwen3.5-0.8B run below used the same decode graphs and `496a7ac` with `--threads 4 --fast --spin-us 2000`, with the default reference mixer. The longer graph set changes prompt work and padding. The LFM3-1.7B runs used the same 128-row graph set and differ in host thread count. All rows are silicon measurements with the release conditions above.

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

The DX-RT comparison used the same DXNN graphs, firmware 2.7.6, and a Ryzen 5 9600X over PCIe Gen3 ×4. It repeatedly ran one frame for 100 synchronous requests after ten warmups, excluding file I/O and model setup. The baseline was stock driver 2.7.0 with DX-RT 3.5.0 through its Python binding. The open stack was the 3.0.0 patched driver with the C++ runtime. The comparisons include their respective client overhead. Separate replay frames yielded byte-identical outputs. [Repository benchmark table](../README.md#vs-stock-dx-rt)

| Graph | Stock DX-RT (FPS) | Open runtime (FPS) |
| --- | ---: | ---: |
| ResNet-50 | 415.719 | 464.045 |
| MobileNetV2 | 987.044 | 1,234.318 |
| YOLO11n | 73.740 | 96.034 |
| openpilot Springbock | 79.480 | 95.638 |
| openpilot Super Leicht 2 | 79.546 | 98.455 |

## Rerunning a comparison

Use fixed graph artifacts, prompt IDs and output length. Warm both paths consistently and alternate paired run order. Record driver, firmware, CPU, compile target, thread count, spin budget, prefill size, load or bank-swap durations, and start and end NPU temperature. Disable trace collection for the headline timing and enable it for diagnosis. Compare outputs or accuracy at the same settings. For individual graph calls use [`dispatch_bench`](../tools/README.md#dx-m1-dispatch-benchmark). For full-model attribution, see [execution and latency](execution-and-latency.md#what-the-traces-measure).
