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

Earlier decode runs (`dx-open-runtime` before v0.1.2, 128-token prompt, 128 greedy tokens, FP32 KV cache):

| Model and build | Flags | Tokens/s | KL divergence from FP32 |
| --- | --- | ---: | --- |
| [kanana-2-3b-instruct](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-DEEPX), W8 | `--fast --spin-us 2000`, median of 3 | 11.23 | 0.00139 on 8 chat prompts |
| Qwen3-VL-4B-Instruct text decoder, W6, sharded over 3 cores | `--fast --spin-us 2000 --fast-math --threads 4 --async-reap`, median of 5 | 11.37 | - |

The [published Qwen3-VL-4B pack](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX) is the unsharded build.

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

Detector accuracy (our DX-COM 2.5.1 builds on the open runtime against Q-Lite files on DX-RT 3.5.1, three cores, median of two rounds, mAP on 500 COCO val2017 images; "split class head" cuts the 80 classes into 64 and 16, which reads back less padding):

| Detector | DEEPX (FPS) | Ours (FPS) | DEEPX mAP | Ours mAP |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n, split class head | 458.14 | 506.02 | 40.01 | 39.92 |
| YOLOv8s, Q-Lite settings | 364.15 | 365.06 | 47.99 | 48.33 |
| YOLO11n, split class head | 420.90 | 432.86 | 41.97 | 41.90 |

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

| Measure | What it covers |
| --- | --- |
| Vision throughput (FPS) | Completed frames per second of a saturated run, with input transfer and output readback, without preprocessing and detection postprocessing |
| TTFT | Wall time to the first generated token, without loading the model |
| TPOT | Wall time per generated token after the first |
| Accuracy | Top-1 or mAP with the same pre- and postprocessing on both sides. For LLMs, KL and top-1 agreement with the float model on the same tokens, and greedy answers |

### Vision against DX-RT

1. Same host, card, firmware, driver, core count and sample IDs on both sides. Calibration images are not evaluation images.
2. DEEPX side: public Q-Lite DXNN on DX-RT 3.5.1 with `dxrun -m reference.dxnn -t 5 -b` ([DX-RT CLI](https://github.com/DEEPX-AI/dx_rt#command-line-tools)).
3. Our side: asynchronous submission on three cores, 5-second window, full output readback compared with a synchronous run. Queue depth 6 for detectors and the W6 GPTQ repack classifiers; queue depth is not recorded for the `dxcc cnn` classifier rows.
4. The sides alternate. Each run starts at or below 70 °C and must end below 85 °C at 1,000 MHz.
5. Accuracy on 5,000 ImageNet validation images (5 per class) or the first 500 COCO val2017 IDs.

`dx_open_rt --bench` is a synchronous single-stream loop on frame 0 with 10 warmup runs. Don't compare it with three-core throughput.

### LLMs

Keep tokenizer, graphs, prompt IDs, context length, pack, sampling and decode length the same on both sides, warm up both sides the same way and alternate their order for five rounds of 128 tokens. Record the hashes of the DXNN files and the versions of compiler, runtime, driver, firmware, CPU, compile target, `--threads`, `--spin-us`, prompt graph size and the card's temperature at start and end. Leave `--trace` and `DX_CHECK_OUTPUTS` off.

| CSV column | Time |
| --- | --- |
| `npu_ms` | sum of the graphs' run times on the card |
| `head_ms` | elapsed time of the LM head |
| `head_npu_sum_ms` | sum over the head shards on the card |
| `host_cpu_ms` | CPU time of all threads, including spinning |

## openpilot on DEEPX DX-M1

These FPS figures are the model graph alone, which runs on the NPU; camera warp, input preparation and output decoding run on the host CPU and are not included.

Measured on 2026-12-13 on DEEPX DX-M1 (PCIe Gen3 x4) with DX-RT 3.5.0, driver 2.7.0, and firmware 2.7.6, on an AMD Ryzen 5 9600X host. DX-COM 2.5.1 compiled each INT8 graph at `opt_level=1` into one NPU group with zero CPU fallback.

> **Known issue (2026-12-24): do not rely on the speed output of the driving builds.** In our card simulation v0.11.2 is off by up to 8.4 m/s (0.4 to 2.6 m/s RMS per drive, 17 drives), Springbock and Smoked Cheddar by up to 7.2 m/s (0.5 to 1.4 m/s RMS, 19 drives), Cheddar by up to 4.6 m/s (0.3 to 1.1, same drives), and the MinMax-300 files by up to 15 m/s (2 routes). Their EV6 cosine of 0.997 to 0.999 hides this.

Rows are named by the ONNX graph they compile; the codename in brackets is the openpilot commit the file was fetched at. The v0.11.2 build stores six tensors of the vision trunk as two INT8 values each, a coarse and a fine one, and its biases are fitted on 1,360 frames of recorded drives. On the EV6 frames it scores 0.996608 with 0.27 m longitudinal and 0.045 m lateral plan error over 0-3 s. Over 17 one-minute drives (every 4th frame, simulated card, feature history of the FP32 model) its speed output differs from the FP32 model by 0.84 m/s root mean square on average, by less than 1 m/s on 14 drives and by 2.61 m/s on the worst one. On the four of them kept back for one final test it is 0.71 m/s, with none of 1,100 frames more than 5 m/s off. On the card, all outputs for 50 test frames equal the simulation. The average behind the vision trunk (`mean`) has a step 6.7 times coarser than intended, because DX-COM ties it to the trunk's output; all figures here include this.

The Springbock build, which Crumbly Cheddar and Scarab share, stores the same six trunk tensors in two parts. Its biases are fitted on recorded drives too, in the trunk and in 67 of the 77 weighted layers behind it. On the EV6 frames it scores 0.999410 with 0.19 m longitudinal and 0.031 m lateral plan error over 0-3 s. Over 19 one-minute drives (every 4th frame, simulated card, feature history and previous action of the FP32 model) its speed output differs from the FP32 model by 0.82 m/s root mean square on average, by less than 1 m/s on 15 drives and by 1.43 m/s on the worst one; 9 of 5,225 frames are more than 5 m/s off. On the six drives kept back for one final test it is 0.92 m/s, with 3 of 1,650 frames more than 5 m/s off. On the card, all outputs for 50 test frames equal the simulation. The two-part storage adds 0.67 ms of NPU time per frame. DX-COM ties two averages (`mean`, `mean_1`) to the tensor they average, so their steps are 4.2 and 3.1 times coarser than intended; all figures here include this.

Smoked Cheddar has Springbock's vision weights, and its build is made the same way. On the EV6 frames it scores 0.999417 with 0.21 m longitudinal and 0.028 m lateral plan error over 0-3 s. The speed output comes from the images alone, so its errors on the 19 drives are Springbock's: 0.82 m/s root mean square on average, 1.43 m/s on the worst drive, 9 of 5,225 frames more than 5 m/s off. On the card, all outputs for 50 test frames equal the simulation. The two-part storage adds 0.67 ms of NPU time per frame, and `mean` and `mean_1` have the same coarser steps.

Cheddar, which Fairy Tale also ships, has its own vision weights; its build starts from the same steps as Springbock's. In addition, 15 tensors of its vision part are scaled per channel, and the two averages have steps of their own. On the EV6 frames it scores 0.999450 with 0.16 m longitudinal and 0.023 m lateral plan error over 0-3 s. On the same 19 drives its speed output differs from the FP32 model by 0.55 m/s root mean square on average, by less than 1 m/s on 17 drives and by 1.08 m/s on the worst one; the largest error in 5,225 frames is 4.6 m/s. On four more drives, kept back for one final test, it is 0.46 m/s, with none of 1,100 frames more than 5 m/s off. Compared with the build of 2026-12-24, one motorway drive has a larger error over all outputs (0.0252 against 0.0240; road edges 57 % and lane lines 23 % worse), and one of the four final drives is worse in the action (17 %) and in the probability of a car ahead (13 %). On the development drives single outputs also get worse, the plan by up to 12 % and the action by up to 7 %. On the card, all outputs for 70 test frames equal the simulation. The two-part storage and the extra steps add 0.70 ms of NPU time per frame. All two-part builds were timed on `dxm1-open` 3.2.3, firmware 2.8.1.

| Model graph (codename) | Build | NPU nodes | DRAM (MiB) | NPU (ms) | E2E (ms) | Single FPS | Async FPS | EV6 cosine | Lateral MAE (m) | Head MAE (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crumbly Cheddar (Springbock, Scarab), **speed error up to 7.2 m/s** | INT8, two-part | - | - | 7.662 | 9.475 | 105.54 | - | 0.999410 | 0.0309 | - |
| Crumbly Cheddar (Springbock), **speed output unreliable** | MinMax-300 | - | - | - | - | - | - | - | - | - |
| Smoked Cheddar, **speed error up to 7.2 m/s** | INT8, two-part | - | - | 7.665 | 9.465 | 105.66 | - | 0.999417 | 0.0276 | - |
| Cheddar (Fairy Tale), **speed error up to 4.6 m/s** | INT8, two-part | - | - | 7.693 | 9.483 | 105.46 | - | 0.999450 | 0.0232 | - |
| v0.11.2 `65a08adc` (Light-speed 2), **speed error up to 8.4 m/s** | INT8, two-part | - | - | 5.685 | 7.459 | 134.07 | 332.53 | 0.996608 | 0.0450 | - |
| Super Leicht 2 | EMA-300 | 248 | 162.14 | 1.314 | 12.983 | 76.76 | 130.20 | 0.991424 | - | 1.28 |
| Super Leicht | EMA-300 | 248 | 162.14 | 1.314 | 13.155 | 75.82 | 133.09 | 0.991083 | - | 2.33 |
| Le Mans GT3 | EMA-300 | 222 | 161.88 | 1.283 | 12.700 | 78.57 | 124.62 | 0.988466 | - | 1.30 |

Springbock and Scarab ship the Crumbly Cheddar graph, and Light-speed 2, Flip Flop, MD v3, Mountain Dew and Cinque v3 all ship v0.11.2 `65a08adc`; those codenames changed only openpilot's Big Driving model. Each graph carries one binary and one measurement set across its download paths. Dates are ONNX commit dates: Crumbly Cheddar 2026-11-25, Smoked Cheddar 2026-11-24, Cheddar 2026-11-17, v0.11.2 2026-09-14, Super Leicht 2 2026-11-15, Super Leicht 2026-09-18, Le Mans GT3 2026-02-26.

Timings run 100 sequential and 200 async requests after 10 warmups per mode: NPU and E2E latencies are sequential arithmetic means, Single FPS is 100 divided by the wall time of the 100-request loop (0.2-0.4% below 1000 / E2E), Async FPS is three-core throughput, and DRAM is DX-RT's `NPU memory usage` converted to MiB.

Accuracy compares 30 held-out Kia EV6 frames against each original FP16 graph in ONNX Runtime: flattened output cosine, Lateral MAE over the 18 trajectory samples at or before 3 s, and Head MAE over the three left-hand-drive head angles.

### Calibration and evaluation

- Calibration (300 frames interleaved across 3 vehicles):
  - Tesla Model Y (`aebd8f1d4ea16066/000002d8--5850d3ea5c/2`, 1344x760): 100 frames
  - Rivian R1 (`bc095dc92e101734/000000db--ee9fe46e57/1`, 1928x1208): 100 frames
  - RAM 1500 (`17fc16d840fe9d21/2023-04-26--13-28-44/5`, 1928x1208): 100 frames
- Held-out evaluation (unseen vehicle and route):
  - Kia EV6 (`d545129f3ca90f28/2022-11-07--20-43-08/3`, 1928x1208): 30 driving frames (150-208, stride 2), 30 cabin frames, and 200 consecutive closed-loop frames (10.0 s @ 20 Hz).

Driving builds use IQR with host image normalization, except the two-part builds of v0.11.2, Springbock, Smoked Cheddar and Cheddar (MinMax ranges, constants fitted afterwards) and a second Springbock file (MinMax); 33-step graphs share calibration inputs, while the 25-step graph runs its own FP32 rollout and omits unused `action_t`. Driver monitoring builds use EMA over shared cabin inputs.

Each distinct driving graph runs its own FP32 evaluation rollout so FP16 and DX-M1 compare on identical history inputs: the 33-step replay feeds the first two action-head outputs into the next `action_t`, while the 25-step graph implements L2 normalization via LayerNorm over `[x, -x]` scaled by `1/sqrt(512)` (keeping the first half). Across all models, minimum cosine between the FP32-promoted original graph and the prepared graph exceeded `0.9999` over the 30 frames.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.

## Packed group readback

The LFM3 decoder packs the outputs of eligible fused prompt FFN slices. The dense decoder does the same for eligible three-way FFN2 decode shards, including when the decode bank is loaded after prefill. Set `DX_PACKED_GROUPS=0` to disable this default. `--batch-packed` selects the group-capable decoder when the CLI would otherwise select its resident companion. Use `--batch-packed --plan` to inspect the standalone dense decode bank. LFM3 planning uses `--lfm3 --prefill --plan`.

The runtime validates and relocates copies of the existing DXNN command lists. A group whose lists or memory budget fail the checks uses its original layout. The runtime reads the published DXNN files as-is. The existing `DX_COMPACT_PREFILL_GROUPS` and `DX_COMPACT_DECODE_GROUPS` controls apply independently to optional compaction. Set both to `0` as well when collecting all-plain measurements.
