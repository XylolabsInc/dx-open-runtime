<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">dx-open-runtime</h1>

<p align="center"><b>Run LLMs, VLMs, speech, and vision models on DEEPX NPUs without the vendor runtime</b></p>

<p align="center">
  <img alt="DX-M1: supported" src="https://img.shields.io/badge/DX--M1-supported-41B9B9">
  <img alt="LLMs & VLMs: supported" src="https://img.shields.io/badge/LLMs%20%26%20VLMs-supported-41B9B9">
  <img alt="libdxrt: not required" src="https://img.shields.io/badge/libdxrt-not%20required-41B9B9">
  <img alt="Rust runtime: in progress" src="https://img.shields.io/badge/Rust%20runtime-in%20progress-lightgrey">
  <br>
  <img alt="DEEPX DX-M1" src="https://img.shields.io/badge/DEEPX-DX--M1-0B4F9C">
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&amp;logoColor=white">
  <a href="https://github.com/XylolabsInc/dx-open-driver"><img alt="Linux driver dxm1-open 3.2.2" src="https://img.shields.io/badge/Linux%20driver-dxm1--open%203.2.2-FCC624?logo=linux&amp;logoColor=black"></a>
  <a href="https://github.com/XylolabsInc/dx-open-driver/tree/main/thunderbolt-linux"><img alt="Thunderbolt / USB4" src="https://img.shields.io/badge/Thunderbolt-USB4-555555"></a>
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

Open-source runtime for DEEPX DX-M1 over `/dev/dxrt0`, with no `libdxrt.so` dependency. It runs DXNN v9 packs built by [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) or stock DX-COM on Linux (`dxm1-open 3.2.2` from [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver)): text LLMs up to Qwen3-4B, VLMs, speech recognition (Whisper, SenseVoice, Qwen3-ASR), text embeddings, vision models, and openpilot.

## Open runtime vs stock vendor DX-RT

Same DXNN v9 graphs on DEEPX DX-M1 M.2 PCIe Gen3 x4 (3.92 GiB LPDDR5, firmware 2.7.6, Linux 7.0.0-48-generic). LLM and vision rows compare `dxm1-open 3.0.0` against stock vendor DX-RT (`DX-RT 3.5.1` for LFM3-1.7B, where load time drops from 2.73-3.40 s to 1.01 s) with bit-exact outputs (`max_abs_diff = 0.000000`). Speech rows compare `dxm1-open 3.1.0` against DEEPX's published v0.4.3 PC reference on an 11.065 s LibriSpeech clip (`0.00%` WER difference vs PyTorch FP32 across all 11 models).

| Workload | Metric | Stock vendor | Open runtime | Speedup | Parity |
| --- | --- | ---: | ---: | ---: | --- |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) (114 graphs) | Decode (tokens/s) | 12.45 (80.34 ms) | 17.77 (56.28 ms) | 1.43× | `max_abs_diff = 0.000000` |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DX-M1) (131 graphs) | Decode (tokens/s) | 23.51 | 36.36 (27.50 ms; 42.26 on 3.2.2*) | 1.55× | `max_abs_diff = 0.000000` |
| SmolLM2-135M-Instruct (126 graphs) | Decode (tokens/s) | 35.94 | 63.69 (15.70 ms) | 1.77× | `max_abs_diff = 0.000000` |
| Whisper (10 models) + SenseVoiceSmall | 11.065 s transcribe | 0.17 to 5.24 s (v0.4.3) | 0.164 to 4.590 s | 1.017× to 1.142× | `0.00%` WER diff vs FP32 (11/11) |
| ResNet-50 (1 stream) | Throughput (FPS) | 415.7 | 464.0 | 1.12× | `max_abs_diff = 0.000000` |
| MobileNetV2 (1 stream) | Throughput (FPS) | 987.0 | 1,234.3 | 1.25× | `max_abs_diff = 0.000000` |
| YOLO11n (1 stream) | Throughput (FPS) | 73.7 | 96.0 | 1.30× | `max_abs_diff = 0.000000` |
| openpilot Springbock (driving) | Throughput (FPS) | 79.5 | 95.6 | 1.20× | `max_abs_diff = 0.000000` |
| openpilot Super Leicht 2 (monitoring) | Throughput (FPS) | 79.6 | 98.5 | 1.24× | `max_abs_diff = 0.000000` |

\* `Qwen3-0.6B` reaches `36.36` tokens per second (`1.55×`) on `dxm1-open 3.0.0` (C++20, 131 decode graphs) and `42.26` tokens per second (`23.66 ms` per token) on `dxm1-open 3.2.2` (Rust `dx_open_llm`, 243 decode + `S=16` prefill graphs). Across the 11-model speech suite (`dxm1-open 3.1.0`), `whisper-large-v3` drops from 5.24 s to 4.59 s (`1.142×`), `whisper-small` from 1.10 s to 1.03 s (`1.072×`), and `SenseVoiceSmall` from 0.17 s to 0.164 s (`1.035×`).

## Supported LLM and VLM fleet on DX-M1

Greedy decode on DX-M1 M.2 (3.92 GiB LPDDR5, firmware 2.7.6) with `dx-open-runtime` v3 across `dxm1-open` 3.0.0 to 3.2.2 (rows marked `Rust` ran on the `rust-runtime` branch). Packs with `S=16` prefill report the median of 10 runs at 128-in / 128-out; decode-only packs report multi-prompt traces. All linear projections and LM-head shards stay on the NPU, while embeddings, norms, RoPE, attention, and sampling run on the host.

### Text LLMs

| Model | Driver / Runtime | Resident LPDDR5 | TTFT (ms) | Decode (ms/tok) | Decode (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | `3.0.0` (C++20) | 131.8 MiB | - | 15.70 | 63.69 |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-0.5B-Instruct-DX-M1) | `3.2.2` (Rust) | 0.80 GiB | 155.2 | 19.50 | 51.28 |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DX-M1) | `3.2.2` (Rust) | 0.97 GiB | 308.6 | 23.66 | 42.26 |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DX-M1) | `3.1.0` (C++20) | 1.18 GiB | 518.6 | 30.49 | 32.79 |
| [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DX-M1) | `3.2.2` (Rust) | 1.46 GiB | 224.4 | 30.89 | 32.38 |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DX-M1) | `3.2.2` (Rust) | 2.06 GiB | 428.8 | 35.47 | 28.19 |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DX-M1) | `3.2.2` (Rust) | 2.06 GiB | 451.7 | 38.20 | 26.18 |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DX-M1) | `3.2.2` (Rust) | 2.07 GiB | 266.3 | 40.28 | 24.83 |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-1.5B-Instruct-DX-M1) | `3.2.2` (Rust) | 2.67 GiB | 422.6 | 52.89 | 18.91 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-DX-M1) | `3.2.2` (Rust) | 2.93 GiB | 638.1 | 53.56 | 18.67 |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) | `3.0.0` (C++20) | 1.62 GiB | - | 56.28 | 17.77 |
| [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DX-M1) | `3.1.0` (C++20) | 3.05 GiB | 800.7 | 60.79 | 16.45 |
| [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DX-M1) | `3.2.2` (Rust) | 2.11 GiB* | 875.9 | 71.12 | 14.06 |
| [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DX-M1) | `3.2.2` (Rust) | 2.52 GiB* | 1,005.3 | 86.79 | 11.52 |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DX-M1) | `3.2.2` (Rust) | 3.00 GiB* | 1,080.8 | 99.49 | 10.05 |
| [Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DX-M1) (22Lx2 looped) | `3.0.0` (C++20) | 3.42 GiB | - | 233.49 | 4.28 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DX-M1) | `3.2.2` (Rust) | 3.76 GiB* | 1,434.4 | 125.90 | 7.94 |

### VLMs and multimodal decoders

| Model | Driver / Runtime | Resident LPDDR5 | TTFT (ms) | Decode (ms/tok) | Decode (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| [kanana-2-o-1.3b](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DX-M1) (Text + Vision + Audio) | Stock `2.7.0` (C++20) | 2.27 GiB | 840.7 | 52.30 | 19.12 |
| [LFM3-VL-2B](https://huggingface.co/Xylolabs/LFM3-VL-2B-DX-M1) ([Vision tower](https://huggingface.co/Xylolabs/LFM3-VL-2B-Vision-DX-M1)) | `3.1.0` (Rust) | 1.62 GiB | - | 58.41 | 17.12 |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DX-M1) | `3.1.0` (C++20) | 2.93 GiB | 882.0 | 60.66 | 16.49 |
| [Gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DX-M1) | `3.1.0` (C++20) | 2.68 GiB | 483.2 | 83.20 | 12.02 |

\* Prefill graphs swap out for the decode bank after prefill; listed memory is the decode bank footprint. Prefill TTFT is `483.2 ms` on `Gemma-4-E2B-it` (vs `747 ms` on DEEPX v0.4.3, `1.55×`) and `224.4 ms` on `MiniCPM5-1B` (vs `259 ms`, `1.15×`). Other supported models include [Qwen3-ASR-0.6B](https://huggingface.co/Xylolabs/Qwen3-ASR-0.6B-DX-M1) (`35.47` decode tokens per second, `0.171` real-time factor), [Qwen3-Embedding-0.6B](https://huggingface.co/Xylolabs/Qwen3-Embedding-0.6B-DX-M1) (`299.5` tokens per second on 128-token inputs), and [openpilot-DX-M1](https://huggingface.co/Xylolabs/openpilot-DX-M1). Full CSV rows, KL/accuracy numbers, and hardware details are in [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md) and the [DEEPX NPU collection](https://huggingface.co/collections/Xylolabs/deepx-npu).

## Quickstart

Install the DKMS driver (`dxm1-open 3.2.2`) from [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver):

```sh
git clone https://github.com/XylolabsInc/dx-open-driver.git
sudo env DX_SOURCE=/path/to/dx_rt_npu_linux_driver bash dx-open-driver/driver/install.sh
```

Build the runtime (`dx_open_rt`, `dx_open_llm`, `dx_open_vlm`) and run [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1):

```sh
huggingface-cli download Xylolabs/LFM3-1.7B-DX-M1 --local-dir lfm3-dxm1
cmake -S runtime -B /tmp/dx-build -DCMAKE_BUILD_TYPE=Release -DDX_OPEN_NATIVE=ON
cmake --build /tmp/dx-build --parallel
/tmp/dx-build/dx_open_rt --caps
/tmp/dx-build/dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --output results
```

See [runtime/README.md](runtime/README.md) for `dx_open_vlm` (Qwen3, Qwen3-VL, Qwen3.5, Gemma-4), vision and openpilot CLI examples, and the C++20 API.

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
