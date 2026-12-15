<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-runtime</h1>

<p align="center">Open-source runtime for DEEPX DX-M1 over <code>/dev/dxrt0</code> with no <code>libdxrt.so</code>.</p>

Runs DXNN v9 packs from [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) or DX-COM on [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) (`dxm1-open 3.2.2`): text LLMs up to Qwen3-4B, VLMs, speech, embeddings, vision, and openpilot.

## vs Stock DX-RT

DX-M1 M.2 PCIe Gen3 x4 (3.92 GiB LPDDR5, FW 2.7.6). Same DXNN v9 graphs; `max_abs_diff = 0.000000` on LLM/vision, `0.00%` WER diff on speech (11.065 s clip vs DEEPX v0.4.3).

| Workload | Metric | Stock DX-RT | Open runtime | Speedup |
| --- | --- | ---: | ---: | ---: |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) | Decode (tokens/s) | 12.45 (80.34 ms) | 17.77 (56.28 ms) | 1.43× |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DX-M1) | Decode (tokens/s) | 23.51 | 36.36 (`3.0.0`) / 42.26 (`3.2.2`) | 1.55× |
| [SmolLM2-135M-Instruct](https://huggingface.co/Xylolabs/SmolLM2-135M-Instruct-DX-M1) | Decode (tokens/s) | 35.94 | 63.69 (15.70 ms) | 1.77× |
| Whisper (10) + SenseVoiceSmall | 11.065 s audio | 0.17 to 5.24 s | 0.164 to 4.590 s | 1.02 to 1.14× |
| ResNet-50 / MobileNetV2 / YOLO11n | FPS (1 stream) | 415.7 / 987.0 / 73.7 | 464.0 / 1,234.3 / 96.0 | 1.12 to 1.30× |
| openpilot Springbock / Super Leicht 2 | FPS (1 stream) | 79.5 / 79.6 | 95.6 / 98.5 | 1.20 to 1.24× |

## LLM and VLM Benchmarks

Linear layers and LM-head shards run on the NPU; embeddings, norms, RoPE, attention, and sampling run on the host. Models marked `*` swap prefill graphs out for the decode bank.

| Model | Driver / Runtime | LPDDR5 | TTFT (ms) | Decode (ms/tok) | Decode (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| [SmolLM2-135M-Instruct](https://huggingface.co/Xylolabs/SmolLM2-135M-Instruct-DX-M1) | `3.0.0` C++20 | 132 MiB | - | 15.70 | 63.69 |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-0.5B-Instruct-DX-M1) | `3.2.2` Rust | 0.80 GiB | 155.2 | 19.50 | 51.28 |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DX-M1) | `3.2.2` Rust | 0.97 GiB | 308.6 | 23.66 | 42.26 |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DX-M1) | `3.1.0` C++20 | 1.18 GiB | 518.6 | 30.49 | 32.79 |
| [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DX-M1) | `3.2.2` Rust | 1.46 GiB | 224.4 | 30.89 | 32.38 |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DX-M1) | `3.2.2` Rust | 2.06 GiB | 428.8 | 35.47 | 28.19 |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DX-M1) | `3.2.2` Rust | 2.06 GiB | 451.7 | 38.20 | 26.18 |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DX-M1) | `3.2.2` Rust | 2.07 GiB | 266.3 | 40.28 | 24.83 |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-1.5B-Instruct-DX-M1) | `3.2.2` Rust | 2.67 GiB | 422.6 | 52.89 | 18.91 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-DX-M1) | `3.2.2` Rust | 2.93 GiB | 638.1 | 53.56 | 18.67 |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) | `3.0.0` C++20 | 1.62 GiB | - | 56.28 | 17.77 |
| [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DX-M1) | `3.1.0` C++20 | 3.05 GiB | 800.7 | 60.79 | 16.45 |
| [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DX-M1) | `3.2.2` Rust | 2.11 GiB* | 875.9 | 71.12 | 14.06 |
| [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DX-M1) | `3.2.2` Rust | 2.52 GiB* | 1,005.3 | 86.79 | 11.52 |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DX-M1) | `3.2.2` Rust | 3.00 GiB* | 1,080.8 | 99.49 | 10.05 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DX-M1) | `3.2.2` Rust | 3.76 GiB* | 1,434.4 | 125.90 | 7.94 |
| [Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DX-M1) | `3.0.0` C++20 | 3.42 GiB | - | 233.49 | 4.28 |
| [kanana-2-o-1.3b](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DX-M1) (Omni) | `2.7.0` C++20 | 2.27 GiB | 840.7 | 52.30 | 19.12 |
| [LFM3-VL-2B](https://huggingface.co/Xylolabs/LFM3-VL-2B-DX-M1) (VLM) | `3.1.0` Rust | 1.62 GiB | - | 58.41 | 17.12 |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DX-M1) (VLM) | `3.1.0` C++20 | 2.93 GiB | 882.0 | 60.66 | 16.49 |
| [Gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DX-M1) (VLM) | `3.1.0` C++20 | 2.68 GiB | 483.2 | 83.20 | 12.02 |

Full CSVs and accuracy data: [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md) · Weights: [DEEPX NPU collection](https://huggingface.co/collections/Xylolabs/deepx-npu).

## Quickstart

```sh
# 1. Install driver (dxm1-open 3.2.2)
git clone https://github.com/XylolabsInc/dx-open-driver.git
sudo env DX_SOURCE=/path/to/dx_rt_npu_linux_driver bash dx-open-driver/driver/install.sh

# 2. Build runtime and run LFM3-1.7B
huggingface-cli download Xylolabs/LFM3-1.7B-DX-M1 --local-dir lfm3-dxm1
cmake -S runtime -B /tmp/dx-build -DCMAKE_BUILD_TYPE=Release -DDX_OPEN_NATIVE=ON
cmake --build /tmp/dx-build --parallel
/tmp/dx-build/dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --output results
```

API and `dx_open_vlm` / vision CLI usage: [runtime/README.md](runtime/README.md).

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE)

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
