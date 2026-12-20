<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-runtime</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Run DXNN models on DEEPX DX-M1 with this Rust runtime. [Set up the driver and runtime](#quick-start), then run an LFM3 pack with tokenized input.

```sh
/tmp/dx-build/release/dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --output results
```

Packed W6 LFM3-1.7B decoded at [40.09 ms per token](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/performance.md) on DX-M1 with driver 3.2.2, a 128-token prompt and four host threads.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5) · [Xylolabs](https://xylolabs.com)

## vs stock DX-RT

The hosts use an AMD Ryzen 5 9600X (6C/12T), AMD B850, a 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), and Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). The vision host has 64 GB DDR5-5200. The LLM and speech timing host has used 32 GB DDR5-5200 since 2026-12-15. Accelerator: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s; 3.92 GiB LPDDR5, FW 2.7.6). Identical DXNN v9 graphs; `max_abs_diff = 0.000000` on LLM/vision, `0.00%` WER diff on speech (11.065 s clip vs DEEPX v0.4.3).

| Workload | Metric | Stock DX-RT | Open runtime | Speedup |
| --- | --- | ---: | ---: | ---: |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) | Decode (tokens/s) | 12.45 | 17.77 (`3.0.0`, INT8) | 1.43x |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) | Decode (tokens/s) | 23.51 | 36.36 (`3.0.0`) / 42.26 (`3.2.2`) | 1.55x (`3.0.0`) / 1.80x (`3.2.2`) |
| [SmolLM2-135M-Instruct](https://huggingface.co/Xylolabs/SmolLM2-135M-Instruct-DEEPX) | Decode (tokens/s) | 35.94 | 63.69 (`3.0.0`) / ~85 (`3.2.2`, 11.74 ms) | 1.77x (`3.0.0`) |
| Whisper (10) + SenseVoiceSmall | 11.065 s audio | 0.17 to 5.24 s | 0.164 to 4.590 s | 1.02 to 1.14x |
| ResNet-50 / MobileNetV2 / YOLO11n | FPS (1 stream) | 415.7 / 987.0 / 73.7 | 464.0 / 1,234.3 / 96.0 | 1.12 to 1.30x |
| openpilot Springbock / Super Leicht 2 | FPS (1 stream) | 79.5 / 79.6 | 95.6 / 98.5 | 1.20 to 1.24x |

## LLM and VLM benchmarks

Linear layers and LM-head shards run on DX-M1; embeddings, norms, RoPE, attention, and sampling run on host CPU. `*` swaps prefill graphs out for the decode bank.

| Model | Driver / Runtime | LPDDR5 | TTFT (ms) | Decode (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| [SmolLM2-135M-Instruct](https://huggingface.co/Xylolabs/SmolLM2-135M-Instruct-DEEPX) | `3.0.0` C++20 / `3.2.2` Rust | 132 MiB | - | 63.69 (`3.0.0`) / ~85 (`3.2.2`, 11.74 ms) |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-0.5B-Instruct-DEEPX) | `3.2.2` Rust | 0.80 GiB | 155.2 | 51.28 |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) | `3.2.2` Rust | 0.97 GiB | 308.6 | 42.26 |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DEEPX) | `3.1.0` C++20 | 1.18 GiB | 518.6 | 32.79 |
| [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DEEPX) | `3.2.2` Rust | 1.46 GiB | 224.4 | 32.38 |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DEEPX) | `3.2.2` Rust | 2.06 GiB | 428.8 | 28.19 |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DEEPX) | `3.2.2` Rust | 2.06 GiB | 451.7 | 26.18 |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) | `3.2.2` Rust | 2.07 GiB | 266.3 | 24.83 |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-1.5B-Instruct-DEEPX) | `3.2.2` Rust | 2.67 GiB | 422.6 | 18.91 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-DEEPX) | `3.2.2` Rust | 2.93 GiB | 638.1 | 18.67 |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) (INT8) | `3.0.0` C++20 | 1.62 GiB | - | 17.77 |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) (W6 packed) | `3.2.2` Rust | - | 278.4 | 24.94 (40.09 ms TPOT; [performance.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/performance.md)) |
| [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DEEPX) | `3.1.0` C++20 | 3.05 GiB | 800.7 | 16.45 |
| [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DEEPX) | `3.2.2` Rust | 2.11 GiB* | 875.9 | 14.06 |
| [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DEEPX) | `3.2.2` Rust | 2.52 GiB* | 1,005.3 | 11.52 |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX) | `3.2.2` Rust | 3.00 GiB* | 1,080.8 | 10.05 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX) | `3.2.2` Rust | 3.76 GiB* | 1,434.4 | 7.94 |
| [Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DEEPX) | `3.0.0` C++20 | 3.42 GiB | - | 4.28 |
| [kanana-2-o-1.3b](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DEEPX) (Omni) | `2.7.0` C++20 | 2.27 GiB | 840.7 | 19.12 |
| [LFM3-VL-2B](https://huggingface.co/Xylolabs/LFM3-VL-2B-DEEPX) (VLM) | `3.1.0` Rust | 1.62 GiB | - | 17.12 |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DEEPX) (VLM) | `3.1.0` C++20 | 2.93 GiB | 882.0 | 16.49 |
| [Gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX) (VLM) | `3.1.0` C++20 | 2.68 GiB | 483.2 | 12.02 |

## Quick start

```sh
# 1. Install driver (dxm1-open 3.2.2)
git clone https://github.com/XylolabsInc/dx-open-driver.git
sudo env DX_SOURCE=/path/to/dx_rt_npu_linux_driver bash dx-open-driver/driver/install.sh

# 2. Build runtime and run LFM3-1.7B
huggingface-cli download Xylolabs/LFM3-1.7B-DEEPX --local-dir lfm3-dxm1
cargo build --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
/tmp/dx-build/release/dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --output results
```

`.dxpack` (`DXPK` v1) bundles and `.dxnn` v9 `xylo_ext` sections run via `dx-pack` and `dx_open_pack` (`inspect`, `verify`, `plan`, `dry-run`, `run`). Built-in Perfetto tracing and LPDDR5 bandwidth reporting run via `dx_open_llm --profile <trace.json> --profile-summary`, `dx_open_prof`, and `tools/dx_profile_report.py`. See [runtime/README.md](runtime/README.md) and [docs/README.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/README.md) for CLI and C/Python API details.

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
