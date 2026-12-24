<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 benchmarks

## vs stock DX-RT

Both runtimes ran the same DXNN v9 graphs and gave the same outputs; for speech the word error rate is the same. Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 2 TB NVMe SSD (PCIe 5.0 x4), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic), with 64 GB DDR5-5200 for vision and 32 GB for LLM and speech. Card: DEEPX DX-M1 (4 GB, PCIe 3.0 x4), firmware 2.7.6.

| Workload | Metric | Stock DX-RT | Open runtime | Speedup |
| --- | --- | ---: | ---: | ---: |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) | Decode (tokens/s) | 12.45 | 17.77 (`3.0.0`, INT8) | 1.43x |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) | Decode (tokens/s) | 23.51 | 36.36 (`3.0.0`) | 1.55x |
| Whisper (10) + SenseVoiceSmall | 11.065 s audio | 0.17 to 5.24 s | 0.164 to 4.590 s | 1.02 to 1.14x |
| ResNet-50 / MobileNetV2 | FPS (1 stream) | 415.7 / 987.0 | 464.0 / 1,234.3 | 1.12 to 1.25x |
| openpilot Springbock / Super Leicht 2 | FPS (1 stream) | 79.5 / 79.5 | 95.6 / 98.5 | 1.20 to 1.24x |

The speech row compares with DEEPX v0.4.3. The vision rows are 100 synchronous requests after 10 warmups, without file I/O and model load: DX-RT 3.5.0 (Python) on driver 2.7.0 against `dxm1-open 3.0.0` with the C++ runtime.

[LLM and VLM speed](docs/performance.md)
