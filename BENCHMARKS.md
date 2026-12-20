<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 benchmarks

## vs stock DX-RT

The hosts use an AMD Ryzen 5 9600X (6C/12T), AMD B850, a 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), and Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). The vision host has 64 GB DDR5-5200. The LLM and speech timing host has used 32 GB DDR5-5200 since 2026-12-15. Accelerator: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s; 3.92 GiB LPDDR5, FW 2.7.6). Identical DXNN v9 graphs; `max_abs_diff = 0.000000` on LLM/vision, `0.00%` WER diff on speech (11.065 s clip vs DEEPX v0.4.3).

| Workload | Metric | Stock DX-RT | Open runtime | Speedup |
| --- | --- | ---: | ---: | ---: |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) | Decode (tokens/s) | 12.45 | 17.77 (`3.0.0`, INT8) | 1.43x |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) | Decode (tokens/s) | 23.51 | 36.36 (`3.0.0`) / 42.26 (`3.2.2`) | 1.55x (`3.0.0`) / 1.80x (`3.2.2`) |
| Whisper (10) + SenseVoiceSmall | 11.065 s audio | 0.17 to 5.24 s | 0.164 to 4.590 s | 1.02 to 1.14x |
| ResNet-50 / MobileNetV2 / YOLO11n | FPS (1 stream) | 415.7 / 987.0 / 73.7 | 464.0 / 1,234.3 / 96.0 | 1.12 to 1.30x |
| openpilot Springbock / Super Leicht 2 | FPS (1 stream) | 79.5 / 79.6 | 95.6 / 98.5 | 1.20 to 1.24x |

See [performance measurements](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/performance.md) for the test conditions.
