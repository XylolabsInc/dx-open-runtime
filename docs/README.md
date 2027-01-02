<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime documentation

| Topic | Page |
| --- | --- |
| How each chip works (DX-M1, Tenstorrent, Qualcomm, NPU40) | [NPU architecture](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/architecture/README.md) |
| Tools, flags, build from source | [Runtime README](../runtime/README.md) |
| Checks, error table, `--recover` | [Troubleshooting](troubleshooting.md) |
| LFM3, dense, Ling-3.0 and resident decoding | [LLM decode](llm-decode.md) |
| VLMs, image and audio input, prompt graphs, accuracy | [VLM and prefill](vlm-and-prefill.md) |
| Nemotron-H packs and their FP32 check | [NEMOTRON_H.md](../runtime/NEMOTRON_H.md), [tools/nemotron_h](../tools/nemotron_h/README.md) |
| Packed weights, `quant.json` | [Quantization](quantization.md) |
| Pack layouts, vision and speech packs, environment variables, profiler, C, Python and Rust APIs, SmolVLA | [Runtime reference](runtime-reference.md) |
| Measured speed | [Performance](performance.md), [comparison with DX-RT](../BENCHMARKS.md) |
| Runs without a card, submission paths, memory | [Device interface](device-interface.md) |
| DXNN v9 files | [DXNN format](dxnn-format.md) |
| Crates | [Architecture](architecture.md) |
| Export and test tools | [tools/README.md](../tools/README.md) |
| Terms | [Glossary](glossary.md) |

Sibling repositories: [dx-open-suite](https://github.com/XylolabsInc/dx-open-suite), [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler) and [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot).
