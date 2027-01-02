<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime documentation

| Topic | Page |
| --- | --- |
| How each chip works (DX-M1, Tenstorrent, Qualcomm, NPU40) | [NPU architecture](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/architecture/README.md) |
| Agent setup and smoke tests | [Agent quickstart](agent-quickstart.md) |
| Tools, flags, build from source | [Runtime README](../runtime/README.md) |
| Checks, error table, `--recover`, device fence, held memory, PCIe removal | [Troubleshooting](troubleshooting.md) |
| LFM3, dense, Ling-3.0 and resident decoding | [LLM decode](llm-decode.md) |
| VLMs, image and audio input, prompt graphs, accuracy | [VLM and prefill](vlm-and-prefill.md) |
| Nemotron-H packs and their FP32 check | [NEMOTRON_H.md](../runtime/NEMOTRON_H.md), [tools/nemotron_h](../tools/nemotron_h/README.md) |
| Crates, pack layouts, vision/speech/SmolVLA, quantization/outliers/`quant.json`, env vars, profiler, C/Python/Rust APIs | [Runtime reference](runtime-reference.md) |
| Weight quantization, calibration, weight-width study | [Quantization and calibration](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/quantization-and-calibration.md) |
| Measured speed, benchmark method, detector mAP, openpilot results | [Performance](performance.md), [comparison with DX-RT](../BENCHMARKS.md) |
| Runs without a card, submission paths, DMA, DX-M1 and npu40 driver interfaces, Secure Boot, permissions, Thunderbolt/USB4, testing | [Device interface](device-interface.md) |
| DXNN v9 format, parser limits, tensor layouts | [DXNN format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/dxnn-format.md) |
| XyloQ cross-backend smoke test | [XyloQ end-to-end](xyloq-e2e.md) |
| Export and test tools | [tools/README.md](../tools/README.md) |
| Terms | [Glossary](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/glossary.md) |

## npu40 backend (`npu40-rt`)

| Topic | Page |
| --- | --- |
| Overview and common commands | [npu40 README](npu40/README.md) |
| Installation, source builds, `run-hf.sh`, examples | [Install and build](npu40/install-and-build.md) |
| `npu40-rt` subcommands, flags, environment variables | [CLI reference](npu40/cli-reference.md) |
| C library (`libnpu40_open_rt`), `pack-linears --serve`, profiler, mesh | [API and profiling](npu40/api-and-profiling.md) |
| `.n40`, `.n40pack`, ONNX plan, manifests, tool input formats | [File formats](npu40/file-formats.md) |
| Model families and runners | [Supported models](npu40/supported-models.md) |

Sibling repositories: [xylo-npu-compiler docs](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/README.md), [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver), [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver), [dx-open-suite](https://github.com/XylolabsInc/dx-open-suite), [npu40-open-suite](https://github.com/XylolabsInc/npu40-open-suite), and [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot).
