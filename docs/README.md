<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime engineering documentation

Start with [runtime/README.md](../runtime/README.md) and [dx-open-driver#install](https://github.com/XylolabsInc/dx-open-driver#install).

| Topic | Where to look |
| --- | --- |
| Crates, build targets, graph-to-request flow, `.dxpack` | [Architecture](architecture.md) |
| DXNN v9 container, metadata, tensor encodings | [DXNN format](dxnn-format.md) |
| ioctl paths, DMA buffers, queues, core selection | [Device interface](device-interface.md) |
| Dispatch timing, batching, hardware limits | [Execution and latency](execution-and-latency.md) |
| Dense/LFM3 decode flow, KV state, LM heads | [LLM decode](llm-decode.md) |
| Pack layouts, host math, APIs, SmolVLA, profiler spans, 3.0 parity | [Runtime reference](runtime-reference.md) |
| VLM decode, multimodal encoders, prompt graph sets, accuracy | [VLM and prefill](vlm-and-prefill.md) |
| Nemotron-H pack contract and FP32 checkpoint gate | [NEMOTRON_H.md](../runtime/NEMOTRON_H.md), [tools/nemotron_h](../tools/nemotron_h/README.md) |
| Packed weights, activation scaling, FFN choices | [Quantization](quantization.md) |
| TTFT, TPOT, FPS, measurement conditions | [Performance](performance.md) |
| Export tools, dispatch probes, parity scripts | [tools/README.md](../tools/README.md) |
| Known-good checks, error table, `--recover` | [Troubleshooting](troubleshooting.md) |
| Terms in code and timing reports | [Glossary](glossary.md) |

Sibling repos: [dx-open-suite](https://github.com/XylolabsInc/dx-open-suite), [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler), and [dx-openpilot](https://github.com/XylolabsInc/dx-openpilot).
