<!-- SPDX-License-Identifier: Apache-2.0 -->

# Runtime engineering documentation

Start with the [runtime build and API guide](../runtime/README.md) and the [driver install guide](https://github.com/XylolabsInc/dx-open-driver#install). These pages describe the Rust runtime, the interface it uses on DX-M1, and the measurements behind the current graph packs.

| Topic | Where to look |
| --- | --- |
| Crates, build targets, and the path from a compiled graph to a request | [Architecture](architecture.md) |
| DXNN container, metadata, and tensor encodings | [DXNN format](dxnn-format.md) |
| ioctl paths, DMA buffers, queues, and core selection | [Device interface](device-interface.md) |
| Dispatch and completion timing, batching, and bottlenecks | [Execution and latency](execution-and-latency.md) |
| Decoder flow, model state, and vocabulary heads | [LLM decode](llm-decode.md) |
| VLM text decoding, prompt graphs, and accuracy checks | [VLM and prefill](vlm-and-prefill.md) |
| Packed weights, activation scaling, and FFN choices | [Quantization](quantization.md) |
| TTFT, TPOT, FPS, and measurement conditions | [Performance](performance.md) |
| Known-good checks, failure signatures, and recovery | [Troubleshooting](troubleshooting.md) |
| Terms used in the code and timing reports | [Glossary](glossary.md) |
