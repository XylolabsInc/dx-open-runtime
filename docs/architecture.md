<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime architecture

The runtime needs a 64-bit little-endian host. Inspection and the host tests run without a card.

| Crate | Purpose |
| --- | --- |
| [`dx-uapi`](../runtime/crates/dx-uapi/src/lib.rs) | Driver ABI (legacy, ABI 3 and 4), ioctl and mmap calls, buffer ownership |
| [`dxnn`](../runtime/crates/dxnn/src/lib.rs) | DXNN v9 parser and tensor encodings |
| [`dx-rt`](../runtime/crates/dx-rt/src/lib.rs) | `Session` (several graphs resident on the card) and `Runtime` (one model with named buffers) |
| [`dx-math`](../runtime/crates/dx-math/src/lib.rs) | Exponential function of Whisper's attention |
| [`dx-llm`](../runtime/crates/dx-llm/src/lib.rs) | Pack loaders, decoders, encoders, host math, sampling |
| [`dx-pack`](../runtime/crates/dx-pack/src/lib.rs) | `.dxpack` bundles, `xylo_ext`, weight-sharing and chain planners, hybrid CPU/NPU executor |
| [`dx-profiler`](../runtime/crates/dx-profiler/src/lib.rs) | Perfetto and Chrome trace export, bandwidth and hotspot report |
| [`dx-cli`](../runtime/crates/dx-cli/Cargo.toml) | The [command-line tools](../README.md#tools) |
| [`dx-capi`](../runtime/crates/dx-capi/include/dx_open.h) | C library `libdx_open`; catches panics and returns status codes |
| [`dx-python`](../runtime/crates/dx-python/src/lib.rs) | Python module `dx_open`, built with maturin |

## From file to execution

1. `dxnn::parse` reads the header and returns the NPU graph's commands, weights and tensor descriptors.
2. `Session` opens and locks `/dev/dxrt0`, reserves the activation arena and uploads commands and weights once.
3. Each `run` encodes the inputs, submits the graph, checks the reply and decodes the outputs.
4. `dx-llm` repeats this for the layers of a decoder and does the host math and token selection in between.

## Bundles

A `.dxpack` file (`DXPK` version 1) holds a manifest, a table of contents and graph and host sections, mapped or compressed, with checksums. [`dx_open_pack`](../runtime/README.md#dx_open_pack) inspects, checks and runs it.
