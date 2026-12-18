<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime architecture

The workspace opens `/dev/dxrt0` directly on a 64-bit little-endian host ([`Cargo.toml`](../runtime/Cargo.toml), [`dx-uapi`](../runtime/crates/dx-uapi/src/abi.rs)). Inspection and host tests need no device. Upstream DX-COM compiles `.dxnn` for DX-RT ([DEEPX SDK](https://github.com/DEEPX-AI/dx-all-suite)).

| Crate | Responsibility |
| --- | --- |
| [`dx-uapi`](../runtime/crates/dx-uapi/src/lib.rs) | Wire layouts (legacy + ABI 3/4), Linux ioctl/mmap calls, host buffer and fd ownership |
| [`dxnn`](../runtime/crates/dxnn/src/lib.rs) | Container/header checks, logical-to-encoded DMA codecs |
| [`dx-rt`](../runtime/crates/dx-rt/src/lib.rs) | `Session` (resident DRAM arena, transfers, plans) and `Runtime` (single model, named I/O buffers) |
| [`dx-llm`](../runtime/crates/dx-llm/src/lib.rs) | Pack loaders, host decoder math and state, `Session` projection calls |
| [`dx-pack`](../runtime/crates/dx-pack/src/lib.rs) | `.dxpack` (`DXPK` v1) and `xylo_ext` reader, shared-weight/chain planners, hybrid CPU/NPU executor |
| [`dx-cli`](../runtime/crates/dx-cli/Cargo.toml) | `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_pack` |
| [`dx-capi`](../runtime/crates/dx-capi/include/dx_open.h) | C ABI (`libdx_open`); catches panics and returns status codes |
| [`dx-python`](../runtime/crates/dx-python/src/lib.rs) | Python `dx_open.Runtime` and `dx_open.Llm` bindings (built via maturin) |

## From file to execution

1. `dxnn::parse` reads the header, picks the NPU graph, and returns opaque command/weight extents plus tensor descriptors ([`dxnn`](../runtime/crates/dxnn/src/lib.rs)).
2. `Session` opens `/dev/dxrt0`, acquires the advisory lock, queries DRAM and caps, reserves a low activation arena, allocates page-aligned command/weight blobs from top of DRAM, and uploads them once ([`session.rs`](../runtime/crates/dx-rt/src/session.rs), [`device.rs`](../runtime/crates/dx-rt/src/device.rs)).
3. `Session` schedules the device and prepares legacy descriptors or installs fast plans. Each `run` packs inputs, dispatches, inspects replies, and unpacks outputs (plus row-oriented/direct-buffer paths; [`session.rs`](../runtime/crates/dx-rt/src/session.rs)).
4. `dx-llm` loops token selection and host state across resident projection graphs ([`driver.rs`](../runtime/crates/dx-llm/src/driver.rs)).

## Build and extend

Rust 1.100+, 2024 edition, default Linux x86-64 target `x86-64-v3` (AArch64/C/Python paths in [runtime/README.md](../runtime/README.md#build)):

```sh
cargo build --locked --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
cargo test --locked --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
/tmp/dx-build/release/dx_open_rt --inspect model.dxnn
/tmp/dx-build/release/dx_open_rt --model model.dxnn --inputs inputs --outputs outputs
```

Supply raw `<tensor>_<frame>.bin` inputs matching `--inspect`. Keep export/FP32 checks outside the driver ([tools/README.md](../tools/README.md)). Offline parser tests: [`synthetic.rs`](../runtime/crates/dxnn/tests/synthetic.rs), [`formatted.rs`](../runtime/crates/dxnn/tests/formatted.rs).

## Bundles and hybrid graphs

`dx-pack` reads `DXPK` v1 archives (manifest, TOC, graph/host sections; zero-copy mapped or compressed, checksums/digests), plans shared weight ranges, and describes chains/async groups. `dx_open_pack` hardware DAG runs materialize standalone `.dxnn` sessions through `DxRtBackend`; time that path separately from the shared-weight plan ([`archive.rs`](../runtime/crates/dx-pack/src/archive.rs), [`planner.rs`](../runtime/crates/dx-pack/src/planner.rs), [`dx_open_pack.rs`](../runtime/crates/dx-cli/src/bin/dx_open_pack.rs)).
