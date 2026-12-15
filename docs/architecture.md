<!-- SPDX-License-Identifier: Apache-2.0 -->

# Runtime architecture

The Rust workspace opens `/dev/dxrt0` directly and uses the Linux driver for DMA and graph execution. Its ABI definitions assume a little-endian 64-bit host. Model inspection and host-side tests run without a device. The workspace and ABI are defined in [`Cargo.toml`](../runtime/Cargo.toml) and [`dx-uapi`](../runtime/crates/dx-uapi/src/abi.rs). DEEPX documents DX-COM as the compilation step that produces `.dxnn` for DX-RT. [DEEPX SDK](https://github.com/DEEPX-AI/dx-all-suite)

| Crate | Responsibility, from the workspace sources |
| --- | --- |
| [`dx-uapi`](../runtime/crates/dx-uapi/src/lib.rs) | Wire structures, Linux ioctl and mapping calls, and ownership of host buffers and the file descriptor. |
| [`dxnn`](../runtime/crates/dxnn/src/lib.rs) | Check the container and graph metadata. Translate between logical tensors and the encoded DMA ranges. |
| [`dx-rt`](../runtime/crates/dx-rt/src/lib.rs) | `Session` places resident graphs in device DRAM and owns transfers and execution plans. `Runtime` wraps one model with named input and output buffers. |
| [`dx-llm`](../runtime/crates/dx-llm/src/lib.rs) | Read model-specific packs, run decoder math and state on the host, and call `Session` for device projections. |
| [`dx-pack`](../runtime/crates/dx-pack/src/lib.rs) | Read `.dxpack` bundles and DXNN `xylo_ext` metadata. Plan shared weights and chains, and run declarative CPU and NPU stages through a graph backend. |
| [`dx-cli`](../runtime/crates/dx-cli/Cargo.toml) | `dx_open_rt` for device and graph work, `dx_open_llm` and `dx_open_vlm` for generation, and `dx_open_pack` for bundle inspection and execution. |
| [`dx-capi`](../runtime/crates/dx-capi/include/dx_open.h) | C ABI for named-tensor runtime calls and LLM generation. The Rust wrapper turns errors into status values and catches panics at the boundary. |
| [`dx-python`](../runtime/crates/dx-python/src/lib.rs) | Python `dx_open.Runtime` and `dx_open.Llm` bindings. The Python crate is built separately with maturin. |

## From file to execution

1. `dxnn::parse` reads the header, selects the NPU graph and returns file extents for command and weight bytes plus the input and output tensor descriptors. The parser keeps command and weight bytes opaque. [Parser](../runtime/crates/dxnn/src/lib.rs)
2. `Session` opens the device, takes the runtime's advisory lock, and queries the DRAM range and execution capabilities. It reserves a low activation arena, allocates page-aligned command and weight ranges from the high end, then uploads each blob once for that session. [Session loading](../runtime/crates/dx-rt/src/session.rs) and [device setup](../runtime/crates/dx-rt/src/device.rs)
3. The session schedules the device and prepares the legacy request descriptors or installs fast plans. Each `run` packs input bytes according to the graph descriptors, executes the graph, checks the response, and unpacks the tensor outputs. The runtime also has row-oriented and direct-buffer paths for projections. [Session execution](../runtime/crates/dx-rt/src/session.rs)
4. An LLM driver feeds logits back into host token selection and carries host model state across graph requests. Each projection can reuse its resident weights and buffers across decode tokens. [Prompt and generation driver](../runtime/crates/dx-llm/src/driver.rs)

## Build and extend

The workspace manifest sets Rust 1.100 and the 2024 edition. On Linux the repository's x86-64 configuration targets `x86-64-v3`. The [build and API guide](../runtime/README.md#build) gives the AArch64 target and the C and Python build paths.

```sh
cargo build --locked --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
cargo test --locked --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
/tmp/dx-build/release/dx_open_rt --inspect model.dxnn
/tmp/dx-build/release/dx_open_rt --model model.dxnn --inputs inputs --outputs outputs
```

For a new NPU graph, inspect its declared names, types, shapes and extents and supply files named `<tensor>_<frame>.bin`. Preserve reference outputs before changing an encoder or DMA path. Add graph preparation and FP32 comparisons outside the driver. The [model tools](../tools/README.md) contain examples for exporting vision and LFM3 graphs and checking compiled results. The [synthetic](../runtime/crates/dxnn/tests/synthetic.rs) and [formatted-input](../runtime/crates/dxnn/tests/formatted.rs) tests exercise the parser without hardware.

## Bundles and hybrid graphs

The bundle loader reads `DXPK` version 1 archives, with a manifest, table of contents, and separate sections for graph payloads and host data. It can borrow uncompressed mapped sections, decode compressed ones, and check checksums and optional digests. The planner describes shared weight ranges and the scheduler describes chains and async groups. The CLI's hardware DAG path materializes standalone DXNN files and opens sessions through `DxRtBackend`. Measure that execution path independently of the shared-weight memory plan. [Archive](../runtime/crates/dx-pack/src/archive.rs), [planner](../runtime/crates/dx-pack/src/planner.rs), and [pack CLI](../runtime/crates/dx-cli/src/bin/dx_open_pack.rs)
