<!-- SPDX-License-Identifier: Apache-2.0 -->

# Device interface

`dx-uapi` defines the wire layouts, with compile-time checks for sizes and offsets. `dx-rt` checks `IDENTIFY` for a DX-M1 and uses the returned DRAM base, memory size, and DMA channel count. Firmware and driver package versions are distinct from the execution ABI version. [ABI layouts](../runtime/crates/dx-uapi/src/abi.rs) and [device checks](../runtime/crates/dx-rt/src/device.rs)

## Submission paths

| Mode | Requests sent by the runtime |
| --- | --- |
| Legacy combined (`--v2`) | `DXRT_IOCTL_MESSAGE` with `WRITE_INPUT_DMA_CH0` copies input and submits the request. `READ_OUTPUT_DMA_CH0` waits for completion and returns the result and output. |
| Legacy split (`--split`) | Issue `WRITE_MEM` for input and `NPU_RUN_REQ` separately, then `READ_OUTPUT_DMA_CH0`. |
| `Automatic` | Try execution ABI 3. Use the legacy combined path when that ABI or usable DMA resources are absent. |
| `Fast` (`--fast`) | Require the ABI 3 fast path. Install `FAST_PLAN` entries and call `EXEC_SYNC` or `EXEC_BATCH` with an integer slot. |

The legacy ioctl is `0x40184400` and takes a 24-byte command envelope. For inference it points to a 120-byte request or a 40-byte response record. Execution ABI 3 has a separate `FAST_CAPS` query, a 1 MiB mapping cap, 1,024 plan slots and at most 32 operations per plan. Use the capability query at runtime. The Rust session requires the expected capability layout and a 4 KiB host page for fast execution. [Rust ABI and constants](../runtime/crates/dx-uapi/src/abi.rs), [legacy calls](../runtime/crates/dx-uapi/src/os.rs), and [capability contract](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#execution-abi-3)

ABI 4 on driver 3.2.2 adds `FAST_CAPS_V2`, `EXEC_SUBMIT` and `EXEC_WAIT`, and `EXEC_CHAIN`. The extension can advertise a 4 MiB window, optional polled scatter-gather and chaining. `dx_uapi::Device` exposes these calls and the `Submitted` guard borrows the device until wait. The Rust probes use that interface. Normal Rust `Session` runs remain synchronous and use the ABI 3 mapping cap. `Session::run_chain` can keep exactly matching intermediate tensors on device through `SKIP_IN` and `SKIP_OUT` plans issued as successive `EXEC_SYNC` calls. With incompatible encodings it sends the intermediate through the host. [Session code](../runtime/crates/dx-rt/src/session.rs), [low-level calls](../runtime/crates/dx-uapi/src/os.rs), and [ABI 4 contract](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#execution-abi-4-extensions)

## Memory and ownership

According to `Session::load`, device DRAM starts with a reserved page and shared activation space. The command and weight blobs are rounded to pages and allocated downward from the end. The session checks that the full activation arena fits below them. `WRITE_MEM` uploads resident blobs, while fast plan offsets refer to locations relative to the DRAM base. [Allocation and uploads](../runtime/crates/dx-rt/src/session.rs)

Host storage is a shared coherent mapping, owned registered buffers, or per-transfer legacy buffers. The first mapped page always holds results. A coherent plan's input follows it and output follows the input. Plans whose data will exceed the window can name separate registered ranges. Registration pins host pages for a direction and extent, requires enough `RLIMIT_MEMLOCK`, and takes place before mapping. When every fast plan uses registered buffers, the session only needs the results page. Registered I/O takes dmaengine by default on 3.2.2. The optional driver `fast_opt` bit 9 enables polled SG. [DMA paths](../runtime/crates/dx-rt/src/session.rs) and [driver storage rules](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#dma-storage)

In a shared-input plan the `input_offset` is fixed. The declared input extent for each graph grows by the sum of the preceding output arenas, so outputs occupy distinct device ranges even with a single H2D transfer. D2H covers the gaps between outputs. The driver returns completion records in graph order and can retire requests in an arbitrary order. The session checks request ID, owner, status and channel before consuming results. [Group construction](../runtime/crates/dx-rt/src/session.rs) and [completion checks](../runtime/crates/dx-rt/src/device.rs)

## Core scheduling and response channels

The session schedules with `NPU_ALL` (bound value zero) and removes the matching schedule on normal drop. By default the driver submits to the common pool. Batches can have three graphs in flight, with their replies collected on three channels. The channel identifies a response path, while the plan slot identifies the graph's output. The driver has optional bound scheduling through `fast_opt` bit 7 and `fast_bound`. [Session scheduling](../runtime/crates/dx-rt/src/device.rs) and [driver parameters](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#dispatch-latency)

Keep independent graphs on `NPU_ALL` unless the bound scheduler can release a reservation after process death. A killed client can bypass its destructor and miss `SCHEDULE DELETE` (`SCHEDULE_REMOVE` in Rust). In a lab run that left a bound core excluded from the common pool. Normal drop logs an error if the removal ioctl fails. After an interrupted run, confirm device health with the [known-good checks](troubleshooting.md). [Schedule cleanup code](../runtime/crates/dx-rt/src/device.rs)
