<!-- SPDX-License-Identifier: GPL-2.0-only
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

# DX-M1 Linux driver (`dxm1-open 3.2.2`)

DKMS patchset for `dx_dma` and `dxrt_driver` built on [DEEPX-AI/dx_rt_npu_linux_driver v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0). The patchset includes the following changes.

- A [4 MiB window, polled scatter-gather DMA and asynchronous execution](patches/0004-dxm1-v32-window-async-pdma.patch), with [an ABI 3 mapping cap](patches/0005-dxm1-v32-abi3-cap-sg-blocks.patch), [opt-in polled SG](patches/0006-dxm1-v32-sg-opt-in.patch), [no device fence after late or mismatched replies](patches/0007-dxm1-v32-no-lockout.patch), and [freeing of abandoned DMA memory after a channel reset](patches/0008-dxm1-v32-free-held-dma.patch) with [hardened reclaim](patches/0009-dxm1-v32-reclaim-hardening.patch).
- Shared DMA mappings, synchronous execution (`EXEC_SYNC`), and 3-core batched execution (`EXEC_BATCH`).
- Thunderbolt/USB4 PCIe lifetime and link-recovery handling ([0001-dxm1-thunderbolt-usb4-resilience.patch](patches/0001-dxm1-thunderbolt-usb4-resilience.patch)).
- Lower fast-path dispatch latency: polled DMA, fewer message-RAM reads, replies read from the response slot ([0003-dxm1-dispatch-latency.patch](patches/0003-dxm1-dispatch-latency.patch), see [Dispatch latency](#dispatch-latency)).
- Full compatibility with `DXRT_IOCTL_MESSAGE` (`0x40184400`) and existing `libdxrt.so` clients.

## Install (DKMS)

Requires kernel headers, `dkms`, `git`, `make`, and a clean upstream driver source tree containing `modules/` and `release.ver` (`DX_SOURCE`, defaults to `/usr/src/dxrt-driver-dkms-2.7.0-2` when upgrading). Close DX-M1 clients before installation.

```sh
sudo env DX_SOURCE=/path/to/dx_rt_npu_linux_driver bash driver/install.sh
```

`install.sh` stages `/usr/src/dxm1-open-3.2.2`, removes older `dxrt-driver-dkms` or `dxm1-open` DKMS entries, builds and installs `dxm1-open 3.2.2` (`AUTOINSTALL="yes"`), and loads `dxrt_driver`. Device nodes default to mode `0660`; grant access via a udev rule (e.g. `SUBSYSTEM=="dxrt", GROUP="dxnpu", MODE="0660"`).

Check the installed version and capabilities.

```sh
dkms status -m dxm1-open
dx_open_rt --info
dx_open_rt --caps
```

To uninstall the driver, close all clients and run the following commands.

```sh
sudo rmmod dxrt_driver dx_dma
sudo dkms remove -m dxm1-open -v 3.2.2 --all
sudo rm -rf /usr/src/dxm1-open-3.2.2 && sudo depmod -a
```

## Build without installing

```sh
out=$(mktemp -d /tmp/dxm1-build.XXXXXXXX)
DX_SOURCE=/path/to/dx_rt_npu_linux_driver bash driver/build.sh "$out"
```

## Execution ABI 3

Struct layouts are defined in [runtime/dx_uapi.hpp](../runtime/dx_uapi.hpp) and patched `modules/include/dx_fast.h`.

| ioctl | Number | Purpose |
| --- | --- | --- |
| `FAST_CAPS` | `0x80184440` | Query ABI version (`3`), max ops (`32`), plan slots (`1024`), mapping limit (`1 MiB`, including the results page), max spin (`2000 µs`), and channels (`3`) |
| `FAST_PLAN` | `0x43284441` | Register a single-graph or multi-graph execution plan in slot `0..1023` |
| `EXEC_SYNC` | `0x4442` | Execute one planned graph synchronously over mapped/pinned DMA |
| `EXEC_BATCH` | `0x4443` | Dispatch `2..32` independent graphs sharing one input across up to 3 active NPU channels |

## Execution ABI 4 extensions

Both existing C++ and Rust clients check for exactly `FAST_CAPS.version == 3`.
That reply keeps version 3, its 24-byte layout, and its 1 MiB `max_mapping` so
older ABI 3 callers that map `caps.max_mapping` directly do not fail on hosts
without free order-10 pages. A separate query (`FAST_CAPS_V2`) returns version 4,
feature bits, and the 4 MiB mapping limit for callers that size windows to fit
and fall back to smaller mappings on `ENOMEM`. Only `FAST_CAPS_V2` reports
4 MiB. A mapping above 1 MiB is allocated without retrying reclaim or
compaction, so it fails fast when no order-10 block is free.
On drivers returning `EINVAL`, `ENOTTY` or `EOPNOTSUPP` for the new query,
use ABI 3 alone.

| ioctl | Number | Argument and effect |
| --- | --- | --- |
| `FAST_CAPS_V2` | `0x80184444` | Pointer to six u32 values for version, features, mapping bytes, SG bytes, SG blocks (the current `fast_sg_max_blocks`, at most 1024) and chain length |
| `EXEC_SUBMIT` | `0x4445` | Integer slot. Finish H2D and post up to three requests, then return |
| `EXEC_WAIT` | `0x4446` | Same integer slot. Reap replies, refill larger batches, finish D2H and publish results in plan order |
| `EXEC_CHAIN` | `0x40244447` | Pointer to a count and eight u32 slots. Run 2 to 8 single-graph plans synchronously |

Feature bits 0, 1 and 2 advertise asynchronous execution, polled SG and
chaining respectively. Bit 1 is set only while `fast_opt` bit 9 is enabled
and `fast_sg_max_blocks` is not 0.
One file can own one outstanding plan. A second
submission, plan change, chain, synchronous run or scheduler deletion returns
`EBUSY` while a request is pending. A missing or wrong wait slot returns
`EINVAL` and leaves the actual request intact. Callers must wait successfully
before reading output or reusing the arena. Closing drains accepted requests
without starting further graphs or copying outputs. If firmware fails to
retire a request within 3 s of the previous reply, or a queue lock or enqueue
ACK times out, the device may still be using device memory: the driver fences
it and fails further calls from every client with `EIO`. Close all clients
and run `dx_open_rt --recover` (`DXRT_CMD_RECOVERY`), which resets the DMA
channels and reboots the firmware before admitting new work. Do not reload
`dxrt_driver` to clear a fence: that skips both steps, and abandoned DMA
memory held by `dx_dma` stays allocated. A reply with an error status or on
an unexpected channel retires its request without fencing the device but
ends the session: later calls on that file return `EIO`, so reopen the
device. A late interrupt copy of a reply already read from the response slot
is dropped.

For a chain, set `SKIP_OUT` on every producer, `SKIP_IN` on every consumer
and both on interior plans. Each consumer input must start at the preceding
output offset and match its byte count. The caller must also match the tensor
layouts. The driver checks the whole chain before copying input, waits for each
producer and writes one result per plan.

### DMA storage

Map a shared read/write window at offset zero. Only the requested page-rounded
size is allocated. The first page holds results. Each coherent plan needs
space for the input and the output span, including gaps between batch outputs.
The C++ runtime sizes the window for compatible plans and retries smaller
mappings on allocation failure. Larger graphs can use two exact-length buffers
registered before `mmap`, with a results-only mapping if all graphs are pinned.
Only pinned buffers count against the registration limits, including the
process's `RLIMIT_MEMLOCK`. Check `ulimit -l` for large graphs.

Polled SG for registered buffers is off by default (`fast_opt` bit 9). With
the bit clear, registered buffers use dmaengine as in 3.1.0. With it set, a
registered buffer whose polled block cannot be stopped stays pinned, and
counts against `dx_reg_max_pinned_mb` and its owner's `RLIMIT_MEMLOCK`, until
the next channel reset; repeated failures can fill the registry for every
client until `dx_open_rt --recover`. The SG path
handles up to 32 MiB per direction and up to `fast_sg_max_blocks` DMA blocks
of at most 1 MiB each (default 32, tunable up to 1024 via
`/sys/module/dx_dma/parameters/fast_sg_max_blocks`). It uses channel 0 under
the dmaengine run and ownership locks. Contiguous addresses are joined and
long entries split at 1 MiB within segment limits. Busy channels and
fragmented lists exceeding `fast_sg_max_blocks` fall back to dmaengine before
the first doorbell. A partial
transfer fails without replay. Trace words 37 and 38 give the H2D and D2H
polled block counts. Zero means the direction was skipped or used dmaengine.

A polled block that cannot be stopped leaves its window or registered buffer
allocated. The driver frees it after a DMA channel reset that starts after the
failure and reads every channel as idle or resets the endpoint
(`dx_open_rt --recover` runs one), or when the device is removed. A channel
status that cannot be read (all ones) never counts as idle. A transfer
cut short by a reset is freed by the following reset.

## Dispatch latency

The following `dxrt_driver` parameters are writable under
`/sys/module/dxrt_driver/parameters/`.

| Parameter | Default | Effect |
| --- | --- | --- |
| `fast_opt` | `0x15f` | Bit mask below; `0` restores the 3.0.0 sequence |
| `fast_keepalive_us`, `fast_keepalive_cpu` | `0`, `-1` | Read one message-RAM word every N µs on that CPU for 20 ms after each call |
| `fast_qos_us` | `-1` | CPU wakeup-latency limit held while a fast window is mapped |
| `fast_trace` | `0` | Copy per-call phase stamps to byte 2048 of the results page (`runtime/dx_uapi.hpp`, `fast_trace_*`) |
| `fast_bound` | `1` | `npu_bound_op` for bit 7 |
| `fast_fault`, `dx_dma fast_dma_fault` | `0` | Test only, one shot: fail the next reply / abandon the next polled DMA block (`1`) or device-to-host block (`2`) |

| Bit | Name | Change |
| --- | --- | --- |
| 0 | submit | Queue geometry and enable flag read once per queue until the next `SCHEDULE`; indices read under the lock with one 64-bit read; MMIO polls without `udelay(1)` |
| 1 | resp | Reply ISR reads 32 bytes with four 64-bit reads (bandwidth words are left 0) |
| 2 | pdma | Copies to and from the mapped window program eDMA channel 0 directly, without completion interrupt, and poll channel status, under the same run lock and channel ownership as dmaengine transfers; a block that does not finish is stopped (STOP doorbell, soft or engine reset) before the channel is released |
| 3 | overlap | The host-to-device copy runs during the queue-lock handshake; the request is written after the copy completes |
| 4 | rpoll | A single-graph `EXEC_SYNC` or `EXEC_WAIT` reads its reply (id, time, status, `proc_id`) from the response slot while spinning; the ISR copy is compared with it and dropped, and a mismatch turns slot reads off for the session |
| 6 | prio | Requests carry `prior = N_PRIORITY_HIGH` |
| 7 | bound | Requests carry `bound = fast_bound` (needs a matching `SCHEDULE` add); not in the default |
| 8 | noack | Do not wait for the enqueue ACK; the next lock on the queue, fast or legacy, and session close check it |
| 9 | psg | Registered-buffer copies use polled SG (as bit 2, block by block); not in the default |

64-bit message-RAM reads are used only after a per-session check that one 64-bit read matches two 32-bit reads. A new plan starts by draining stale replies. `EXEC_WAIT` preserves early replies. Unknown IDs are dropped. Firmware 2.7.6 does not acknowledge an enqueue without the queue-lock handshake, so the lock stays.

`req_id` in result records is unique per device and keeps counting across sessions; it no longer restarts at 1 for each open file.

The following measurements are from 3.1.0 on one DX-M1 (Ryzen 5 9600X host, PCIe Gen3 ×4, firmware 2.7.6), outputs byte-identical across settings. Per call: eight LFM3-1.7B layer graphs, 300 calls each with a 100 µs host gap, wall minus firmware time, median of three alternating rounds. Decode: 128-token prompt, 128 greedy tokens, MTP off, three alternating pairs.

| Setting | µs per call | LFM3-1.7B ms/token | Qwen3-0.6B ms/token |
| --- | ---: | ---: | ---: |
| `fast_opt=0` (3.0.0 sequence) | 116.8 | 55.72 | 29.86 |
| default `0x15f` | 71.7 | 52.16 | 25.80 |
| default + `fast_keepalive_us=10 fast_keepalive_cpu=11` | 69.4 | n/a | n/a |

About 36 µs of the remaining time per call is firmware time between the queue release doorbell and the reply that `inf_time` does not count; it does not change with graph size or host-side settings.

See [NOTICE](../NOTICE) for GPL-2.0-only terms and upstream copyright notices.
