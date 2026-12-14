<!-- SPDX-License-Identifier: GPL-2.0-only
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

# DX-M1 Linux driver (`dxm1-open 3.1.0`)

DKMS patchset for `dx_dma` and `dxrt_driver` built on [DEEPX-AI/dx_rt_npu_linux_driver v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0). Adds:

- Shared DMA mappings, synchronous execution (`EXEC_SYNC`), and 3-core batched execution (`EXEC_BATCH`).
- Thunderbolt/USB4 PCIe lifetime and link-recovery handling ([0001-dxm1-thunderbolt-usb4-resilience.patch](patches/0001-dxm1-thunderbolt-usb4-resilience.patch)).
- Lower fast-path dispatch latency: polled DMA, fewer message-RAM reads, replies read from the response slot ([0003-dxm1-dispatch-latency.patch](patches/0003-dxm1-dispatch-latency.patch), see [Dispatch latency](#dispatch-latency)).
- Full compatibility with `DXRT_IOCTL_MESSAGE` (`0x40184400`) and existing `libdxrt.so` clients.

## Install (DKMS)

Requires kernel headers, `dkms`, `git`, `make`, and a clean upstream driver source tree containing `modules/` and `release.ver` (`DX_SOURCE`, defaults to `/usr/src/dxrt-driver-dkms-2.7.0-2` when upgrading). Close DX-M1 clients first:

```sh
sudo env DX_SOURCE=/path/to/dx_rt_npu_linux_driver bash driver/install.sh
```

`install.sh` stages `/usr/src/dxm1-open-3.1.0`, removes older `dxrt-driver-dkms` or `dxm1-open` DKMS entries, builds and installs `dxm1-open 3.1.0` (`AUTOINSTALL="yes"`), and loads `dxrt_driver`. Device nodes default to mode `0660`; grant access via a udev rule (e.g. `SUBSYSTEM=="dxrt", GROUP="dxnpu", MODE="0660"`).

Verify:

```sh
dkms status -m dxm1-open
dx_open_rt --info
dx_open_rt --caps
```

Uninstall:

```sh
sudo rmmod dxrt_driver dx_dma
sudo dkms remove -m dxm1-open -v 3.1.0 --all
sudo rm -rf /usr/src/dxm1-open-3.1.0 && sudo depmod -a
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
| `FAST_CAPS` | `0x80184440` | Query ABI version (`3`), max ops (`32`), plan slots (`1024`), mapping limit (`1 MiB`), max spin (`2000 µs`), and channels (`3`) |
| `FAST_PLAN` | `0x43284441` | Register a single-graph or multi-graph execution plan in slot `0..1023` |
| `EXEC_SYNC` | `0x4442` | Execute one planned graph synchronously over mapped/pinned DMA |
| `EXEC_BATCH` | `0x4443` | Dispatch `2..32` independent graphs sharing one input across up to 3 active NPU channels |

## Dispatch latency

3.1.0 keeps ABI 3 (same ioctls, structs and `FAST_CAPS` version `3`) and changes how `EXEC_SYNC` and `EXEC_BATCH` drive the device. `dxrt_driver` parameters, writable at runtime under `/sys/module/dxrt_driver/parameters/`:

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
| 2 | pdma | Coherent-window copies program eDMA channel 0 directly, without completion interrupt, and poll channel status, under the same run lock and channel ownership as dmaengine transfers; a block that does not finish is stopped (STOP doorbell, soft or engine reset) before the channel is released |
| 3 | overlap | The host-to-device copy runs during the queue-lock handshake; the request is written after the copy completes |
| 4 | rpoll | A single-graph `EXEC_SYNC` reads its reply (id, time, status, `proc_id`) from the response slot while spinning; the ISR copy is compared with it and dropped, and a mismatch turns slot reads off for the session |
| 6 | prio | Requests carry `prior = N_PRIORITY_HIGH` |
| 7 | bound | Requests carry `bound = fast_bound` (needs a matching `SCHEDULE` add); not in the default |
| 8 | noack | Do not wait for the enqueue ACK; the next lock on the queue, fast or legacy, and session close check it |

64-bit message-RAM reads are used only after a per-session check that one 64-bit read matches two 32-bit reads. Registered-buffer plans keep the dmaengine path. Each call starts by dropping any queued reply, and a reply with an unknown id is dropped rather than failing the call. Firmware 2.7.6 does not acknowledge an enqueue without the queue-lock handshake, so the lock stays.

`req_id` in result records is unique per device and keeps counting across sessions; it no longer restarts at 1 for each open file.

Measured on one DX-M1 (Ryzen 5 9600X host, PCIe Gen3 ×4, firmware 2.7.6), outputs byte-identical across settings. Per call: eight LFM3-1.7B layer graphs, 300 calls each with a 100 µs host gap, wall minus firmware time, median of three alternating rounds. Decode: 128-token prompt, 128 greedy tokens, MTP off, three alternating pairs.

| Setting | µs per call | LFM3-1.7B ms/token | Qwen3-0.6B ms/token |
| --- | ---: | ---: | ---: |
| `fast_opt=0` (3.0.0 sequence) | 116.8 | 55.72 | 29.86 |
| default `0x15f` | 71.7 | 52.16 | 25.80 |
| default + `fast_keepalive_us=10 fast_keepalive_cpu=11` | 69.4 | — | — |

About 36 µs of the remaining time per call is firmware time between the unlock doorbell and the reply that `inf_time` does not count; it does not change with graph size or host-side settings.

See [NOTICE](../NOTICE) for GPL-2.0-only terms and upstream copyright notices.
