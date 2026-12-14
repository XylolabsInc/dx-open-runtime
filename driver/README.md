<!-- SPDX-License-Identifier: GPL-2.0-only
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

# DX-M1 Linux driver (`dxm1-open 3.0.0`)

DKMS patchset for `dx_dma` and `dxrt_driver` built on [DEEPX-AI/dx_rt_npu_linux_driver v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0). Adds:

- Shared DMA mappings, synchronous execution (`EXEC_SYNC`), and 3-core batched execution (`EXEC_BATCH`).
- Thunderbolt/USB4 PCIe lifetime and link-recovery handling ([0001-dxm1-thunderbolt-usb4-resilience.patch](patches/0001-dxm1-thunderbolt-usb4-resilience.patch)).
- Full compatibility with `DXRT_IOCTL_MESSAGE` (`0x40184400`) and existing `libdxrt.so` clients.

## Install (DKMS)

Requires kernel headers, `dkms`, `git`, `make`, and a clean upstream driver source tree containing `modules/` and `release.ver` (`DX_SOURCE`, defaults to `/usr/src/dxrt-driver-dkms-2.7.0-2` when upgrading). Close DX-M1 clients first:

```sh
sudo env DX_SOURCE=/path/to/dx_rt_npu_linux_driver bash driver/install.sh
```

`install.sh` stages `/usr/src/dxm1-open-3.0.0`, removes older `dxrt-driver-dkms` or `dxm1-open` DKMS entries, builds and installs `dxm1-open 3.0.0` (`AUTOINSTALL="yes"`), and loads `dxrt_driver`. Device nodes default to mode `0660`; grant access via a udev rule (e.g. `SUBSYSTEM=="dxrt", GROUP="dxnpu", MODE="0660"`).

Verify:

```sh
dkms status -m dxm1-open
dx_open_rt --info
dx_open_rt --caps
```

Uninstall:

```sh
sudo rmmod dxrt_driver dx_dma
sudo dkms remove -m dxm1-open -v 3.0.0 --all
sudo rm -rf /usr/src/dxm1-open-3.0.0 && sudo depmod -a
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

See [NOTICE](../NOTICE) for GPL-2.0-only terms and upstream copyright notices.
