<!-- SPDX-License-Identifier: GPL-2.0-only
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

# DX-M1 Linux driver

These patches build the `dxm1-open` (`3.0.0`) DKMS kernel modules (`dx_dma` and `dxrt_driver`), adding Thunderbolt/USB4 PCIe lifetime handling, shared DMA mappings, synchronous execution (`EXEC_SYNC`), and 3-core batched execution (`EXEC_BATCH`). They preserve compatibility with `DXRT_IOCTL_MESSAGE` for `IDENTIFY`, memory setup, and existing `libdxrt.so` clients.

Start with trusted DXNN files and an idle DX-M1 on a dedicated Linux host. The driver exposes accelerator memory, so grant access only to trusted users. The runs used PCIe Gen3 x4 M.2 cards, firmware 2.7.6, x86-64 Linux 7.0.0-48-generic, and GPL module sources from `DEEPX-AI/dx_rt_npu_linux_driver` v2.7.0. Physical enclosure hotplug testing is pending.

## DKMS installation

Install the running kernel's headers, `dkms`, Git, GNU Make, and a matching C compiler. Set `DX_SOURCE` to a clean source tree containing `modules/` and `release.ver` (defaults to `/usr/src/dxrt-driver-dkms-2.7.0-2` if present before replacement).

Close all DX-M1 clients first, then run:

```sh
sudo env DX_SOURCE=/path/to/dx_rt_npu_linux_driver bash driver/install.sh
```

`driver/install.sh` verifies `/dev/dxrt*` is idle, stages and patches `/usr/src/dxm1-open-3.0.0` with [0001-dxm1-thunderbolt-usb4-resilience.patch](patches/0001-dxm1-thunderbolt-usb4-resilience.patch) and [0002-dxm1-exec.patch](patches/0002-dxm1-exec.patch), unloads the running pair, removes older `dxrt-driver-dkms` or `dxm1-open` DKMS registrations, builds and installs `dxm1-open 3.0.0` (`AUTOINSTALL="yes"`), and loads `dxrt_driver`.

The patched nodes default to mode `0660`. Grant a trusted group access with a udev rule such as `SUBSYSTEM=="dxrt", GROUP="dxnpu", MODE="0660"` (see [the enclosure guide](../thunderbolt-linux/README.md)), then verify:

```sh
dkms status -m dxm1-open
modinfo -n dx_dma dxrt_driver
dx_open_rt --info
dx_open_rt --caps
```

To uninstall:

```sh
sudo rmmod dxrt_driver dx_dma
sudo dkms remove -m dxm1-open -v 3.0.0 --all
sudo rm -rf /usr/src/dxm1-open-3.0.0
sudo depmod -a
```

## Build without installing

To compile `dx_dma.ko` and `dxrt_driver.ko` into a temporary directory without touching DKMS:

```sh
out=$(mktemp -d /tmp/dxm1-build.XXXXXXXX)
DX_SOURCE=/path/to/dx_rt_npu_linux_driver bash driver/build.sh "$out"
modinfo "$out/dx_dma.ko" "$out/dxrt_driver.ko"
```

## Execution ABI 3

The patched `modules/include/dx_fast.h` and [C++ definitions](../runtime/dx_uapi.hpp) use fixed-width, little-endian fields. The runtime uses a 64-bit process and 4 KiB pages. `DXRT_IOCTL_MESSAGE` remains `0x40184400`.

| ioctl | Number | Argument |
| --- | --- | --- |
| FAST_CAPS | 0x80184440 | Pointer to 24 bytes for version, max operations, plan slots, mapping bytes, max spin time in µs and channels |
| FAST_PLAN | 0x43284441 | Pointer to an 808-byte plan copied once into the selected slot |
| EXEC_SYNC | 0x4442 | Integer slot for one graph |
| EXEC_BATCH | 0x4443 | Integer slot for 2 to 32 independent graphs |

1. Open the accelerator and issue `IDENTIFY`, then query `FAST_CAPS`. Upload commands and weights and establish the normal schedule before creating the mapping.
2. Map offset zero with `MAP_SHARED` and read/write protection. One session holds exclusive access until both the descriptor and its mapping close. The first page contains 40-byte responses in graph order. The kernel never reads commands or addresses from that page. The maximum mapping is 1 MiB.
3. Install a plan in slot 0 through 1023. Its first six 32-bit words are slot, count, flags, spin budget, input offset and input bytes. Two 64-bit addresses follow. Each of 32 graph records has six 32-bit words for command offset, count of 960-byte commands, weight offset, weight bytes, output bytes and output arena bytes. Device offsets are relative to the DRAM base. Include scratch space in each arena. The driver checks the extents and rejects command or weight ranges overlapping the working area.
4. With both addresses zero, input begins at mapping byte 4096. Output follows that input. For larger transfers, register both host buffers before mapping, map just the response page and supply the two addresses as registration keys. The owner, address space, direction and lengths must match. Keep the original allocations live until close.
5. Submit the slot and read results only on success. Flag bit 0 skips the upload and bit 1 skips readback. Reuse resident input only while its content and offsets remain valid. The budget applies to each wait, from 0 to 2,000 µs. Zero selects sleep. Scheduler pressure and fatal signals stop spinning. Accepted requests drain before return where the device remains responsive. After an execution error discard the session and check device health before retrying.

A batch uploads one logical input. Each graph starts at the same input address. Firmware 2.7.6 uses the request's input extent to locate the output, so each extent includes the preceding output arenas. Up to three requests are outstanding. The driver validates owner, status, channel and outstanding request ID, then stores each reply at its original index. One readback spans the intermediate arenas and the final output bytes. A response channel alone does not identify a physical core.

The host can still copy or transpose tensors during packing. The execution ioctls reuse DMA addresses without copying tensor data through a kernel staging buffer, pinning pages again or rebuilding a scatterlist. See [NOTICE](../NOTICE) for GPLv2 and the original copyright notices.
