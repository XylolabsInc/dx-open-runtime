<!-- SPDX-License-Identifier: GPL-2.0-only
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

# DX-M1 Linux driver

These patches add synchronous execution and batches of independent graphs to `dx_dma` and `dxrt_driver`. They keep the legacy message ioctl. The [runtime](../runtime/README.md) also runs with the unmodified driver.

Start with trusted DXNN files and an idle DX-M1 on a dedicated Linux host. The driver exposes accelerator memory, so grant access only to trusted users. The tests used a direct PCIe M.2 card, firmware 2.7.6, x86-64 Linux 7.0.0-48-generic and the GPL module sources from dxrt-driver-dkms 2.7.0-2. Enclosure hotplug still needs a physical test.

## Build without installing

Install the running kernel's headers, Git, GNU Make and a matching C compiler. The source directory must contain `modules/` and `release.ver`. Set `DX_SOURCE` for a different location. Check any alternative tree against [DEEPX v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0) and review the patch context before building.

```sh
export DX_SOURCE=/usr/src/dxrt-driver-dkms-2.7.0-2
out=$(mktemp -d /tmp/dxm1-build.XXXXXXXX)
bash driver/build.sh "$out"
modinfo "$out/dx_dma.ko"
modinfo "$out/dxrt_driver.ko"
```

The build copies sources into an empty directory. It applies [the PCIe lifetime and recovery patch](patches/0001-dxm1-thunderbolt-usb4-resilience.patch) and [the execution patch](patches/0002-dxm1-exec.patch) in order. Keep the repository layout intact. The first patch links to the copy under `thunderbolt-linux/`. The build checks the whitespace of the added source lines. It leaves the installed module files alone.

## Temporary switch and rollback

Use an authorized maintenance window. Close all clients and the vendor service first. Check all DX-M1 cards, since the two modules cover the whole system. Save the current module paths, copies and kernel log. Verify that the modules on disk are the ones you want to restore. Stop if any client, active job or unexpected reference remains. Follow the host's module signing policy.

```sh
modinfo -n dx_dma
modinfo -n dxrt_driver
cp "$(modinfo -n dx_dma)" "$(modinfo -n dxrt_driver)" "$out/"
sudo dmesg > "$out/before.log"
lsmod | grep -E '^dx_dma|^dxrt_driver'
sudo fuser -v /dev/dxrt* /dev/dx_dma*
```

After checking the device is idle, load both modules from the build directory. Do not force a removal.

```sh
sudo rmmod dxrt_driver dx_dma &&
sudo insmod "$out/dx_dma.ko" &&
sudo insmod "$out/dxrt_driver.ko"
sudo dmesg | tail -n 40
ls -l /dev/dxrt*
cat /sys/class/dxrt/dxrt0/recovery/link_state
```

The patched nodes default to mode 0660. An administrator can assign the device to a trusted group with `sudo chgrp dxnpu /dev/dxrt0` if that group exists. The change lasts until the node is recreated. See the [enclosure guide](../thunderbolt-linux/README.md) for its optional udev and power settings.

Check `dx_open_rt --caps` for ABI 3. Compare the same inputs and bytewise outputs with the vendor runtime before and after the change. Run the clients separately. Check the new kernel messages, recovery counters and temperatures. On failure, close clients, check the device is idle again, remove only the modules that actually loaded, and load the installed pair.

```sh
if test -d /sys/module/dxrt_driver; then sudo rmmod dxrt_driver || exit 1; fi
if test -d /sys/module/dx_dma; then sudo rmmod dx_dma || exit 1; fi
sudo modprobe dxrt_driver
sudo dmesg | tail -n 40
ls -l /dev/dxrt*
```

## Optional DKMS installation

`driver/install.sh` targets a clean kernel after temporary validation. It refuses to replace a loaded or installed pair. Supply a trusted, root-owned source tree and checkout. With the stock DKMS package installed, keep using the temporary procedure.

```sh
sudo env DX_SOURCE=/path/to/source bash driver/install.sh
sudo modprobe dxrt_driver
```

The script prepares `/usr/src/dxm1-open-3.0.0`, then adds, builds and installs that version for the running kernel only. It leaves services and boot settings alone. Confirm the module paths with `modinfo -n`. To undo this installation, close all clients, verify the device is idle, unload the pair, and run the following commands. The prepared source directory remains for inspection.

```sh
sudo dkms remove -m dxm1-open -v 3.0.0 --all
sudo depmod -a
```

Reinstall the original distribution package before using `sudo modprobe dxrt_driver` if the kernel has no stock modules. Check the device and kernel log again.

## Execution ABI 3

The patched `modules/include/dx_fast.h` and [C++ definitions](../runtime/dx_uapi.hpp) use fixed-width, little-endian fields. The runtime uses a 64-bit process and 4 KiB pages. The legacy `DXRT_IOCTL_MESSAGE` remains `0x40184400`.

| ioctl | Number | Argument |
| --- | --- | --- |
| FAST_CAPS | 0x80184440 | Pointer to 24 bytes for version, max operations, plan slots, mapping bytes, max spin time in µs and channels |
| FAST_PLAN | 0x43284441 | Pointer to an 808-byte plan copied once into the selected slot |
| EXEC_SYNC | 0x4442 | Integer slot for one graph |
| EXEC_BATCH | 0x4443 | Integer slot for 2 to 32 independent graphs |

1. Open the accelerator and issue IDENTIFY. Query FAST_CAPS. On an older driver use the legacy path. Upload commands and weights and establish the normal schedule before creating the mapping.
2. Map offset zero with `MAP_SHARED` and read/write protection. One session holds exclusive access until both the descriptor and its mapping close. The first page contains 40-byte responses in graph order. The kernel never reads commands or addresses from that page. The maximum mapping is 1 MiB.
3. Install a plan in slot 0 through 1023. Its first six 32-bit words are slot, count, flags, spin budget, input offset and input bytes. Two 64-bit addresses follow. Each of 32 graph records has six 32-bit words for command offset, count of 960-byte commands, weight offset, weight bytes, output bytes and output arena bytes. Device offsets are relative to the DRAM base. Include scratch space in each arena. The driver checks the extents and rejects command or weight ranges overlapping the working area.
4. With both addresses zero, input begins at mapping byte 4096. Output follows that input. For larger transfers, register both host buffers before mapping, map just the response page and supply the two addresses as registration keys. The owner, address space, direction and lengths must match. Keep the original allocations live until close.
5. Submit the slot and read results only on success. Flag bit 0 skips the upload and bit 1 skips readback. Reuse resident input only while its content and offsets remain valid. The budget applies to each wait, from 0 to 2,000 µs. Zero selects sleep. Scheduler pressure and fatal signals stop spinning. Accepted requests drain before return where the device remains responsive. After an execution error discard the session and check device health before retrying.

A batch uploads one logical input. Each graph starts at the same input address. Firmware 2.7.6 uses the request's input extent to locate the output, so each extent includes the preceding output arenas. Up to three requests are outstanding. The driver validates owner, status, channel and outstanding request ID, then stores each reply at its original index. One readback spans the intermediate arenas and the final output bytes. A response channel alone does not identify a physical core.

The host can still copy or transpose tensors during packing. The execution ioctls reuse DMA addresses without copying tensor data through a kernel staging buffer, pinning pages again or rebuilding a scatterlist. See [NOTICE](../NOTICE) for GPLv2 and the original copyright notices.
