<!-- SPDX-License-Identifier: MIT
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

# DX-M1 over Thunderbolt 3/4 and USB4

This patch targets DEEPX `dxrt-driver-dkms-2.7.0-2` on Linux 7.0. It requires an M.2 enclosure with PCIe tunneling and a DX-M1 endpoint (`1ff4:0100`).

## Install

Install the vendor DKMS package, matching kernel headers, build tools, `patch` and `bolt`. Keep IOMMU protection enabled. Setup checks the following host-wide boot options and leaves the bootloader unchanged.

```text
pcie_aspm.policy=performance pcie_port_pm=off pci=realloc,hpmmiosize=64M,hpmmioprefsize=512M,hpbussize=0x20
```

Stop DXRT clients. Check the enclosure identity with `boltctl list`. Run one command from this directory.

```bash
sudo ./setup-thunderbolt-linux.sh --enroll UUID     # trust on future connections
sudo ./setup-thunderbolt-linux.sh --authorize UUID  # previously enrolled
sudo ./setup-thunderbolt-linux.sh --no-bolt         # already authorized
```

Setup patches `/usr/src/dxrt-driver-dkms-2.7.0-2`, rebuilds and installs both modules for the running kernel, and installs the udev rule. Reboot with the enclosure attached. Grant only trusted users membership in `dxnpu` and sign in again. The rule sets DXRT and DMA nodes to `0660` and keeps the endpoint and upstream PCI bridges awake.

## Check an idle reconnect

```bash
./verify-thunderbolt-hotplug.sh
./verify-thunderbolt-hotplug.sh --watch 90
```

Stop all clients before disconnecting. With one DX-M1 attached, wait for the prompt, unplug it, wait for the disconnect message and reconnect. The read-only check accepts a new PCI address. It checks binding, BAR0, MSI, power settings and device permissions. Watch mode also waits for DXRT to report `ready`. It does not exercise inference, suspend or removal under load.

Reopen clients after replug. Open descriptors retain their original device identity. Removal blocks new operations and drains active calls before releasing DMA mappings. Install `dx_dma` and `dxrt_driver` together. The optional debug control device no longer exposes raw BAR mappings through `mmap`.

## Build without installing

Run from a clean copy of the vendor source containing `release.ver`. Set `pkg` to this directory's absolute path.

```bash
patch -p1 --dry-run < "$pkg/patches/0001-dxm1-thunderbolt-usb4-resilience.patch"
patch -p1 < "$pkg/patches/0001-dxm1-thunderbolt-usb4-resilience.patch"
cd modules
make DEVICE=m1 PCIE=deepx KERNEL_DIR=/lib/modules/7.0.0-48-generic/build
modinfo pci_deepx/dx_dma.ko
modinfo rt/dxrt_driver.ko
```

## License

The [driver patch](patches/0001-dxm1-thunderbolt-usb4-resilience.patch) targets GPL-2.0 driver files in [DEEPX-AI/dx_rt_npu_linux_driver v2.7.0](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0) and is licensed under GPL-2.0-only. The setup and verification scripts and the udev rule use MIT. See [NOTICE](../NOTICE) for the GPL text.
