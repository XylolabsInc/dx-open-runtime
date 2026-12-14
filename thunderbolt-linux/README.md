<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

# DX-M1 over Thunderbolt 3/4 and USB4

Setup helper for DX-M1 (`1ff4:0100`) in PCIe-tunneled Thunderbolt/USB4 M.2 enclosures. Installs [`dxm1-open 3.0.0`](../driver/README.md) (which includes [0001-dxm1-thunderbolt-usb4-resilience.patch](../driver/patches/0001-dxm1-thunderbolt-usb4-resilience.patch)), udev permissions (`dxnpu`, mode `0660`), and `boltctl` authorization.

## Install

Recommended kernel boot options (IOMMU enabled):

```text
pcie_aspm.policy=performance pcie_port_pm=off pci=realloc,hpmmiosize=64M,hpmmioprefsize=512M,hpbussize=0x20
```

Find the enclosure UUID with `boltctl list`, stop DX-M1 clients, and run:

```sh
sudo ./setup-thunderbolt-linux.sh --enroll UUID     # trust permanently
sudo ./setup-thunderbolt-linux.sh --authorize UUID  # one-time authorize
sudo ./setup-thunderbolt-linux.sh --no-bolt         # tunnel already authorized
```

Add trusted users to group `dxnpu` and re-login. Physical enclosure hotplug testing is pending.

## Verify

```sh
./verify-thunderbolt-hotplug.sh
./verify-thunderbolt-hotplug.sh --watch 90
```

Checks PCI binding, BAR0, MSI, power policy, device permissions, and (with `--watch`) device readiness across idle unplug/replug.

## License

Kernel patch: `GPL-2.0-only`. Scripts and udev rule: `Apache-2.0`. See [NOTICE](../NOTICE).
