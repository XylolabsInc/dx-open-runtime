#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
out=${1:?Pass an empty build directory}
kernel=${2:-$(uname -r)}
bash "$here/prepare.sh" "$out"
make -C "$out/modules" -j"${JOBS:-4}" DEVICE=m1 PCIE=deepx KERNEL_DIR="/lib/modules/$kernel/build"
cp "$out/modules/pci_deepx/dx_dma.ko" "$out/modules/rt/dxrt_driver.ko" "$out/"
