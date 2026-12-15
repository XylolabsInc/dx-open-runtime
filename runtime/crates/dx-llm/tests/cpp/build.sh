#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Regenerate ../data/kernels.golden with the 3.0 C++ reference flags (CMake Release +
# DX_OPEN_NATIVE). Run on the reference host: GCC 15.2 on Zen 5.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
f="-O3 -DNDEBUG -std=gnu++20 -march=native -fopenmp-simd -DDX_OPEN_SIMD -I$here"
g++ $f -c "$here/dense.cpp" -o "$out/dense.o"
g++ $f -ffp-contract=off -c "$here/lfm3.cpp" -o "$out/lfm3.o"
g++ -O2 -c "$here/main.cpp" -o "$out/main.o"
g++ "$out/main.o" "$out/dense.o" "$out/lfm3.o" -o "$out/golden"
"$out/golden" > "$here/../data/kernels.golden"
rm -rf "$out"
