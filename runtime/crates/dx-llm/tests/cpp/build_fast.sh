#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Regenerate ../data/lfm3_fast.golden on any x86-64 host with AVX2 and FMA.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
g++ -O2 -std=gnu++20 -mavx2 -mfma -ffp-contract=off -I"$here" "$here/lfm3_fast.cpp" -o "$out/golden"
"$out/golden" > "$here/../data/lfm3_fast.golden"
rm -rf "$out"
