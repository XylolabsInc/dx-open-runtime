#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Build and install dx-open-runtime CLI binaries (and optional C/Python bindings) into PREFIX/bin.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
PREFIX="${PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
LIB_DIR="$PREFIX/lib"
INC_DIR="$PREFIX/include"
TARGET_DIR="${DX_TARGET_DIR:-${CARGO_TARGET_DIR:-/tmp/dx-build}}"
WITH_CAPI=0
WITH_PYTHON=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [--prefix DIR] [--target-dir DIR] [--with-capi] [--with-python]

Options:
  --prefix DIR      Install prefix (default: \$HOME/.local)
  --target-dir DIR  Cargo target directory (default: /tmp/dx-build)
  --with-capi       Also install libdx_open.{so,a} and dx_open.h
  --with-python     Also build and pip-install the dx_open Python wheel (requires maturin)
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            PREFIX="${2:?Missing prefix directory}"
            BIN_DIR="$PREFIX/bin"
            LIB_DIR="$PREFIX/lib"
            INC_DIR="$PREFIX/include"
            shift 2
            ;;
        --target-dir) TARGET_DIR="${2:?Missing target dir}"; shift 2 ;;
        --with-capi) WITH_CAPI=1; shift ;;
        --with-python) WITH_PYTHON=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

command -v cargo >/dev/null 2>&1 || { echo "Missing cargo (install Rust 1.100+ via rustup)." >&2; exit 1; }

cargo build --release --manifest-path "$HERE/runtime/Cargo.toml" --target-dir "$TARGET_DIR"

BINS=(dx_open_rt dx_open_llm dx_open_vlm dx_open_vla dx_open_tts dx_open_pack dx_open_prof)
mkdir -p "$BIN_DIR"
for b in "${BINS[@]}"; do
    install -m 0755 "$TARGET_DIR/release/$b" "$BIN_DIR/$b"
done
echo "Installed ${#BINS[@]} binaries under $BIN_DIR: ${BINS[*]}"

if [[ $WITH_CAPI -eq 1 ]]; then
    mkdir -p "$LIB_DIR" "$INC_DIR"
    for lib in "$TARGET_DIR/release"/libdx_open.*; do
        [[ -e $lib ]] && install -m 0644 "$lib" "$LIB_DIR/"
    done
    install -m 0644 "$HERE/runtime/crates/dx-capi/include/dx_open.h" "$INC_DIR/dx_open.h"
    echo "Installed C ABI library and header under $LIB_DIR and $INC_DIR"
fi

if [[ $WITH_PYTHON -eq 1 ]]; then
    command -v maturin >/dev/null 2>&1 || { echo "Install maturin (pip install maturin) for --with-python." >&2; exit 1; }
    maturin build --profile release-unwind -m "$HERE/runtime/crates/dx-python/Cargo.toml" -o "$TARGET_DIR/wheels"
    python3 -m pip install --force-reinstall "$TARGET_DIR"/wheels/dx_open-*.whl
fi

"$BIN_DIR/dx_open_rt" --help >/dev/null
"$BIN_DIR/dx_open_pack" --help >/dev/null

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Add to PATH: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
