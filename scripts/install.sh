#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Install dx-open-runtime CLI binaries (prebuilt Linux x86_64 tarball or source build) into PREFIX/bin.
set -euo pipefail

SCRIPT_SOURCE="${BASH_SOURCE[0]:-}"
if [[ -n "$SCRIPT_SOURCE" && -f "$SCRIPT_SOURCE" ]]; then
    HERE=$(cd -- "$(dirname -- "$SCRIPT_SOURCE")/.." && pwd)
else
    HERE=""
fi

REPO_SLUG="XylolabsInc/xylo-npu-runtime"
ARCHIVE="dx-open-runtime-linux-$(uname -m).tar.gz"
BINS=(dx_open_rt dx_open_llm dx_open_vlm dx_open_vision dx_open_vla dx_open_tts dx_open_ctc dx_open_rnnt dx_open_whisper dx_open_pack dx_open_prof)
PREFIX="${PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
LIB_DIR="$PREFIX/lib"
INC_DIR="$PREFIX/include"
TARGET_DIR="${DX_TARGET_DIR:-${CARGO_TARGET_DIR:-}}"
PREBUILT=0
VERSION=""
WITH_CAPI=0
WITH_PYTHON=0

usage() {
    cat <<EOF
Usage: install.sh [--prebuilt] [--version TAG] [--prefix DIR] [--target-dir DIR] [--with-capi] [--with-python]

Options:
  --prebuilt        Download prebuilt Linux x86_64 or aarch64 release tarball (no Rust toolchain needed)
  --version TAG     Release tag to download with --prebuilt (default: latest)
  --prefix DIR      Install prefix (default: \$HOME/.local)
  --target-dir DIR  Cargo target directory for source build (default: \$DX_TARGET_DIR or \$CARGO_TARGET_DIR,
                    else a new directory under \${TMPDIR:-/tmp}, removed after the install)
  --with-capi       Also install libdx_open.{so,a} and dx_open.h (source build)
  --with-python     Also build and pip-install the dx_open Python wheel (source build, requires maturin)
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prebuilt) PREBUILT=1; shift ;;
        --version) VERSION="${2:?Missing release tag}"; shift 2 ;;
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

verify_sha256() {
    local sums="$1"
    local file="$2"
    local line
    line=$(grep -E "^[0-9a-fA-F]{64}[[:space:]]+\*?${file}\$" "$sums" || true)
    [[ -n "$line" ]] || { echo "Missing checksum entry for $file in $sums" >&2; exit 1; }
    if command -v sha256sum >/dev/null 2>&1; then
        printf '%s\n' "$line" | sha256sum -c - >/dev/null
    elif command -v shasum >/dev/null 2>&1; then
        printf '%s\n' "$line" | shasum -a 256 -c - >/dev/null
    else
        echo "Missing sha256sum (or shasum) to verify release archive." >&2
        exit 1
    fi
}

if [[ $PREBUILT -eq 1 ]]; then
    if [[ $WITH_CAPI -eq 1 || $WITH_PYTHON -eq 1 ]]; then
        echo "--with-capi and --with-python require a source build from a git checkout (omit --prebuilt)." >&2
        exit 2
    fi
    if [[ "$(uname -s)" != "Linux" || ! "$(uname -m)" =~ ^(x86_64|aarch64)$ ]]; then
        echo "Prebuilt tarballs ship for Linux x86_64 and aarch64 only. Build from source on $(uname -s)-$(uname -m)." >&2
        exit 1
    fi
    for cmd in curl tar; do
        command -v "$cmd" >/dev/null 2>&1 || { echo "Missing $cmd." >&2; exit 1; }
    done
    if [[ -n "$VERSION" ]]; then
        BASE_URL="https://github.com/$REPO_SLUG/releases/download/$VERSION"
    else
        BASE_URL="https://github.com/$REPO_SLUG/releases/latest/download"
    fi
    TMP_DL=$(mktemp -d "${TMPDIR:-/tmp}/dx-rt-install.XXXXXX")
    trap 'rm -rf "$TMP_DL"' EXIT
    echo "Downloading $BASE_URL/$ARCHIVE..."
    curl -fsSL "$BASE_URL/$ARCHIVE" -o "$TMP_DL/$ARCHIVE"
    curl -fsSL "$BASE_URL/SHA256SUMS.txt" -o "$TMP_DL/SHA256SUMS.txt"
    (cd "$TMP_DL" && verify_sha256 SHA256SUMS.txt "$ARCHIVE")
    tar -xzf "$TMP_DL/$ARCHIVE" -C "$TMP_DL"
    mkdir -p "$BIN_DIR"
    installed=()
    for b in "${BINS[@]}"; do
        # Older release archives may omit the vision and speech recognition tools.
        if [[ ( $b == dx_open_vision || $b == dx_open_ctc || $b == dx_open_rnnt || $b == dx_open_whisper ) && ! -e "$TMP_DL/$b" ]]; then
            echo "This release has no $b; skipping it."
            continue
        fi
        install -m 0755 "$TMP_DL/$b" "$BIN_DIR/$b"
        if [[ $b == dx_open_whisper ]]; then
            ln -sfn dx_open_whisper "$BIN_DIR/whisper_dx"
        fi
        installed+=("$b")
    done
    echo "Installed ${#installed[@]} prebuilt binaries under $BIN_DIR: ${installed[*]}"
else
    if [[ -z "$HERE" || ! -f "$HERE/runtime/Cargo.toml" ]]; then
        echo "No local checkout detected. Pass --prebuilt for a zero-toolchain Linux install (x86_64 or aarch64), or clone https://github.com/$REPO_SLUG first." >&2
        exit 1
    fi
    command -v cargo >/dev/null 2>&1 || { echo "Missing cargo (install Rust 1.101+ via rustup, or rerun with --prebuilt on Linux x86_64 or aarch64)." >&2; exit 1; }

    # Without an explicit target directory, build in a private one so parallel runs on a
    # shared host never share (or clobber) /tmp/dx-build.
    if [[ -z "$TARGET_DIR" ]]; then
        TARGET_DIR=$(mktemp -d "${TMPDIR:-/tmp}/dx-open-runtime-build.XXXXXX")
        trap 'rm -rf "$TARGET_DIR"' EXIT
    fi

    # Cargo reads .cargo/config.toml (target-cpu=x86-64-v3) only from the working directory up,
    # so build from the repository root even when another directory (dx-open-suite) calls this.
    mkdir -p "$TARGET_DIR"
    TARGET_DIR=$(cd -- "$TARGET_DIR" && pwd)
    (cd -- "$HERE" && cargo build --release --locked --manifest-path "$HERE/runtime/Cargo.toml" --target-dir "$TARGET_DIR")

    mkdir -p "$BIN_DIR"
    for b in "${BINS[@]}"; do
        install -m 0755 "$TARGET_DIR/release/$b" "$BIN_DIR/$b"
    done
    ln -sfn dx_open_whisper "$BIN_DIR/whisper_dx"
    echo "Installed ${#BINS[@]} binaries under $BIN_DIR: ${BINS[*]}"

    if [[ $WITH_CAPI -eq 1 ]]; then
        mkdir -p "$LIB_DIR" "$INC_DIR"
        # Only the shared and static libraries: the release dir also holds .d and .rlib leftovers.
        for lib in "$TARGET_DIR/release"/libdx_open.{so,dylib,a}; do
            if [[ -e $lib ]]; then install -m 0644 "$lib" "$LIB_DIR/"; fi
        done
        install -m 0644 "$HERE/runtime/crates/dx-capi/include/dx_open.h" "$INC_DIR/dx_open.h"
        echo "Installed C ABI library and header under $LIB_DIR and $INC_DIR"
    fi

    if [[ $WITH_PYTHON -eq 1 ]]; then
        command -v maturin >/dev/null 2>&1 || { echo "Install maturin (pip install maturin) for --with-python." >&2; exit 1; }
        (cd -- "$HERE" && maturin build --locked --profile release-unwind -m "$HERE/runtime/crates/dx-python/Cargo.toml" -o "$TARGET_DIR/wheels")
        python3 -m pip install --force-reinstall "$TARGET_DIR"/wheels/dx_open-*.whl
    fi
fi

"$BIN_DIR/dx_open_rt" --help >/dev/null
"$BIN_DIR/dx_open_pack" --help >/dev/null

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Add to PATH: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
