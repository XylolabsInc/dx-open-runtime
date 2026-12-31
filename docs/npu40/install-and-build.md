<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Install and Build

## Prerequisites

- Prebuilt install (Linux `x86_64` only): `curl`, `tar`, and `sha256sum` (or `shasum`).
- Source build (Linux or macOS): Rust 1.89 or newer (`edition = "2024"`, workspace version `0.14.0`), `cargo`, and a C compiler for bundled dependencies (`zstd`).
- PCIe NPU card: Linux with [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver) loaded (`/dev/npu40_0` by default).
- USB NPU stick: Linux with [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver) loaded (`/dev/npu40_usb0` by default).

## Install with `scripts/npu40/install.sh`

Prebuilt binary (downloads `npu40-open-runtime-linux-x86_64.tar.gz` and verifies it against `SHA256SUMS.txt`):

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/main/scripts/npu40/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
```

Source build from a local checkout:

```sh
git clone https://github.com/XylolabsInc/xylo-npu-runtime.git
cd xylo-npu-runtime
./scripts/npu40/install.sh
```

| Flag | Effect |
| --- | --- |
| `--prebuilt` | Download the prebuilt Linux `x86_64` release tarball (no Rust toolchain needed) |
| `--version TAG` | Release tag to fetch with `--prebuilt` (default: latest release) |
| `--prefix DIR` | Install prefix (default: `$HOME/.local`; binaries go to `$PREFIX/bin`) |
| `--with-ffi` | Also build and install `libnpu40_open_rt.*` into `$PREFIX/lib` and `npu40_open_rt.h` into `$PREFIX/include` (source build only) |
| `--skip-test` | Skip the post-install `npu40-rt selftest --mock` check |
| `-h`, `--help` | Print script usage |

`install.sh` honors `PREFIX` and `CARGO_TARGET_DIR`. Source builds pass `--locked --release` to `cargo build`.

## Manual Cargo Build

Build only the CLI binary:

```sh
cargo build --locked --release --manifest-path runtime/Cargo.toml -p npu40-cli
```

Build the CLI and the C ABI library (`cdylib`, `staticlib`, and `rlib`):

```sh
cargo build --locked --release --manifest-path runtime/Cargo.toml -p npu40-cli -p npu40-ffi
```

The CLI binary is written to `runtime/target/release/npu40-rt` (or `$CARGO_TARGET_DIR/release/npu40-rt`).

## Verify the Installation

Without hardware:

```sh
npu40-rt --version
npu40-rt selftest --mock
npu40-rt info --mock --json
```

With a PCIe NPU card:

```sh
npu40-rt info
npu40-rt selftest
```

With a USB NPU stick (add `--mock` without hardware):

```sh
npu40-rt info --device /dev/npu40_usb0
npu40-rt npu40u-copy-check
```

If opening `/dev/npu40_0` fails with permission denied, grant your user access to the device node group configured by the driver.

## Download and Run a Model (`scripts/npu40/run-hf.sh`)

`scripts/npu40/run-hf.sh` downloads a `.n40pack` file from Hugging Face and executes it with `npu40-rt pack-llm`. It uses `hf`, `huggingface-cli`, or `curl`.

```sh
# Default pack: Xylolabs/Qwen3-1.7B-NPU40 (qwen3_1p7b_w8a16o16_global8.n40pack)
./scripts/npu40/run-hf.sh --prompt "Explain SIMD in two sentences." --max-tokens 64

# Choose another repository and pack file
./scripts/npu40/run-hf.sh --repo Xylolabs/gemma-4-E2B-it-NPU40 \
  --file gemma4_e2b_w8a16o16_global8.n40pack --prompt "Hello"

# Run on the host CPU simulator (no card needed)
./scripts/npu40/run-hf.sh --cpu-sim --prompt "Hello"
```

| Option | Effect |
| --- | --- |
| `--repo REPO` | Hugging Face repository ID (default: `Xylolabs/Qwen3-1.7B-NPU40`) |
| `--file PATH` | `.n40pack` filename inside the repository |
| `--s8` | Select `qwen3_1p7b_w8a16o16_s8.n40pack` instead of the default Global8 pack |
| `--prompt TEXT` | Prompt text |
| `--max-tokens N` | Maximum generated tokens (default: 64) |
| `--no-chat` | Omit `--chat` template wrapping |
| `--mock` | Forward `--mock` to `npu40-rt pack-llm` |
| `--cpu-sim` | Forward `--cpu-sim` to `npu40-rt pack-llm` |
| `--json` | Forward `--json` to `npu40-rt pack-llm` |
| `--cache-dir DIR` | Download cache directory (default: `$NPU40_CACHE_DIR` or `$HOME/.cache/npu40-open`) |

Set `NPU40_RT=/path/to/npu40-rt` to override binary lookup. Any arguments after `--` are passed straight to `npu40-rt pack-llm`.

## Examples

The `npu40-rt` crate includes two standalone example programs:

```sh
# Compare scalar and SIMD host kernels on the local CPU
cargo run --release --manifest-path runtime/Cargo.toml -p npu40-rt --example simd_bench

# Test pinned host-to-device and device-to-host DMA transfers
cargo run --release --manifest-path runtime/Cargo.toml -p npu40-rt --example dma_bw -- --mock 200
```

Replace `--mock` with `/dev/npu40_0` to run `dma_bw` against a PCIe NPU card. No NPU program is submitted.
