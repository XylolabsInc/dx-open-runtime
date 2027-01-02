<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up xylo-npu-runtime with a coding agent

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/xylo-npu-runtime by following its docs/agent-quickstart.md
```

Start it in an empty folder. For the npu40 runtime (`npu40-rt`), see [docs/npu40/install-and-build.md](npu40/install-and-build.md) and `scripts/npu40/install.sh`.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  8ac2289b8d983a4753735bcb03b34b1419b5459a03d0f3a73ed1a3f62dc5b335  -
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Download a small LLM from the Hugging Face collection and run one prompt on my DX-M1."
- "Profile a decode run and show me the slowest graphs."

The smoke test needs no card. Running a model needs a DX-M1 with its driver, one process at a time.

## Steps

Check the host first. On a ready host each command prints what its comment
says:

```sh
uname -sm                     # Linux x86_64 to run models (the build and host-only checks also work on macOS)
grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && echo avx2-fma-ok  # avx2-fma-ok, on Linux x86_64 only
rustc --version               # rustc 1.101.0 or newer (rust-version in runtime/Cargo.toml)
git --version; cc --version | head -1   # any git and C compiler
df -Pk /tmp | awk 'NR==2 {print ($4 >= 2097152) ? "disk-ok" : "need 2 GiB"}'  # disk-ok
dkms status -m dxm1-open      # needs the device: dxm1-open/3.2.3, <kernel>, x86_64: installed
```

The last line checks for [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver)
3.2.3; 3.2.2 works too. DEEPX's stock driver also works, but only through the slower legacy
submission path. `--with-python` below also needs Python 3.11+ and
`maturin` 1.9 or newer.

Clone the `v0.18.0` release and build with its committed `Cargo.lock`. Run
Cargo from the repository root so it reads `.cargo/config.toml`. On a shared
host, run `export CARGO_HOME="$(mktemp -d)"` first so parallel jobs never
unpack the same crate at once (`File exists (os error 17)`).

```sh
git clone --branch v0.18.0 --depth 1 https://github.com/XylolabsInc/xylo-npu-runtime.git
cd xylo-npu-runtime
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/dx-build}" PREFIX="${PREFIX:-$HOME/.local}"
cargo build --release --locked --manifest-path runtime/Cargo.toml
./scripts/install.sh
```

`install.sh` reuses that build, copies the eleven tools to `$PREFIX/bin` and
runs `--help` on two of them. Add `--with-capi` for `libdx_open` and
`dx_open.h`, or `--with-python` for the `dx_open` wheel. On Linux x86-64
without Rust, `./scripts/install.sh --prebuilt --version v0.18.0` installs the
v0.18.0 release binaries after checking them against `SHA256SUMS.txt`.

Every tool answers `--version` with the release and the commit it was built from.

Smoke test without a card. It profiles a synthetic eight-token decode trace
and hashes the printed summary (use `shasum -a 256` on macOS):

```sh
"$PREFIX/bin/dx_open_prof" demo | sha256sum
```

Expected output:

```text
8ac2289b8d983a4753735bcb03b34b1419b5459a03d0f3a73ed1a3f62dc5b335  -
```

The summary itself starts with `=== DX-M1 Open Profiler Summary: dx-m1-synthetic-decode ===`.

`cargo test --locked --manifest-path runtime/Cargo.toml -p dx-pack --test integration`
goes further without a card: it loads bundles and runs mock execution on
in-memory fixtures, and ends with `test result: ok.`. [AGENTS.md](../AGENTS.md)
lists the workspace test and lint commands.

Device checks (needs the device). Only one process can use a card at a time,
so stop if `fuser` prints a PID:

```sh
test -c /dev/dxrt0 && echo device-ok   # device-ok
sudo fuser /dev/dxrt0                  # no output
"$PREFIX/bin/dx_open_rt" --info        # one line with firmware and memory; 2.7.6 and 2.8.1 are tested
"$PREFIX/bin/dx_open_rt" --caps        # exec_abi=... ops=... plans=... max_mapping=...
"$PREFIX/bin/dx_open_rt" --dma-test    # 4 MiB bit-exact write_GB/s=... read_GB/s=...
```

To run a model from the Hugging Face collection, continue with
[Run an LLM on the DX-M1](../README.md#run-an-llm-on-the-dx-m1).

Common failures:

- `was built without AVX2/FMA` → `cargo` ran outside the repository, so it missed `.cargo/config.toml`, or a `RUSTFLAGS` variable replaced it. Run it from the repository root, or set `RUSTFLAGS="-C target-cpu=x86-64-v3"`.
- `AVX2 and FMA are not available on this PC, but the dx-open-runtime tools need them.` → use a PC that has both, or pass them through to the virtual machine. Most Intel Core processors since Haswell (2013) and all AMD Ryzen processors have them. A slower build without them is possible from source: set `RUSTFLAGS="-C target-cpu=x86-64"` and `DX_ALLOW_GENERIC_BUILD=1`.
- `Missing cargo (install Rust 1.101+ via rustup, or rerun with --prebuilt on Linux x86_64 or aarch64).` → install Rust 1.101 or newer, or use `--prebuilt`.
- `Prebuilt tarballs ship for Linux x86_64 and aarch64 only.` → drop `--prebuilt` and build from source.
- `dx_open_rt: /dev/dxrt0: No such file or directory` → install [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) and check the card with its `./install.sh --status`.
- `EACCES` or `EBUSY` when opening `/dev/dxrt0` → add the [udev rule](device-interface.md#device-permissions), or stop the client that `sudo fuser /dev/dxrt0` prints.
- `dx_open_llm not found. Run ./scripts/install.sh first.` → run `./scripts/install.sh` or put `$PREFIX/bin` on `PATH`.
- `EIO` on every call after a timeout → stop all clients and run `sudo "$(command -v dx_open_rt)" --recover` ([troubleshooting](troubleshooting.md#recover-a-fenced-device)).

Outputs:

- Cargo writes the tools, `libdx_open.so` and `libdx_open.a` to `$CARGO_TARGET_DIR/release/` (`/tmp/dx-build/release/` with the export above). Without `--target-dir`, `DX_TARGET_DIR` or `CARGO_TARGET_DIR`, `install.sh` builds in a new `${TMPDIR:-/tmp}/dx-open-runtime-build.*` directory and deletes it when it exits.
- `install.sh` copies the tools to `$PREFIX/bin` (default `~/.local/bin`). `--with-capi` adds `$PREFIX/lib/libdx_open.so` (`.dylib` on macOS), `$PREFIX/lib/libdx_open.a` and `$PREFIX/include/dx_open.h`; `--with-python` builds the wheel in `$CARGO_TARGET_DIR/wheels/` and installs it with `pip`.
- `dx_open_prof demo --json FILE` writes the summary as JSON (`"model": "dx-m1-synthetic-decode"`), and `--out FILE` writes the Perfetto trace.
- `run-llm.sh` downloads models to `~/.cache/dx-open/` (`--cache-dir` changes it), runs in a temporary directory that it deletes on exit and prints the decoded text.
