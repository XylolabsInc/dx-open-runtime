<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-runtime: Rust runtime for the DEEPX DX-M1 NPU</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Rust runtime for the DEEPX DX-M1. It loads DXNN v9 graphs and `.dxpack`
bundles and runs them through the
[dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) kernel driver.
It comes as command-line tools, a C library and a Python module.

| Tool | Use |
| --- | --- |
| `dx_open_rt` | Device checks (`--info`, `--caps`, `--dma-test`, `--recover`), graph inspection and single-graph inference |
| `dx_open_llm` | Text LLM decoding (Qwen, Llama, MiniCPM, LFM2.5, LFM3 packs) |
| `dx_open_vlm` | VLM and hybrid decoders (Qwen3-VL, Qwen3.5, Gemma 4, Nemotron-H) |
| `dx_open_vision` | Gemma 4 image patches to soft-token embeddings for `dx_open_vlm` |
| `dx_open_vla` | SmolVLA and Pi05 action chunks |
| `dx_open_tts` | Qwen3-TTS codec frames |
| `dx_open_ctc` | Conformer CTC speech recognition (Granite Speech) |
| `dx_open_rnnt` | Offline FastConformer RNN-T speech recognition (Nemotron 3.5 ASR) |
| `dx_open_pack` | Inspect, verify, plan and run `.dxpack` bundles |
| `dx_open_prof` | Summarize profiler traces; `demo` makes a synthetic one |

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/dx-open-runtime for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names.
4. Run the smoke test. It should end with:
   8ac2289b8d983a4753735bcb03b34b1419b5459a03d0f3a73ed1a3f62dc5b335
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Download a small LLM from the Hugging Face collection and run one prompt on my DX-M1."
- "Profile a decode run and show me the slowest graphs."

The smoke test needs no card. Running a model needs a DX-M1 with its driver, one process at a time, and the agent asks before it opens the card. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Quickstart (for agents)

Check the host first. On a ready host each command prints what its comment
says:

```sh
uname -sm                     # Linux x86_64 to run models (the build and host-only checks also work on macOS)
grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && echo avx2-fma-ok  # avx2-fma-ok (x86-64 builds target x86-64-v3)
rustc --version               # rustc 1.100.0 or newer (rust-version in runtime/Cargo.toml)
cc --version | head -1        # any C compiler; Cargo links with it
df -Pk /tmp | awk 'NR==2 {print ($4 >= 2097152) ? "disk-ok" : "need 2 GiB"}'  # disk-ok
dkms status -m dxm1-open      # needs the device: dxm1-open/3.2.2, <kernel>, x86_64: installed
```

The last line checks for [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver#quickstart-for-agents)
3.2.2. DEEPX's stock driver also works, but only through the slower legacy
submission path. `--with-python` below also needs Python 3.11+ and
`maturin` 1.9 or newer.

Clone the `v0.4.0` release and build with its committed `Cargo.lock`. Run
Cargo from the repository root so it reads `.cargo/config.toml`. On a shared
host, run `export CARGO_HOME="$(mktemp -d)"` first so parallel jobs never
unpack the same crate at once (`File exists (os error 17)`).

```sh
git clone --branch v0.4.0 --depth 1 https://github.com/XylolabsInc/dx-open-runtime.git
cd dx-open-runtime
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/dx-build}" PREFIX="${PREFIX:-$HOME/.local}"
cargo build --release --locked --manifest-path runtime/Cargo.toml
./scripts/install.sh
```

`install.sh` reuses that build, copies the nine tools to `$PREFIX/bin` and
runs `--help` on two of them. Add `--with-capi` for `libdx_open` and
`dx_open.h`, or `--with-python` for the `dx_open` wheel. On Linux x86-64
without Rust, `./scripts/install.sh --prebuilt --version v0.4.0` installs the
v0.4.0 release binaries after checking them against `SHA256SUMS.txt`.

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
in-memory fixtures, and ends with `test result: ok.`. [AGENTS.md](AGENTS.md)
lists the workspace test and lint commands.

Device checks (needs the device). Only one process can use a card at a time,
so stop if `fuser` prints a PID:

```sh
test -c /dev/dxrt0 && echo device-ok   # device-ok
sudo fuser /dev/dxrt0                  # no output
"$PREFIX/bin/dx_open_rt" --info        # one line with firmware and memory; fw=2.7.6 is the tested firmware
"$PREFIX/bin/dx_open_rt" --caps        # exec_abi=... ops=... plans=... max_mapping=...
"$PREFIX/bin/dx_open_rt" --dma-test    # 4 MiB bit-exact write_GB/s=... read_GB/s=...
```

To run a model from the Hugging Face collection, continue with
[Run an LLM on the DX-M1](#run-an-llm-on-the-dx-m1).

Common failures:

- `the dx-open-runtime tools need AVX2 and FMA` → `cargo` ran outside the repository, so it missed `.cargo/config.toml`, or a `RUSTFLAGS` variable replaced it. Run it from the repository root, or set `RUSTFLAGS="-C target-cpu=x86-64-v3"`.
- `AVX2 and FMA are not available on this PC, but the dx-open-runtime tools need them.` → use a PC that has both, or pass them through to the virtual machine. Most Intel Core processors since Haswell (2013) and all AMD Ryzen processors have them. A slower build without them is possible from source: set `RUSTFLAGS="-C target-cpu=x86-64"` and `DX_ALLOW_GENERIC_BUILD=1`.
- `Missing cargo (install Rust 1.100+ via rustup, or rerun with --prebuilt on Linux x86_64).` → install Rust 1.100 or newer, or use `--prebuilt`.
- `Prebuilt tarballs ship for Linux x86_64 only.` → drop `--prebuilt` and build from source.
- `dx_open_rt: /dev/dxrt0: No such file or directory` → install [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver#quickstart-for-agents) and check the card with its `./install.sh --status`.
- `EACCES` or `EBUSY` when opening `/dev/dxrt0` → add the [udev rule](https://github.com/XylolabsInc/dx-open-driver#device-permissions), or stop the client that `sudo fuser /dev/dxrt0` prints.
- `dx_open_llm not found. Run ./scripts/install.sh first.` → run `./scripts/install.sh` or put `$PREFIX/bin` on `PATH`.
- `EIO` on every call after a timeout → stop all clients and run `sudo "$(command -v dx_open_rt)" --recover` ([troubleshooting](docs/troubleshooting.md#recover-a-fenced-device)).

Outputs:

- Cargo writes the tools, `libdx_open.so` and `libdx_open.a` to `$CARGO_TARGET_DIR/release/` (`/tmp/dx-build/release/` with the export above). Without `--target-dir`, `DX_TARGET_DIR` or `CARGO_TARGET_DIR`, `install.sh` builds in a new `${TMPDIR:-/tmp}/dx-open-runtime-build.*` directory and deletes it when it exits.
- `install.sh` copies the tools to `$PREFIX/bin` (default `~/.local/bin`). `--with-capi` adds `$PREFIX/lib/libdx_open.so` (`.dylib` on macOS), `$PREFIX/lib/libdx_open.a` and `$PREFIX/include/dx_open.h`; `--with-python` builds the wheel in `$CARGO_TARGET_DIR/wheels/` and installs it with `pip`.
- `dx_open_prof demo --json FILE` writes the summary as JSON (`"model": "dx-m1-synthetic-decode"`), and `--out FILE` writes the Perfetto trace.
- `run-llm.sh` downloads models to `~/.cache/dx-open/` (`--cache-dir` changes it), runs in a temporary directory that it deletes on exit and prints the decoded text.

### Slow start (for humans)

dx-open-runtime is the userspace side of the DX-M1 stack. It loads compiled
graphs and bundles onto the card and runs the LLM, VLM, VLA and TTS decoders
built on them. Running anything on the card needs dx-open-driver; the profiler
and the bundle checks work without one.

1. `./scripts/install.sh --prebuilt` downloads the latest Linux x86-64 release binaries to `~/.local/bin` and checks their SHA-256 sums. It needs Bash, Git, curl, tar and `sha256sum` or `shasum`, but no Rust.
2. Or `./scripts/install.sh` builds from source with Rust 1.100 or newer in a temporary directory that it deletes afterwards. `--with-capi` adds the C library and `--with-python` the Python module; `--help` lists every option.
3. `export PATH="$HOME/.local/bin:$PATH"`, then `dx_open_prof demo` prints a profile summary of a synthetic decode trace.
4. With the card and driver in place, `dx_open_rt --info` reads the firmware version, and [Run an LLM on the DX-M1](#run-an-llm-on-the-dx-m1) runs a first model.

The [runtime README](runtime/README.md) covers the crates and every tool flag.

## Run an LLM on the DX-M1

Install [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver#quickstart-for-agents)
first, with its [udev rule](https://github.com/XylolabsInc/dx-open-driver#device-permissions)
if you run as a normal user. Then check the card, set up a Python environment
for the download and tokenizer (on Debian and Ubuntu, install `python3-venv`
first), and run a model from the
[Hugging Face collection](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5):

```sh
dx_open_rt --info
dx_open_rt --caps
python3 -m venv ~/.venvs/dx
. ~/.venvs/dx/bin/activate
pip install huggingface-hub "tokenizers<1"
./scripts/run-llm.sh --model Xylolabs/Qwen3-0.6B-DEEPX --prompt "The capital of France is" --max-new 32
```

`run-llm.sh` downloads the repository into `~/.cache/dx-open/`, tokenizes the
prompt as plain text (no chat template), runs `dx_open_llm` and prints the
decoded output. It adds `--lfm3` for LFM3 packs such as
`Xylolabs/LFM3-1.7B-DEEPX`. `--model` also takes a local directory with
`pack/` and `graphs/`, and arguments after `--` go to `dx_open_llm`.

## Run a single graph

`--inspect` reads a `.dxnn` without opening the card and lists its input and
output tensors with their byte sizes:

```sh
dx_open_rt --inspect model.dxnn
dx_open_rt --model model.dxnn --inputs inputs --outputs outputs --frames 4
```

Each input is a raw file named `<tensor>_<frame>.bin`, starting at frame 0,
and outputs are written the same way. Add `--bench 100` to time 100 runs after
10 warmups. [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler)
can generate a test model with matching input files.

If a call times out and every later call fails with `EIO`, stop all clients and
run `sudo "$(command -v dx_open_rt)" --recover`
([troubleshooting](docs/troubleshooting.md#recover-a-fenced-device)).

## LLM and VLM benchmarks

Linear layers and LM-head shards run on DX-M1; embeddings, norms, RoPE, attention, and sampling run on host CPU. `*` swaps prefill graphs out for the decode bank.

| Model | Driver / Runtime | LPDDR5 | TTFT (ms) | Decode (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) | `3.2.2` Rust | 0.97 GiB | 308.6 | 42.26 |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DEEPX) | `3.1.0` C++20 | 1.18 GiB | 518.6 | 32.79 |
| [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DEEPX) | `3.2.2` Rust | 1.46 GiB | 224.4 | 32.38 |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DEEPX) | `3.2.2` Rust | 2.06 GiB | 428.8 | 28.19 |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DEEPX) | `3.2.2` Rust | 2.06 GiB | 451.7 | 26.18 |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) | `3.2.2` Rust | 2.07 GiB | 266.3 | 24.83 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-DEEPX) | `3.2.2` Rust | 2.93 GiB | 638.1 | 18.67 |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) (INT8) | `3.0.0` C++20 | 1.62 GiB | - | 17.77 |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) (W6 packed) | `3.2.2` Rust | - | 278.4 | 24.94 (40.09 ms TPOT; [performance.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/performance.md)) |
| [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DEEPX) | `3.1.0` C++20 | 3.05 GiB | 800.7 | 16.45 |
| [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DEEPX) | `3.2.2` Rust | 2.11 GiB* | 875.9 | 14.06 |
| [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DEEPX) | `3.2.2` Rust | 2.52 GiB* | 1,005.3 | 11.52 |
| [kanana-2-3b-instruct](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-DEEPX) (W8) | `3.2.2` Rust | 2.98 GiB | 9,764 (no prefill graph) | 11.23 |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX) | `3.2.2` Rust | 3.00 GiB* | 1,080.8 | 10.05 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX) | `3.2.2` Rust | 3.76 GiB* | 1,434.4 | 7.94 |
| [Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DEEPX) | `3.0.0` C++20 | 3.42 GiB | - | 4.28 |
| [kanana-2-o-1.3b](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DEEPX) (Omni) | `2.7.0` C++20 | 2.27 GiB | 840.7 | 19.12 |
| [LFM3-VL-2B](https://huggingface.co/Xylolabs/LFM3-VL-2B-DEEPX) (VLM) | `3.1.0` Rust | 1.62 GiB | - | 17.12 |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DEEPX) (VLM) | `3.1.0` C++20 | 2.93 GiB | 882.0 | 16.49 |
| [Gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX) (VLM) | `3.1.0` C++20 | 2.68 GiB | 483.2 | 12.02 |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-DEEPX) (VLM, W6) | `3.2.2` Rust | 2.96 GiB | - | 10.84 |
| [Gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) (VLM, W6) | `3.2.2` Rust | 3.27 GiB | 11,894 (no prefill graph) | 9.42 |

[Runtime comparisons](BENCHMARKS.md) · [Measurement conditions](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/performance.md)

## Documentation

- [runtime/README.md](runtime/README.md): manual build, crates, and the flags of every tool
- [docs/README.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/README.md): device interface, DXNN format, LLM and VLM decoding, quantization, performance
- [docs/troubleshooting.md](docs/troubleshooting.md): checks and the error table
- [tools/README.md](tools/README.md): export scripts and driver probes

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
