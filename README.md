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
| `dx_open_vla` | SmolVLA and Pi05 action chunks |
| `dx_open_tts` | Qwen3-TTS codec frames |
| `dx_open_pack` | Inspect, verify, plan and run `.dxpack` bundles |
| `dx_open_prof` | Summarize profiler traces; `demo` makes a synthetic one |

## Requirements

- To run models: Linux, a DX-M1 card, and
  [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) 3.2.2.
  DEEPX's stock driver also works, but only through the slower legacy
  submission path. We test on x86-64 with firmware 2.7.6. Only one process
  can use a card at a time.
- Release binaries: Linux x86-64 with AVX2 and FMA, plus Bash, Git, curl, tar
  and `sha256sum` or `shasum`.
- Source builds: Rust 1.100 or newer and a C toolchain for linking.
  `--with-python` also needs Python 3.11+ and `maturin`.

`dx_open_prof demo` and the `dx_open_pack` checks run without a card,
including on macOS.

## Install

Release binaries go to `~/.local/bin`:

```sh
git clone --depth 1 https://github.com/XylolabsInc/dx-open-runtime.git
cd dx-open-runtime
./scripts/install.sh --prebuilt
export PATH="$HOME/.local/bin:$PATH"
dx_open_prof demo
```

`dx_open_prof demo` prints a profile summary of a synthetic decode trace.
To build from source instead, run `./scripts/install.sh`. It builds in
`/tmp/dx-build` and installs to `~/.local/bin`; change these with
`--target-dir` and `--prefix`. Add `--with-capi` for `libdx_open` and
`dx_open.h`, or `--with-python` for the `dx_open` wheel.
`./scripts/install.sh --help` lists every option.

## Run an LLM on the DX-M1

Install [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver#install)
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
pip install huggingface-hub tokenizers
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

## Quickstart for agents

From the checkout, with Rust 1.100 or newer, build into a fresh prefix and
save the synthetic profile as JSON. No card is needed, and this also works on
macOS.

```sh
prefix=$(mktemp -d "${TMPDIR:-/tmp}/dx-open-runtime.XXXXXX")
./scripts/install.sh --prefix "$prefix" --target-dir "${CARGO_TARGET_DIR:-$prefix/target}"
"$prefix/bin/dx_open_prof" demo --json "$prefix/report.json"
cargo test --manifest-path runtime/Cargo.toml -p dx-pack --test integration
```

Each command exits 0 on success; stop at the first nonzero exit. The JSON
report has `"model": "dx-m1-synthetic-decode"`. The last command runs bundle
loading and mock execution on in-memory fixtures. `test -c /dev/dxrt0` tells
whether a card's device node exists. Before any run on the card, check that
`sudo fuser /dev/dxrt0` prints nothing. [AGENTS.md](AGENTS.md) lists the workspace
test and lint commands.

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
