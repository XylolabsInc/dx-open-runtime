<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">xylo-npu-runtime: Rust runtime for NPUs</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Rust runtime for two NPU backends:

- **DEEPX DX-M1.** Loads DXNN v9 graphs and `.dxpack` bundles and runs them
  through the [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver)
  kernel driver. Command-line tools, a C library and a Python module.
- **npu40**, for a PCIe NPU card and a USB NPU stick. Runs `.n40pack` bundles
  with `npu40-rt`; see [docs/npu40/README.md](docs/npu40/README.md).

Both read [XyloQ](#xyloq) files as well as their own formats.

## Quickstart with agents

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/xylo-npu-runtime by following its docs/agent-quickstart.md
```

## Slowstart for humans

On Linux x86-64 you need curl, tar and a CPU with AVX2 and FMA; on Linux aarch64, curl and tar. This installs the tools in `~/.local/bin` and prints a profile of a made-up decode run, so it works without a card:

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
dx_open_prof demo
```

```text
=== DX-M1 Open Profiler Summary: dx-m1-synthetic-decode ===
Breakdown  : total=39.02 ms | NPU FW=10.56 ms (27.1%) | ...
```

With a DX-M1 in the machine, install [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) and check the card with `dx_open_rt --info`. Then clone this repository and [run an LLM](#run-an-llm-on-the-dx-m1). One process can use the card at a time.

To build from source, install Rust 1.101 or newer and a C compiler, clone this repository, run `./scripts/install.sh` in it and add `~/.local/bin` to `PATH` as above. Its `--help` lists the options for the C library and the Python module, and [runtime/README.md](runtime/README.md) and [docs/runtime-reference.md](docs/runtime-reference.md) cover the tools.

## Tools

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
| `dx_open_whisper` | Whisper speech recognition (large-v3-turbo and large-v3, three-core and legacy packs) |
| `dx_open_pack` | Inspect, verify, plan and run DXPack and XyloQ bundles |
| `dx_open_prof` | Summarize profiler traces; `demo` makes a synthetic one |

## npu40: PCIe NPU card and USB NPU stick

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/main/scripts/npu40/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
npu40-rt info --mock
```

The kernel drivers are [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver)
(PCIe) and [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver)
(USB). `--mock` and `--cpu-sim` run without a card. Commands, file formats and
supported models are in [docs/npu40/README.md](docs/npu40/README.md).

## XyloQ

XyloQ 1.0 is one bundle format for both backends. Set the compiler's bundle
output to `.xyloq` and use the runtime for the target you compiled for. The
runtimes detect the format from the file header. Pass the bundle to
`xyloq verify` to check its integrity before running it.

[Runtime v0.18.0](https://github.com/XylolabsInc/xylo-npu-runtime/releases/tag/v0.18.0)
provides Linux x86-64 and aarch64 archives for both backends and a separate
`xyloq` CLI archive for each architecture. See [xyloq/](xyloq/) for the spec
and CLI build instructions.

The [XyloQ smoke test](docs/xyloq-e2e.md) passed end to end in simulation on
both backends. On a small linear model, the minimum cosine similarity to
FP32 was 0.999961 on DX-M1 and 0.999134 on npu40.
One DX-M1 card ran all four frames from the compiler v0.13.0 smoke bundle.
The runtime simulator and card produced identical 4,096-byte outputs.
npu40 card execution is untested.

## DX-M1 card checks

On one DX-M1, the two Qwen3-VL 2B vision frames matched simulation byte
for byte. Vision took 1.858 s at 448×448 and 3.373 s at 640×480.
The card’s greedy text prefixes matched the FP32 vision reference on both prompts
(8 of 8 and 7 of 7 IDs). The 448×448 run
processed its prompt at 5.467 tokens/s and decoded at 5.102 tokens/s. The
640×480 run reached 5.014 and 4.714 tokens/s.

## Run an LLM on the DX-M1

Install [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver)
first, with its [udev rule](https://github.com/XylolabsInc/dx-open-driver#device-permissions)
if you run as a normal user. Then check the card, set up a Python environment
for the download and tokenizer (on Debian and Ubuntu, install `python3-venv`
first), clone this repository and run a model from the
[Hugging Face collection](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5):

```sh
dx_open_rt --info
dx_open_rt --caps
python3 -m venv ~/.venvs/dx
. ~/.venvs/dx/bin/activate
pip install huggingface-hub "tokenizers<1"
git clone --branch v0.18.0 --depth 1 https://github.com/XylolabsInc/xylo-npu-runtime.git
cd xylo-npu-runtime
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
10 warmups. [xylo-npu-compiler](https://github.com/XylolabsInc/xylo-npu-compiler)
can generate a test model with matching input files.

If a call times out and every later call fails with `EIO`, stop all clients and
run `sudo "$(command -v dx_open_rt)" --recover`
([troubleshooting](docs/troubleshooting.md#recover-a-fenced-device)).

## LLM and VLM benchmarks

Speed of the published packs at batch 1. The pack runs and DEEPX used 128 prompt tokens. Decode timing uses 128 output tokens except for the published Qwen3.5-4B pack, which used 32. The linear layers and the LM head run on the DX-M1; embeddings, norms, RoPE, attention and sampling run on the host CPU. For the VLMs this is the text decoder without a picture. `w6/` and `t6/` are smaller builds in the same repository.

| Model | Build | Decode (tokens/s) | ms per token |
| --- | --- | ---: | ---: |
| [PaddleOCR-VL-1.8](https://huggingface.co/Xylolabs/PaddleOCR-VL-1.8-DEEPX) (VLM) | published pack | 78.95 | 12.7 |
| [Qwen3.5-0.8B](https://huggingface.co/Xylolabs/Qwen3.5-0.8B-DEEPX) (VLM) | published pack | 45.5 | 22.0 |
| [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX) | published pack | 41.62 | 24.0 |
| [MiniCPM5-1B](https://huggingface.co/Xylolabs/MiniCPM5-1B-DEEPX) | published pack | 41.41 | 24.15 |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) (`w6/`) | published pack | 34.05 | 29.4 |
| [Llama-3.2-1B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) (main build) | published pack | 27.97 | 35.75 |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Instruct-DEEPX/blob/553a6be3c1be8fde6127575f02b15aa552280903/BENCHMARKS.md#L13) | published pack | 27.77 | 36.00 |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/Xylolabs/LFM2.5-1.2B-Thinking-DEEPX/blob/41d351b9a9d6d60d3d56a59b55d0567623a066ff/BENCHMARKS.md#L13) | published pack | 27.65 | 36.16 |
| [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX) | published pack | 24.92 | 40.1 |
| [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-DEEPX) (main build) | published pack | 23.77 | 42.07 |
| [LFM3-VL-2B](https://huggingface.co/Xylolabs/LFM3-VL-2B-DEEPX) (VLM) | published pack | 23.34 | 42.8 |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-2B-DEEPX) (VLM) | published pack | 22.42 | 44.6 |
| [Qwen3.5-2B](https://huggingface.co/Xylolabs/Qwen3.5-2B-DEEPX) (VLM) | published pack | 21.15 | 47.3 |
| [granite-docling-v2-2b](https://huggingface.co/Xylolabs/granite-docling-v2-2b-DEEPX) (VLM) | published pack | 20.96 | 47.7 |
| [kanana-2-o-1.3b](https://huggingface.co/Xylolabs/kanana-2-o-1.3b-DEEPX) | published pack | 19.12 | 52.3 |
| [MiniCPM5-2B](https://huggingface.co/Xylolabs/MiniCPM5-2B-DEEPX) | published pack | 17.88 | 55.94 |
| [gemma-4-E2B-it](https://huggingface.co/Xylolabs/Gemma-4-E2B-DEEPX) (VLM) | published pack | 14.40 | 69.46 |
| [LFM2.5-2.6B](https://huggingface.co/Xylolabs/LFM2.5-2.6B-DEEPX/blob/efebcba29f718e73ea51eccafbb9438bbb67e903/BENCHMARKS.md#L13) | published pack | 13.23 | 75.57 |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-3B-Instruct-DEEPX) | published pack | 11.49 | 87.0 |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-DEEPX) (VLM) | published pack | 11.45 | 87.3 |
| [Llama-3.2-3B-Instruct](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX/blob/c82723352f33d8b80e7357c99d07e77afb273bcc/BENCHMARKS.md#L13) | published pack | 11.40 | 87.74 |
| [kanana-2-3b-instruct](https://huggingface.co/Xylolabs/kanana-2-3b-instruct-DEEPX) | published pack | 11.23 | 89.1 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX) (`t6/`) | published pack | 11.12 | 89.9 |
| [Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Xylolabs/Qwen2.5-Coder-3B-Instruct-DEEPX) | published pack | 11.10 | 90.1 |
| [Qwen3.5-4B](https://huggingface.co/Xylolabs/Qwen3.5-4B-DEEPX) (VLM) | published pack | 10.85 | 92.19 |
| [Nemotron-3-Nano-4B](https://huggingface.co/Xylolabs/Nemotron-3-Nano-4B-DEEPX) (`t6/`) | published pack | 10.53 | 95.0 |
| [Phi-4-mini-instruct](https://huggingface.co/Xylolabs/Phi-4-mini-instruct-DEEPX) | published pack | 10.12 | 98.9 |
| [Qwen3-4B-Thinking-2507](https://huggingface.co/Xylolabs/Qwen3-4B-Thinking-2507-DEEPX) | published pack | 9.77 | 102.3 |
| [Phi-4-mini-reasoning](https://huggingface.co/Xylolabs/Phi-4-mini-reasoning-DEEPX) | published pack | 9.76 | 102.4 |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Xylolabs/Qwen3-4B-Instruct-2507-DEEPX) | published pack | 9.34 | 107.1 |
| [gemma-4-E4B-it](https://huggingface.co/Xylolabs/gemma-4-E4B-it-DEEPX) (VLM) | published pack | 9.67 | 103.39 |
| [Nemotron-3-Nano-4B](https://huggingface.co/Xylolabs/Nemotron-3-Nano-4B-DEEPX) (main build) | published pack | 9.16 | 109.2 |
| [Qwen3-4B](https://huggingface.co/Xylolabs/Qwen3-4B-DEEPX) (main build) | published pack | 7.94 | 125.9 |
| [Nanbeige4.3-3B](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-DEEPX) | published pack | 4.28 | 233.5 |

The [DX-M1 page of npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md#text-models) has the time to the first token, the accuracy and the conditions of each run.

Across 19 published packs, 12 have lower TPOT, 6 have lower TTFT, and 4 have both against DEEPX v0.4.3 alpha. [Comparison data](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/stock-vs-ours.md#deepx-dx-m1).

[Comparison with DX-RT](BENCHMARKS.md) · [More measurements](docs/performance.md)

## Documentation

- [runtime/README.md](runtime/README.md): manual build and the tools' flags
- [docs/README.md](docs/README.md): all pages
- [docs/troubleshooting.md](docs/troubleshooting.md): checks and the error table
- [tools/README.md](tools/README.md): export scripts and tests

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
