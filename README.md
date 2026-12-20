<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-runtime</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

The DEEPX DX-M1 runtime loads DXNN v9 graphs and `.dxpack` bundles.
Its offline profiler can generate a synthetic decode trace on a machine without a card.

## Install and start

For the Linux x86-64-v3 release (AVX2 and FMA), use Git, Bash, curl, tar
and `sha256sum` or `shasum`. The installer checks the archive and installs
the seven CLI tools in `~/.local/bin` by default.

```sh
git clone --depth 1 https://github.com/XylolabsInc/dx-open-runtime.git && cd dx-open-runtime &&
./scripts/install.sh --prebuilt &&
"${PREFIX:-$HOME/.local}/bin/dx_open_prof" demo
```

For the CLI examples below, run `export PATH="${PREFIX:-$HOME/.local}/bin:$PATH"`.
See the [build instructions](runtime/README.md#build-and-install) for C and Python bindings.

## Quickstart for agents

From the checkout root, use Bash, Rust 1.100+ (Cargo) and a C compiler.
Build the tools and save the synthetic profile as JSON.

```sh
prefix=$(mktemp -d "${TMPDIR:-/tmp}/dx-open-runtime.XXXXXX") &&
./scripts/install.sh --prefix "$prefix" --target-dir "${CARGO_TARGET_DIR:-$prefix/target}" &&
"$prefix/bin/dx_open_prof" demo --json "$prefix/report.json"
```

Exit 0 writes `$prefix/report.json`. Stop on any nonzero exit. The profiler
prints `dx-m1-synthetic-decode` for the demo. To detect the Linux device node,
use `test -c /dev/dxrt0` (0 present, 1 absent). The demo always runs offline.
To test bundle loading and mock execution with in-memory fixtures, run
`cargo test --manifest-path runtime/Cargo.toml -p dx-pack --test integration`.
With a local bundle, use
`"$prefix/bin/dx_open_pack" verify model.dxpack` followed by
`"$prefix/bin/dx_open_pack" dry-run model.dxpack --loops 4`.
See [AGENTS.md](AGENTS.md) for workspace tests.

## Run a model

Install [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) on Linux.
Check `fuser /dev/dxrt0` (psmisc) before opening the card. When idle, use
`dx_open_rt --info` and `dx_open_rt --caps` to inspect the driver and firmware.
For a DMA check, run `dx_open_rt --dma-test`.

The [model collection](https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5)
includes LFM3 and Qwen exports. In a Python virtual environment with pip, install the
`hf` CLI and tokenizer, then run a prompt.

```sh
python3 -m pip install huggingface-hub tokenizers
./scripts/run-llm.sh --model Xylolabs/LFM3-1.7B-DEEPX --prompt "Explain DMA briefly." --max-new 64
./scripts/run-llm.sh --model Xylolabs/Qwen3-0.6B-DEEPX --prompt "Hello" --max-new 64
```

The helper also accepts a local directory with `pack/` and `graphs/`.
For an LFM3 export, `dx_open_llm --lfm3 --pack pack --graphs graphs --plan`
reports graph count and device bytes offline. For a fenced device after
a timeout, follow [the recovery instructions](docs/troubleshooting.md#recover-a-fenced-device).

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

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
