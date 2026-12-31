<!-- SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">npu40-open-runtime</h1>

Runtime, CLI (`npu40-rt`), C library (`libnpu40_open_rt`), and trace profiler for the PCIe NPU card and USB NPU stick.

- PCIe NPU card: Linux device driver in [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver); models run on hardware, `--mock`, or `--cpu-sim` (on `pack-llm`, `decide`, `pack-linears`, `pack-onnx`, and `smolvla`).
- USB NPU stick: Linux USB driver in [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver); CLI supports device inspection (`info`) and copy checks (`npu40u-copy-check`) on hardware or `--mock`.

## Install

Prebuilt Linux `x86_64` binary:

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/npu40-open-runtime/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
npu40-rt info --mock
```

From source (Rust 1.89 or newer, edition 2024):

```sh
git clone https://github.com/XylolabsInc/npu40-open-runtime.git
cd npu40-open-runtime
./scripts/install.sh
```

Pass `--with-ffi` to also build and install `libnpu40_open_rt` and `npu40_open_rt.h`. See [docs/install-and-build.md](docs/install-and-build.md) for all options and prerequisites.

## Common commands

```sh
# Device identity and telemetry (add --mock without hardware)
npu40-rt info
npu40-rt info --device /dev/npu40_usb0 --mock
npu40-rt npu40u-copy-check --mock

# Inspect and verify model files
npu40-rt inspect model.n40 --verify-checksums
npu40-rt bundle-inspect pack.n40pack --verify

# Run a compiled .n40pack LLM, ONNX graph, decision model, or robot policy
npu40-rt pack-llm pack.n40pack --chat --prompt "Hello" --max-tokens 32
npu40-rt pack-onnx model.n40pack --inputs input.npy --out-npy output.npy
npu40-rt decide model.n40pack --request request.json
npu40-rt smolvla model.n40pack --host smolvla_host.safetensors --tokenizer tokenizer.json --stats meta/stats.json --task "Pick up the cube." --image cam1.png --state 0.0,0.0

# Run an .n40 model or Hugging Face bundle directory
npu40-rt run model.n40 --mode global8 --iters 10 --profile trace.json
npu40-rt profile-report trace.json --top 10
```

Run `npu40-rt <command> --help` for full flags.

## Workspace crates

| Crate | Contents |
| --- | --- |
| `crates/npu40-n40` | `.n40` (v7/v8) and Hugging Face bundle parser, MsgPack metadata, checksums |
| `crates/npu40-ioctl` | Linux ioctl/mmap bindings, mock device, and USB NPU stick session |
| `crates/npu40-rt` | Inference engine, scheduler, vision, LLM, VLM, ASR, and USB runners |
| `crates/npu40-ext` | `.n40pack` reader, `pack-llm`, `pack-onnx`, `pack-linears`, `decide`, `smolvla`, multimodal sidecars, and mesh module |
| `crates/npu40-cli` | `npu40-rt` CLI binary |
| `crates/npu40-ffi` | `libnpu40_open_rt` C ABI library and `include/npu40_open_rt.h` |
| `crates/npu40-prof` | Trace recording, telemetry polling, and `profile-report` summaries |

## Documentation

- [docs/install-and-build.md](docs/install-and-build.md): installation, source builds, `run-hf.sh`, and examples.
- [docs/cli-reference.md](docs/cli-reference.md): `npu40-rt` subcommands, flags, and environment variables.
- [docs/api-and-profiling.md](docs/api-and-profiling.md): C library API, `pack-linears --serve` protocol, and profiler APIs.
- [docs/file-formats.md](docs/file-formats.md): `.n40`, `.n40pack`, ONNX plan, and input file formats used by the tools.
- [docs/supported-models.md](docs/supported-models.md): model families and runners.

Related repositories: [npu40-open-suite](https://github.com/XylolabsInc/npu40-open-suite), [npu40-open-compiler](https://github.com/XylolabsInc/npu40-open-compiler), [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver), [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver).

## License

Xylolabs Proprietary License, Version 1.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
