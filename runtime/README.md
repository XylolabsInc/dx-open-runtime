<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime

Works with [`dxm1-open 3.2.2`](https://github.com/XylolabsInc/dx-open-driver) (3.0.0 and 3.1.0 also work) and firmware 2.7.6. The [tools](../README.md#tools) and [crates](../docs/runtime-reference.md#dx-m1-runtime-architecture) have their own tables.

## Build

[`scripts/install.sh`](../scripts/install.sh) builds and installs the tools (see the [README](../README.md#slowstart-for-humans)). To build with Cargo directly:

```sh
cargo build --release --locked --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
cargo test --locked --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
```

Run these from the repository root so Cargo picks up [`.cargo/config.toml`](../.cargo/config.toml), which targets `x86-64-v3` (AVX2 and FMA) on x86-64 Linux. Pass `RUSTFLAGS="-C target-cpu=native"` to build for the local CPU. A Raspberry Pi 5 builds natively with the same commands; a cross build with `--target aarch64-unknown-linux-gnu` writes to `/tmp/dx-build/aarch64-unknown-linux-gnu/release/`.

## Device

```sh
dx_open_rt --info
dx_open_rt --caps
dx_open_rt --dma-test
```

If every call returns `EIO` after a timeout, [recover the card](../docs/troubleshooting.md#recover-a-fenced-device).

## Vision and openpilot

Inputs are raw `<tensor>_<frame>.bin` starting at frame `0`:

```sh
dx_open_rt --inspect model.dxnn
dx_open_rt --model model.dxnn --inputs inputs --outputs outputs --frames 5 --bench 100

# YOLO11n / ResNet-50 / MobileNetV2
python3 examples/vision.py prepare yolo sample.jpg inputs/images_0.bin
dx_open_rt --model yolo11n.dxnn --inputs inputs --outputs outputs
python3 examples/vision.py detect sample.jpg outputs/head8_0.bin outputs/head16_0.bin outputs/head32_0.bin

# openpilot (Xylolabs/openpilot-DEEPX)
python3 examples/openpilot.py prepare driving driving.npz inputs --frames 5
dx_open_rt --model driving_supercombo.dxnn --inputs inputs --outputs outputs --frames 5
python3 examples/openpilot.py decode driving outputs/outputs_0.bin
```

## LLM decoding

```sh
# One-command HF download, tokenize, run, and decode
./scripts/run-llm.sh --model Xylolabs/LFM3-1.7B-DEEPX --prompt "Hello" --max-new 64

# Direct dx_open_llm CLI (LFM3-1.7B)
dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --prefill --spin-us 2000 --output results

# Dense / zoo.txt packs (Qwen3, Qwen2.5, Llama-3.2, MiniCPM5, LFM2.5, SmolLM2)
dx_open_llm --pack model/pack --graphs model/graphs --prefill --prefill-dir model/prefill_s16 \
  --ids prompt.ids --ctx 512 --max-new 128 --fast --fast-math --threads 6 --output results

# Python binding (install with ./scripts/install.sh --with-python)
python3 examples/generate.py model/pack model/graphs --prompt 'The capital of France is'
```

Line 1 of an `--ids` file has the prompt's token IDs, and line 2 a reference continuation for `--trace`. The outputs are `<stem>.tokens` and `<stem>.csv` ([columns](../docs/performance.md#rerunning-a-comparison)).

| Flag | Effect |
| --- | --- |
| `--spin-us N` | how long to poll for a result before sleeping, 0 to 2000, default 250. use 2000 on driver 3.1.0 and newer |
| `--fast`, `--v2`, `--split` | [submission path](../docs/device-interface.md#submission-paths) |
| `--async-reap` | submit and wait separately (driver 3.2 and newer); off by default |
| `--no-batch` | run graphs that share an input one after another |
| `--threads N` | host threads; the results stay the same |
| `--fast-math`, `--compat-3.0`, `--kv-dtype fp32\|bf16\|int8` | [host math](../docs/runtime-reference.md#host-math) |
| `--prefill`, `--prefill-dir DIR` | [prompt graphs](../docs/vlm-and-prefill.md#prompt-graph-sets), optionally from another directory |
| `--temperature T`, `--seed S` | sampling; `0` is greedy |
| `--ignore-eos` (`--fixed-length`) | go on after the end-of-text token |
| `--trace`, `--continuation-only`, `--ref-topk DIR` | logits or [accuracy](../docs/vlm-and-prefill.md#accuracy-checks) against a reference |
| `--fp32 layers.f32` | run the projections on the host (`--lfm3`) |
| `--plan` | print the device memory a pack needs, without a card (LFM3 and the experimental modes) |
| `--verify-shared-weights` | check [shared weights](../docs/runtime-reference.md#weight-sharing) on the card |
| `--profile TRACE.json`, `--profile-summary`, `--profile-json SUMMARY.json`, `--profile-label LABEL`, `--peak-bw-gbs GB/s` | [profiling](../docs/runtime-reference.md#profiler-traces); `dx_open_prof report TRACE.json` summarizes a trace later |

[LLM decode](../docs/llm-decode.md) covers sharded packs, embeddings, Ling-3.0 and the experimental modes.

## C, Python and Rust

[Examples](../docs/runtime-reference.md#c-api) for `libdx_open` ([`dx_open.h`](crates/dx-capi/include/dx_open.h)), the Python module `dx_open` and the `dx-rt` crate are in the runtime reference.

## `dx_open_vlm`

```sh
dx_open_vlm --pack qwen35/pack --graphs qwen35/graphs --ids prompt.ids \
  --prefill --threads 4 --max-new 128 --output results
```

Most `dx_open_llm` flags work here too. Image and audio input, prompt graphs and accuracy checks are in [VLM and prefill](../docs/vlm-and-prefill.md).

| Flag | Effect |
| --- | --- |
| `--prefill-split-rows T`, `--prefill-reference`, `--prefill-chunked` | [prompt graphs](../docs/vlm-and-prefill.md#prompt-graph-sets) |
| `--outliers` | run the largest down inputs [on the host](../docs/runtime-reference.md#int8-input-and-outliers) |
| `--no-fused-ffn` | ignore the graphs in `ffn.txt` |
| `--ref DIR`, `--fp32 dense.bf16` | [accuracy checks](../docs/vlm-and-prefill.md#accuracy-checks) |

For experiments with the graph inputs there are `ZOO_ZERO=1`, `ZOO_SHIFT=c` and `ZOO_SHIFT_ON=PATTERN`.

## `dx_open_vla`

```sh
dx_open_vla --pack smolvla/pack --graphs smolvla/graphs --obs obs/*.obs --out actions
dx_open_vla --score smolvla/eval --out actions
```

Check the exit code before using an action file. A run clears the earlier outputs of the observations it names, but a usage error leaves them in place. A run whose input has the name of one of its outputs is refused.

If `SHA256SUMS` (the format of `sha256sum`) is in the pack folder, or in the folder above it and names files of the pack, every pack and graph file is compared with it before the device opens. A changed, missing or unlisted file stops the run. Without `SHA256SUMS` the command prints a warning and runs.

Files, scoring and the other options: [SmolVLA details](../docs/runtime-reference.md#smolvla-details).

## `dx_open_pack`

`inspect`, `verify`, `plan`, `dry-run` and `run` work on `.dxpack` bundles; `inspect` also reads a `.dxnn`. `dx_open_pack quant` [prints and checks weight widths](../docs/runtime-reference.md#dx_open_pack-quant).

## `dx_open_tts`

Turns prompt embeddings into Qwen3-TTS 12 Hz codec frames, for the `1.7B` and `0.6B` checkpoints. Needs driver 3.2 or newer.

```sh
dx_open_tts --pack qwen3-tts/pack --graphs qwen3-tts/graphs --fast --plan
dx_open_tts --pack qwen3-tts/pack --graphs qwen3-tts/graphs \
  --prompt-embeds prompt_embeds.f32 --trailing trailing.f32 --pad-embed pad_embed.f32 \
  --max-frames 128 --fast --spin-us 2000 --output out
```

The pack has `tts.json`, `graphs.txt`, `host.f32`, `embed.bf16` and `scales.f32`. The embedding inputs are little-endian FP32 rows. The output folder gets `codes.u16` (`[frames, 16]`) and `metrics.json`; decode the codes to 24 kHz audio with the upstream 12 Hz speech tokenizer. `--async-reap` has an effect only with `--spin-us` of at least 600.

## License

Apache-2.0 ([LICENSE](../LICENSE), [NOTICE](../NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
