<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime

Rust workspace running DXNN v9 models on DEEPX DX-M1 over `/dev/dxrt0` with [`dxm1-open 3.2.2`](https://github.com/XylolabsInc/dx-open-driver) (3.0.0/3.1.0 supported) and FW 2.7.6. Builds `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_pack`, `dx_open_prof`, `libdx_open`, and Python `dx_open`.

## Build

Requires Rust 1.100+:

```sh
cargo build --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
cargo test --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
```

Outputs land in `/tmp/dx-build/release/` (`libdx_open.{so,a}`, C header [`dx_open.h`](crates/dx-capi/include/dx_open.h), C++20 profiler [`dx_profiler.hpp`](include/dx_profiler.hpp)). Default x86-64 target is `x86-64-v3` ([`.cargo/config.toml`](../.cargo/config.toml)); use `RUSTFLAGS="-C target-cpu=native"` locally or `--target aarch64-unknown-linux-gnu` on Pi 5.

Python wheel (3.11+):

```sh
pip install maturin
maturin build --profile release-unwind -m runtime/crates/dx-python/Cargo.toml -o /tmp/dx-build/wheels
pip install /tmp/dx-build/wheels/dx_open-*.whl
```

| Crate | Purpose |
| --- | --- |
| `dx-uapi` | Driver ABI mirror (legacy + ABI 3/4) and isolated OS/device `unsafe` layer. |
| `dxnn` | DXNN v9 container, JSON header subset, tensor encodings (`align_unit` 16-64). |
| `dx-rt` | Multi-graph `Session` (DMA window / registered buffers) and single-model `Runtime`. |
| `dx-pack` | Zero-copy `mmap` `.dxpack` (`DXPK` v1), `xylo_ext`, `SharedWeightPlanner`, ABI 4 `ExecChainScheduler`, hybrid DAG. |
| `dx-profiler` | Perfetto / Chrome Trace exporter and LPDDR5 roofline/hotspot analyzer. |
| `dx-llm` | Dense, LFM3, VLM, Nemotron-H, and SmolVLA decoders, host math, sampling. |
| `dx-cli` | `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_pack`, `dx_open_prof`. |
| `dx-capi` / `dx-python` | C ABI (`libdx_open`) and PyO3 `dx_open` module. |

## Device

Commands below assume `/tmp/dx-build/release` is on `PATH`:

```sh
dx_open_rt --info
dx_open_rt --caps
dx_open_rt --dma-test
```

On device-wide `EIO` after a firmware timeout, close all clients and run `sudo dx_open_rt --recover [DEVICE]` (default `/dev/dxrt0`; `--force` for stale holders; do not reload `dxrt_driver`). See [troubleshooting.md](../docs/troubleshooting.md#recover-a-fenced-device).

## Vision and openpilot

Inputs are raw tensor files `<tensor>_<frame>.bin` starting at frame `0`:

```sh
dx_open_rt --inspect model.dxnn
dx_open_rt --model model.dxnn --inputs inputs --outputs outputs --frames 5 --bench 100

# YOLO11n / ResNet-50 / MobileNetV2
python3 examples/vision.py prepare yolo sample.jpg inputs/images_0.bin
dx_open_rt --model yolo11n.dxnn --inputs inputs --outputs outputs
python3 examples/vision.py detect sample.jpg outputs/head8_0.bin outputs/head16_0.bin outputs/head32_0.bin

# openpilot (https://huggingface.co/Xylolabs/openpilot-DEEPX)
python3 examples/openpilot.py prepare driving driving.npz inputs --frames 5
dx_open_rt --model driving_supercombo.dxnn --inputs inputs --outputs outputs --frames 5
python3 examples/openpilot.py decode driving outputs/outputs_0.bin
```

## LLM decoding

Projections and LM-head shards stay resident in DX-M1 LPDDR5; embeddings, norms, RoPE, FP32 KV attention, ShortConv, SwiGLU, and sampling run on host CPU.

```sh
# LFM3-1.7B (https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX)
dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --prefill --spin-us 2000 --output results

# Dense / zoo.txt packs (Qwen3, Qwen2.5, Llama-3.2, MiniCPM5, LFM2.5, SmolLM2)
dx_open_llm --pack model/pack --graphs model/graphs --prefill --prefill-dir model/prefill_s16 \
  --ids prompt.ids --ctx 512 --max-new 128 --fast --fast-math --threads 6 --output results

python3 examples/generate.py model/runtime model/build/baseline --prompt 'The capital of France is'
```

`--ids` reads prompt IDs from line 1 (line 2 = reference continuation for `--trace`), writing `<stem>.{tokens,csv,logits.f32}`.

Key flags:

- Execution: `--fast` (ABI 3), `--spin-us N` (`0..2000`, default `250`; use `2000` on 3.1.0+), `--no-batch`, `--async-reap` (ABI 4 on 3.2+), `--threads N` (bit-exact).
- Weight sharing & planning: `--verify-shared-weights` (`DX_VERIFY_SHARED_WEIGHTS=1`, checks shared bytes via `READ_MEM` after load/close in `dx_open_llm` and `dx_open_vlm`), `DX_NO_WEIGHT_SHARE=1`, `--plan` (offline LFM3 footprint).
- Prefill & eval: `--prefill`, `--prefill-dir DIR` (swaps banks > ~3.82 GiB), `--trace`, `--continuation-only`, `--ref-topk DIR` (`<stem>.stats`), `--fp32 layers.f32` (`--lfm3`).
- Decoding & math: `--ignore-eos` (`--fixed-length`), `--temperature T --seed S` (`0` = greedy), `--compat-3.0`, `--fast-math`, `--kv-dtype fp32|bf16|int8` (`bf16`/`int8` experimental on dense).
- Profiling: `--profile TRACE.json`, `--profile-summary`, `--profile-json SUMMARY.json`, `--profile-label LABEL`, `--peak-bw-gbs GB/s` (Perfetto JSON + LPDDR5 roofline/hotspots; zero overhead when omitted). Offline: `dx_open_prof report TRACE.json [--peak-bw-gbs GB/s]` or `python3 tools/dx_profile_report.py TRACE.json`.

Pack layouts, host math/env vars, weight-sharing checks, profiler span spec, and C++ 3.0 parity/migration: [docs/runtime-reference.md](../docs/runtime-reference.md).

## `dx_open_vlm`

Runs VLM and hybrid text decoders (`dims.txt`: `kind qwen3`, `qwen35`, `gemma4`, `nemotron_h`; see [NEMOTRON_H.md](NEMOTRON_H.md) and [vlm-and-prefill.md](../docs/vlm-and-prefill.md)).

```sh
dx_open_vlm --pack qwen35/pack --graphs qwen35/graphs --ids prompt.ids \
  --prefill --threads 4 --max-new 128 --output results
```

Flags: `--prefill`, `--prefill-split-rows T` (default `64`; `0` = 128-only, `129` = 16-only), `--prefill-reference`, `--prefill-chunked`, `--outliers` (`outliers.txt` + `outliers_wt.bf16`), `--no-fused-ffn`, `--verify-shared-weights`, `--trace [--continuation-only]` / `--ref DIR`, `--fp32 dense.bf16`, `ZOO_ZERO=1` / `ZOO_SHIFT=c` / `ZOO_SHIFT_ON=PATTERN`, plus `ffn.txt` and `graph_map.txt`.

## `dx_open_vla`

Runs SmolVLA action chunks (`vla.txt`: `model smolvla`) with DX-M1 row graphs (`prefill.txt`) and host resize, attention, norms, and flow matching:

```sh
dx_open_vla --pack smolvla/pack --graphs smolvla/graphs --obs obs/*.obs --out actions
dx_open_vla --score smolvla/eval --out actions
```

Inputs are `DXVLAOB1` `.obs` files ([`observation.rs`](crates/dx-llm/src/vla/observation.rs)); outputs are `NAME.{actions.f32,run.txt,timings.csv}`. Supports `twoplane.txt`, `token_embed.bf16`, mixed FP32/`dxcc vla-row` INT8 graphs, `--score REF_DIR`, `--host-fp32 FILE`, `--vision-profile`, `--stop-file PATH`, and `--allow-generic-build` (`DX_ALLOW_GENERIC_BUILD=1`).

## `dx_open_pack` and APIs

`.dxpack` (`DXPK` v1) bundles run via `dx_open_pack` (`inspect`, `verify`, `plan`, `dry-run`, `run`). Driver probes (`chain_test`, `map_probe`, `dispatch_bench`): [tools/README.md](../tools/README.md#dx-m1-dispatch-benchmark).

| API | Entry points |
| --- | --- |
| C | [`dx_open.h`](crates/dx-capi/include/dx_open.h), `-ldx_open`: `dx_session_open`, `dx_session_run_shared_f32`, `DxRuntime`, `DxLlm` ([`smoke.c`](crates/dx-capi/tests/c/smoke.c)). |
| Python | `import dx_open`: `Runtime`, `Session`, `Llm`, `device_info()`, `driver_capabilities()`, `inspect()`, `dma_test()`. |
| Rust | `dx_rt::Session::new(&["l00_qkv.dxnn"], Submission::Automatic, DEFAULT_SPIN_US)` ([`bench_shared.rs`](crates/dx-rt/examples/bench_shared.rs), [`dispatch_bench.rs`](crates/dx-rt/examples/dispatch_bench.rs)). |

## License

Apache-2.0 ([LICENSE](../LICENSE), [NOTICE](../NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
