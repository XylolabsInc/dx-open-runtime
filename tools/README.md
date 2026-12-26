<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Model preparation tools

You don't need these tools to run a model. The export scripts use [DX-COM 2.5.1](https://developer.deepx.ai/tech-docs/DXNN-SDK/DX-COM/02_06_Execution_of_DX-COM/).

## Vision models

Needs `dx-com`, PyTorch, TorchVision, ONNX, NumPy and Pillow (for YOLO also Ultralytics and `yolo11n.pt`), and [Imagenette 320](https://github.com/fastai/imagenette) and [COCO128/COCO8](https://docs.ultralytics.com/datasets/detect/coco128/) under `data/`:

```sh
python3 tools/compile_vision.py resnet50 data /tmp/dxm1-models/resnet50
python3 tools/compile_vision.py mobilenet_v2 data /tmp/dxm1-models/mobilenet_v2
python3 tools/compile_vision.py yolo11n data /tmp/dxm1-models/yolo11n
```

## LFM3-1.7B

Exports the model, compares the host runtime with PyTorch FP32 on eight fixtures, and compiles and packages the 114 graphs:

```sh
python3 tools/lfm3/reference.py /path/to/LFM3-1.7B /tmp/lfm3-work
set --
for f in /tmp/lfm3-work/fixtures/*.ids; do set -- "$@" --ids "$f"; done
/tmp/dx-build/release/dx_open_llm --lfm3 --fp32 /tmp/lfm3-work/layers.f32 \
  --pack /tmp/lfm3-work/artifacts/pack --ctx 128 --max-new 16 "$@" \
  --trace --output /tmp/lfm3-work/fp32-trace
/tmp/dx-build/release/dx_open_llm --lfm3 --fp32 /tmp/lfm3-work/layers.f32 \
  --pack /tmp/lfm3-work/artifacts/pack --ctx 128 --max-new 16 "$@" \
  --output /tmp/lfm3-work/fp32-greedy
python3 tools/lfm3/evaluate.py /tmp/lfm3-work/fixtures /tmp/lfm3-work/fp32-trace \
  --generation /tmp/lfm3-work/fp32-greedy --fp32-gate --output /tmp/lfm3-work/artifacts/fp32-parity.json
python3 tools/lfm3/compile.py compile --work /tmp/lfm3-work --head-shards 18 --mlp-shards 1 --workers 4
python3 tools/lfm3/compile.py package --work /tmp/lfm3-work --head-shards 18 --mlp-shards 1
```

## Ling-3.0 host ops

`ling3/host_fixtures.py` writes the reference values for the `dx_llm::ling3` tests. Needs PyTorch and NumPy, and `safetensors` with `--ckpt`:

```sh
python3 tools/ling3/host_fixtures.py   # runtime/crates/dx-llm/tests/data/ling3_host.golden
python3 tools/ling3/host_fixtures.py --ckpt /path/to/Ling-3.0-tiny --out /tmp/ling3_real.golden
LING3_HOST_FIXTURES=/tmp/ling3_real.golden cargo test --manifest-path runtime/Cargo.toml \
  --target-dir /tmp/dx-build -p dx-llm --test ling3_host -- --ignored
cargo run --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build \
  -p dx-llm --example ling3_host_bench -- 1 512   # threads, MLA context
```

## Weight layout probe

Checks the INT8 weight order of a DX-COM graph by swapping weights between two graphs and running them on the card:

```sh
python3 tools/probe_weights.py /tmp/dxm1-probe --fixtures
for m in a/conv b/conv swap-full swap-matrix; do
  /tmp/dx-build/release/dx_open_rt --model "/tmp/dxm1-probe/$m.dxnn" \
    --inputs /tmp/dxm1-probe/inputs --outputs "/tmp/dxm1-probe/out/$m" --frames 4
done
```

## DX-M1 dispatch benchmark

Build the `dx-rt` examples and run them on an idle card:

```sh
cargo build --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build \
  --examples -p dx-rt
/tmp/dx-build/release/examples/dispatch_bench --iters 100 --spin-us 2000 graph.dxnn
/tmp/dx-build/release/examples/dispatch_bench --async --host-us 100 --batch 5 graph.dxnn
/tmp/dx-build/release/examples/dispatch_bench --async --teardown --iters 5 long-graph.dxnn
/tmp/dx-build/release/examples/dispatch_bench --window-4m --async medium.dxnn
/tmp/dx-build/release/examples/dispatch_bench --sg --async large.dxnn
```

It prints latency percentiles and a hash of the outputs.

| Option | Effect |
| --- | --- |
| `--async` | submit and wait separately, with `--host-us` of CPU work in between (default 50), and compare every output byte with a synchronous run |
| `--batch N` | run the graph `N` times on one shared input |
| `--teardown` | close or kill a client right after a submission, then check that a new session works |
| `--window-4m` | use the 4 MiB window; needs the driver parameters `fast_trace=1` and `fast_opt` bit 2 |
| `--sg` | use a registered transfer of more than 4 and at most 32 MiB; needs `fast_trace=1` and `fast_opt` bit 9 (`0x200`, off by default) |
| `--huge` | use huge pages for registered buffers, for `--sg` on hosts without an IOMMU |

## DX-M1 driver checks

Run on an idle card after loading `dxrt_driver`:

```sh
/tmp/dx-build/release/examples/map_probe 20
/tmp/dx-build/release/examples/chain_test --rounds 20 l00_operator_out.dxnn l02_operator_out.dxnn
```

`map_probe` opens 20 sessions with the 1 MiB window, which must all succeed, and tries the 4 MiB window, where `ENOMEM` is allowed. `chain_test` compares chains of 2 to 8 graphs with equal input and output sizes byte for byte with single runs.

## C++ parity

`tools/parity.sh` builds the last C++ runtime (`cpp-runtime-3.2.2`, or prebuilt binaries passed with `--cpp`, `--cpp-llm` or `--cpp-vlm`) and the Rust workspace and compares their outputs on the card byte for byte. It exits with 1 on a difference:

```sh
tools/parity.sh --wrap "flock /tmp/dxrt.lock" \
  vision:/models/resnet50.dxnn:/models/resnet50/inputs:40 \
  llm:/models/qwen3/runtime:/models/qwen3/build/baseline:/models/qwen3/trace.ids:256 \
  lfm3:/models/lfm3/pack:/models/lfm3/graphs:/models/lfm3/en_capital.ids:512 \
  vlm:/models/qwen35/pack:/models/qwen35/graphs:/models/qwen35/en_capital.ids:320:prefill
```

| Case | Compares |
| --- | --- |
| `vision:MODEL:INPUT_DIR:FRAMES` | output files of `dx_open_rt --run` |
| `llm:PACK:GRAPHS:IDS[:CTX]`, `lfm3:...` (`--compat-3.0`) | 128 greedy tokens, and logits if the IDs file has a second line |
| `vlm:PACK:GRAPHS:IDS[:CTX[:OPTS]]` | logits and 64 greedy tokens; `OPTS` is a comma list of `prefill` and `outliers` |

Flags: `--cpp-ref REF`, `--cpp-llm PATH`, `--cpp-vlm PATH`, `--rust DIR`, `--cpp DIR`, `--work DIR` (default `/tmp/dx-parity`). Dense outputs are identical only if GCC 15.2 builds the C++ side with `-DDX_OPEN_NATIVE=ON` on a Zen 5 host.

## Profiler report

`tools/dx_profile_report.py` reads a trace from `dx_open_llm --profile` or `dx_open_prof` and prints the memory bandwidth, the ten slowest graphs, the ten longest host gaps, TPOT percentiles and the likely bottleneck:

```sh
python3 tools/dx_profile_report.py trace.json --json summary.json [--peak-bw-gbs <GB/s>]
python3 tools/dx_profile_report.py --self-test
```
