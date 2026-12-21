<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Model preparation tools

Optional [DX-COM 2.5.1](https://developer.deepx.ai/tech-docs/DXNN-SDK/DX-COM/02_06_Execution_of_DX-COM/) export scripts and driver/parity probes. Not needed at inference time.

## Vision models

Requires `dx-com`, PyTorch, TorchVision, ONNX, NumPy, Pillow (plus Ultralytics + `yolo11n.pt` for YOLO), with [Imagenette 320](https://github.com/fastai/imagenette) and [COCO128/COCO8](https://docs.ultralytics.com/datasets/detect/coco128/) under `data/`:

```sh
python3 tools/compile_vision.py resnet50 data /tmp/dxm1-models/resnet50
python3 tools/compile_vision.py mobilenet_v2 data /tmp/dxm1-models/mobilenet_v2
python3 tools/compile_vision.py yolo11n data /tmp/dxm1-models/yolo11n
```

## LFM3-1.7B

Exports and compiles 114 single-subgraph DXNN v9 graphs with no CPU fallback (18 SmoothQuant-aligned LM-head shards for `EXEC_BATCH`) and compares logits and greedy outputs across all eight fixtures against PyTorch FP32:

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

`ling3/host_fixtures.py` writes the records `dx_llm::ling3` is tested against: a KDA step, MLA in the publisher's non-absorbed form and the group-limited router, computed in float64 from inputs rounded to float32. Needs PyTorch and NumPy (and `safetensors` with `--ckpt`):

```sh
python3 tools/ling3/host_fixtures.py   # runtime/crates/dx-llm/tests/data/ling3_host.golden
python3 tools/ling3/host_fixtures.py --ckpt /path/to/Ling-3.0-tiny --out /tmp/ling3_real.golden
LING3_HOST_FIXTURES=/tmp/ling3_real.golden cargo test --manifest-path runtime/Cargo.toml \
  --target-dir /tmp/dx-build -p dx-llm --test ling3_host -- --ignored
cargo run --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build \
  -p dx-llm --example ling3_host_bench -- 1 512   # threads, MLA context
```

## Weight layout probe

Reproduces DX-COM INT8 pointwise weight packing (`4608 + floor(o / 64) * 576 * 64 + i * 64 + (o mod 64)`) and runs weight swaps on DX-M1:

```sh
python3 tools/probe_weights.py /tmp/dxm1-probe --fixtures
for m in a/conv b/conv swap-full swap-matrix; do
  /tmp/dx-build/release/dx_open_rt --model "/tmp/dxm1-probe/$m.dxnn" \
    --inputs /tmp/dxm1-probe/inputs --outputs "/tmp/dxm1-probe/out/$m" --frames 4
done
```

## DX-M1 dispatch benchmark

Build `dx-rt` probe examples:

```sh
cargo build --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build \
  --examples -p dx-rt
```

Run on an idle device with exclusive access (default is synchronous; prints output hash and latency percentiles):

```sh
/tmp/dx-build/release/examples/dispatch_bench --iters 100 --spin-us 2000 graph.dxnn
/tmp/dx-build/release/examples/dispatch_bench --async --host-us 100 --batch 5 graph.dxnn
/tmp/dx-build/release/examples/dispatch_bench --async --teardown --iters 5 long-graph.dxnn
/tmp/dx-build/release/examples/dispatch_bench --window-4m --async medium.dxnn
/tmp/dx-build/release/examples/dispatch_bench --sg --async large.dxnn
```

- `--async`: compares every output byte against an untimed sync reference while running CPU work (`--host-us`, default 50 µs, included in wall time) between submit and wait.
- `--batch N`: shared-input plan repeated `N` times (`N > 3` exercises refill on wait).
- `--teardown`: forks children to close one mapped fd and `SIGKILL` another directly after submit; requires a fresh sync session to succeed afterward.
- `--window-4m` / `--sg`: require `fast_trace=1`; `--window-4m` maps 4 MiB (`fast_opt` bit 2); `--sg` uses a `> 4 MiB` and `<= 32 MiB` registered transfer (`fast_opt` bit 9 / `0x200`, off by default; compare hash against bit-9-clear dmaengine). Both fail on zero polled blocks. Without an IOMMU that merges mappings, a buffer `> 4 MiB` spans more than 1024 pages; `--huge` backs registered buffers with THP (`madvise`, 2 MiB rounded) to fit `fast_sg_max_blocks`.

## DX-M1 driver checks

Run on an idle device after loading `dxrt_driver`:

```sh
/tmp/dx-build/release/examples/map_probe 20
/tmp/dx-build/release/examples/chain_test --rounds 20 l00_operator_out.dxnn l02_operator_out.dxnn
```

- `map_probe`: opens 20 sessions mapping `FAST_CAPS.max_mapping` (`<= 1 MiB`, as 3.1.0-era clients do; all must succeed) and probes `FAST_CAPS_V2` (`ENOMEM` allowed, since 3.2 retries smaller windows).
- `chain_test`: compares `EXEC_CHAIN` (2 to 8 equal-boundary graphs) byte for byte against sequential `EXEC_SYNC` and rejects plain or single-plan chains.

## C++ parity

`tools/parity.sh` builds `cpp-runtime-3.0.0` (`-DDX_OPEN_NATIVE=ON`), `dx_open_vlm` at `cpp-runtime-3.2.2` (OpenMP), and the Rust workspace, then compares DX-M1 outputs byte for byte (exits 1 on diff):

```sh
tools/parity.sh --wrap "flock /tmp/dxrt.lock" \
  vision:/models/resnet50.dxnn:/models/resnet50/inputs:40 \
  llm:/models/qwen3/runtime:/models/qwen3/build/baseline:/models/qwen3/trace.ids:256 \
  lfm3:/models/lfm3/pack:/models/lfm3/graphs:/models/lfm3/en_capital.ids:512 \
  vlm:/models/qwen35/pack:/models/qwen35/graphs:/models/qwen35/en_capital.ids:320:prefill
```

- `vision:MODEL:INPUT_DIR:FRAMES`: compares `dx_open_rt --run` files.
- `llm:PACK:GRAPHS:IDS[:CTX]` / `lfm3:...` (`--compat-3.0`): compares teacher-forced logits (if line 2 exists) and 128 greedy tokens.
- `vlm:PACK:GRAPHS:IDS[:CTX[:OPTS]]`: compares traced logits and 64 greedy tokens (`OPTS`: comma list of `prefill`, `outliers`).
- Flags: `--cpp-llm PATH`, `--cpp-vlm PATH`, `--rust DIR`, `--cpp DIR`, `--work DIR` (default `/tmp/dx-parity`).

Dense byte-identity holds only against GCC 15.2 `-DDX_OPEN_NATIVE=ON` on Zen 5 ([host math](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/runtime-reference.md)).

## Profiler report

`tools/dx_profile_report.py` parses Perfetto / Chrome Trace JSON exported by `dx_open_llm --profile` or `dx_open_prof` and prints achieved LPDDR5 bandwidth (omitting `% peak` unless `--peak-bw-gbs <GB/s>` supplies a measured reference peak), top-10 hotspot graphs, top-10 host gaps, TPOT percentiles, and bottleneck classification:

```sh
python3 tools/dx_profile_report.py trace.json --json summary.json [--peak-bw-gbs <GB/s>]
python3 tools/dx_profile_report.py --self-test
```
