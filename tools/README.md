<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Model preparation tools

Optional compilation scripts using [DX-COM 2.5.1](https://developer.deepx.ai/tech-docs/DXNN-SDK/DX-COM/02_06_Execution_of_DX-COM/). Not required at inference time.

## Vision models

Install `dx-com`, PyTorch, TorchVision, ONNX, NumPy, Pillow (plus Ultralytics and `yolo11n.pt` for YOLO). Place [Imagenette 320](https://github.com/fastai/imagenette) and [COCO128/COCO8](https://docs.ultralytics.com/datasets/detect/coco128/) under `data/`:

```sh
python3 tools/compile_vision.py resnet50 data /tmp/dxm1-models/resnet50
python3 tools/compile_vision.py mobilenet_v2 data /tmp/dxm1-models/mobilenet_v2
python3 tools/compile_vision.py yolo11n data /tmp/dxm1-models/yolo11n
```

## LFM3-1.7B

Exports and compiles all 114 `NPU 1 / CPU 0` DXNN v9 graphs (including 18 SmoothQuant-aligned LM-head shards for `EXEC_BATCH`) and checks logits against PyTorch FP32:

```sh
python3 tools/lfm3/reference.py /path/to/LFM3-1.7B /tmp/lfm3-work
/tmp/dx-build/release/dx_open_llm --lfm3 --fp32 /tmp/lfm3-work/layers.f32 \
  --pack /tmp/lfm3-work/artifacts/pack --ctx 128 --max-new 16 \
  --ids /tmp/lfm3-work/fixtures/en_capital.ids --trace --output /tmp/lfm3-work/fp32-trace
python3 tools/lfm3/evaluate.py /tmp/lfm3-work/fixtures /tmp/lfm3-work/fp32-trace \
  --generation /tmp/lfm3-work/fp32-greedy --fp32-gate --output /tmp/lfm3-work/artifacts/fp32-parity.json
python3 tools/lfm3/compile.py compile --work /tmp/lfm3-work --head-shards 18 --mlp-shards 1 --workers 4
python3 tools/lfm3/compile.py package --work /tmp/lfm3-work --head-shards 18 --mlp-shards 1
```

## Weight layout probe

Reproduces DX-COM's INT8 pointwise weight packing layout (`4608 + floor(o / 64) * 576 * 64 + i * 64 + (o mod 64)`) and verifies weight swaps on DX-M1:

```sh
python3 tools/probe_weights.py /tmp/dxm1-probe --fixtures
for m in a/conv b/conv swap-full swap-matrix; do
  /tmp/dx-build/release/dx_open_rt --model "/tmp/dxm1-probe/$m.dxnn" \
    --inputs /tmp/dxm1-probe/inputs --outputs "/tmp/dxm1-probe/out/$m" --frames 4
done
```

## DX-M1 dispatch benchmark

The driver probes are examples of the `dx-rt` crate. Build them once:

```sh
cargo build --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build \
  --examples -p dx-rt
```

Run on an idle device with exclusive access. The default mode uses synchronous
execution and prints the output hash and latency percentiles.

```sh
/tmp/dx-build/release/examples/dispatch_bench --iters 100 --spin-us 2000 graph.dxnn
/tmp/dx-build/release/examples/dispatch_bench --async --host-us 100 --batch 5 graph.dxnn
/tmp/dx-build/release/examples/dispatch_bench --async --teardown --iters 5 long-graph.dxnn
/tmp/dx-build/release/examples/dispatch_bench --window-4m --async medium.dxnn
/tmp/dx-build/release/examples/dispatch_bench --sg --async large.dxnn
```

- `--async` runs a synchronous reference for every input outside the timed region, overwrites the output buffer, executes independent CPU work between submit and wait, and checks all output bytes. Wall time includes that CPU work. The default work interval is 50 µs.
- `--batch N` repeats a graph in one shared-input plan with separate output arenas. Counts above three exercise refill during wait.
- `--teardown` starts separate child processes (the probe runs itself again), closes one session's file with a live mapping and kills the other with `SIGKILL` directly after submission. A new session must complete a synchronous request after each exit. Use a long graph to exercise an in-flight request.
- `--window-4m` maps exactly 4 MiB. Pick a graph whose input, output and results page fit. `--sg` requires a transfer over 4 MiB and at most 32 MiB, with sufficient memlock for both registered buffers. Both flags require `dxrt_driver fast_trace=1`; `--window-4m` needs `fast_opt` bit 2 and `--sg` needs bit 9 (`0x200`, off by default). They fail if either polled block count is zero. With bit 9 clear, the same graph without `--sg` uses registered buffers over dmaengine, which gives the reference hash for the polled SG run. Without an IOMMU that merges mappings, a buffer over 4 MiB maps to more than 1024 separate pages; `--huge` backs every registered buffer with transparent huge pages (`madvise`, rounded up to 2 MiB) so the list fits `fast_sg_max_blocks`.

## DX-M1 driver checks

Run on an idle device with exclusive access, after loading a new `dxrt_driver`.

```sh
/tmp/dx-build/release/examples/map_probe 20
/tmp/dx-build/release/examples/chain_test --rounds 20 l00_operator_out.dxnn l02_operator_out.dxnn
```

- `map_probe` maps `FAST_CAPS.max_mapping` in 20 fresh sessions, as 3.1.0-era clients do for multi-graph sessions, and fails unless every mapping succeeds and the size is at most 1 MiB. It also times the `FAST_CAPS_V2` size; `ENOMEM` there is allowed because the 3.2 runtime retries smaller windows.
- `chain_test` runs 2 to 8 graphs as one `EXEC_CHAIN` and as separate `EXEC_SYNC` calls with the output carried through host memory, and requires identical final bytes. Each graph's input size must equal the previous output size. It also checks that a chain with a plain plan or a single plan is refused.

## C++ parity

`tools/parity.sh` builds the C++ runtime at tag `cpp-runtime-3.0.0` (CMake with `-DDX_OPEN_NATIVE=ON`, or the same flags passed to `g++`), `dx_open_vlm` at tag `cpp-runtime-3.2.2` (the last C++ sources, with OpenMP) and the Rust workspace, runs each check with both on a DX-M1, and compares the outputs byte for byte:

```sh
tools/parity.sh --wrap "flock /tmp/dxrt.lock" \
  vision:/models/resnet50.dxnn:/models/resnet50/inputs:40 \
  llm:/models/qwen3/runtime:/models/qwen3/build/baseline:/models/qwen3/trace.ids:256 \
  lfm3:/models/lfm3/pack:/models/lfm3/graphs:/models/lfm3/en_capital.ids:512 \
  vlm:/models/qwen35/pack:/models/qwen35/graphs:/models/qwen35/en_capital.ids:320:prefill
```

- `vision:MODEL:INPUT_DIR:FRAMES` compares every output file of `dx_open_rt --run`.
- `llm:PACK:GRAPHS:IDS[:CTX]` compares teacher-forced logits (when the ids file has a continuation line) and 128 greedy tokens.
- `lfm3:...` does the same with `--lfm3`; the Rust side runs with `--compat-3.0`.
- `vlm:PACK:GRAPHS:IDS[:CTX[:OPTS]]` compares `dx_open_vlm` logits of every traced row and 64 greedy tokens. `OPTS` is a comma list: `prefill` (batched prefill, then the continuation rows) and `outliers`.
- `--cpp-llm PATH` compares against another C++ `dx_open_llm` and `--cpp-vlm PATH` against a prebuilt C++ `dx_open_vlm`; `--rust DIR` and `--cpp DIR` use prebuilt binaries instead of building; `--work DIR` sets the build and output directory (default `/tmp/dx-parity`).

The dense results are byte-identical only against that native build with GCC 15.2 on a Zen 5 host (see [runtime/README.md](../runtime/README.md#host-math)). The script exits 1 if any check differs.
