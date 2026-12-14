<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

# Runtime

C++20 runtime (`dx_open_rt`, `dx_open_llm`, `libdx_open_rt.a`) targeting `/dev/dxrt0` with [`dxm1-open 3.1.0`](../driver/README.md) (3.0.0 also works) and DX-M1 firmware 2.7.6.

## Build

```sh
cmake -S runtime -B /tmp/dx-build -DCMAKE_BUILD_TYPE=Release -DDX_OPEN_NATIVE=ON
cmake --build /tmp/dx-build --parallel
# Or without CMake:
make -C runtime -j$(nproc)
```

Check device and driver ABI:

```sh
/tmp/dx-build/dx_open_rt --info
/tmp/dx-build/dx_open_rt --caps
/tmp/dx-build/dx_open_rt --dma-test
```

## Vision and openpilot

Inputs are contiguous raw tensor files named `<tensor>_<frame>.bin` starting at frame `0`.

```sh
/tmp/dx-build/dx_open_rt --inspect model.dxnn
/tmp/dx-build/dx_open_rt --model model.dxnn --inputs inputs --outputs outputs --frames 5 --bench 100
```

Examples:

```sh
# ResNet-50 / MobileNetV2 / YOLO11n
python3 examples/vision.py prepare yolo sample.jpg inputs/images_0.bin
/tmp/dx-build/dx_open_rt --model yolo11n.dxnn --inputs inputs --outputs outputs
python3 examples/vision.py detect sample.jpg outputs/head8_0.bin outputs/head16_0.bin outputs/head32_0.bin

# openpilot (models from https://huggingface.co/Xylolabs/openpilot-DX-M1)
python3 examples/openpilot.py prepare driving driving.npz inputs --frames 5
/tmp/dx-build/dx_open_rt --model driving_supercombo.dxnn --inputs inputs --outputs outputs --frames 5
python3 examples/openpilot.py decode driving outputs/outputs_0.bin
```

## LLM decoding

All dense projections and LM-head shards stay resident in DX-M1 LPDDR5 (`NPU 1 / CPU 0`); embeddings, norms, short-conv/attention state, RoPE, and sampling run in C++20 on the host.

```sh
# LiquidAI/LFM3-1.7B (weights: https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1)
/tmp/dx-build/dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --output results

# SmolLM2-135M / Qwen3-0.6B
/tmp/dx-build/dx_open_llm --pack model/runtime --graphs model/build/baseline \
  --ids prompt.ids --max-new 32 --ctx 2048 --output results

# Text prompt wrapper
python3 examples/generate.py /tmp/dx-build/dx_open_llm model/runtime model/build/baseline \
  --prompt 'The capital of France is' --output results
```

Common flags:

- `--fast`: require Execution ABI 3 (`dxm1-open` 3.0.0 or later) strictly (default probes ABI 3 automatically).
- `--spin-us N`: completion spin budget in microseconds (`0..2000`, default `250`). With 3.1.0 a single-graph call reads its reply from the response slot during this spin, so use at least the longest graph time (e.g. `2000`).
- `--no-batch`: run LM-head shards serially instead of 3-core `EXEC_BATCH`.
- `--plan`: print graph count and LPDDR5 footprint without opening `/dev/dxrt0`.
- `--trace` / `--continuation-only`: teacher-forced logit dump (`<prompt>.logits.f32`).
- `--fp32 layers.f32`: run host FP32 reference instead of NPU graphs (`--lfm3`).
- `--temperature T --seed S`: sampling (`0` = greedy).

### Pack layouts

| Family | Files |
| --- | --- |
| LFM3 (`--lfm3`) | `layout.txt`, `embed.bf16`, `host.f32`, `scales.f32`, `tokenizer.json`, `chat_template.jinja`, `graphs/*.dxnn` (18 shared-input LM-head shards) |
| SmolLM2 / Qwen3 | `dims.txt`, `embed_head.f16`, `norms.f32`, `qkv_scales.f32`, `balanced.f32`, `rotary.f32`, `tokenizer.json`, `lNN_{qkv,o,mlp_in,mlp_out}.dxnn`, `headNN.dxnn` |

## C++ API

Link `libdx_open_rt.a` (or CMake target `dx::open_rt`) and include [dx_open_rt.hpp](dx_open_rt.hpp):

- `dx::Runtime`: single-graph inference with named input/output spans.
- `dx::Session`: multi-graph resident arena with `run_f32()` and batched `run_shared_f32()`.
- See [examples/bench_shared.cpp](../examples/bench_shared.cpp) for a standalone shared-input batch example.
