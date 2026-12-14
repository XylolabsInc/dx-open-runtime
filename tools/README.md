<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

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
/tmp/dx-build/dx_open_llm --lfm3 --fp32 /tmp/lfm3-work/layers.f32 \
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
  /tmp/dx-build/dx_open_rt --model "/tmp/dxm1-probe/$m.dxnn" \
    --inputs /tmp/dxm1-probe/inputs --outputs "/tmp/dxm1-probe/out/$m" --frames 4
done
```
