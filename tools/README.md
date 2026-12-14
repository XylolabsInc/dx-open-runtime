<!-- SPDX-License-Identifier: MIT
```sh
 Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->
```

# Model preparation

Use the [DX-COM 2.5.1 Python compiler](https://developer.deepx.ai/tech-docs/DXNN-SDK/DX-COM/02_06_Execution_of_DX-COM/) to create DXNN files from pretrained checkpoints. At inference time the C++ executables only need the compiled files and Linux driver. Model and compiler licenses apply to their respective files.

Install the compiler, PyTorch, TorchVision, ONNX, NumPy, and Pillow in the build environment. For YOLO, also install Ultralytics and download the pretrained yolo11n.pt checkpoint. Set up the image directory with [Imagenette 320](https://github.com/fastai/imagenette), [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/), and [COCO8](https://docs.ultralytics.com/datasets/detect/coco8/). The sample reads imagenette2-320/train, imagenette2-320/val, coco128/images/train2017, and coco8/images/val under the image directory. Put the YOLO checkpoint at yolo11n.pt under that directory. The optional bus.jpg is a detector demo image.

```sh
python3 tools/compile_vision.py resnet50 data /tmp/dxm1-models/resnet50
python3 tools/compile_vision.py mobilenet_v2 data /tmp/dxm1-models/mobilenet_v2
python3 tools/compile_vision.py yolo11n data /tmp/dxm1-models/yolo11n
```

The script exports preprocessing inside each graph, calibrates on 80 images, and requires a single NPU partition. It saves the DXNN, matching image tensors and PyTorch FP32 outputs, and sample labels.

## Weight probe

```sh
python3 tools/probe_weights.py /tmp/dxm1-probe --fixtures
```

The two convolutions have the same weight extrema per output, and permutation-invariant calibration inputs preserve the calibration responses. The script compares the register maps and weight blobs. With --fixtures it reconstructs the INT8 matrix and creates full-weight and matrix-only swap controls.

```sh
for model in a/conv b/conv swap-full swap-matrix; do
  /tmp/dxm1-build/dx_open_rt --model "/tmp/dxm1-probe/$model.dxnn" \
    --inputs /tmp/dxm1-probe/inputs --outputs "/tmp/dxm1-probe/out/$model" --frames 4
done
```

Compare b/conv with swap-full and swap-matrix. For this template the byte offset of a weight at output channel o and input channel i is 4608 + floor(o / 64) × 576 × 64 + i × 64 + (o mod 64) within the weight blob. The first 2,304 prefix bytes were identical and 22 of the remaining prefix bytes differed. A general packer would also need to account for graph-specific quantization and any additional metadata.

## LFM3-1.7B preparation and compilation

The scripts under `tools/lfm3/` prepare host weights, capture real multi-domain calibration activations, export and compile all 114 DXNN v9 graphs (`NPU 1 / CPU 0`) with DX-COM 2.5.1, and compare teacher-forced logits against PyTorch FP32.

```sh
python3 tools/lfm3/reference.py /path/to/LFM3-1.7B /tmp/lfm3-work
"$build/dx_open_llm" --lfm3 --fp32 /tmp/lfm3-work/layers.f32 --pack /tmp/lfm3-work/artifacts/pack \
  --ctx 128 --max-new 16 --ids /tmp/lfm3-work/fixtures/en_capital.ids ... --trace --output /tmp/lfm3-work/fp32-trace
python3 tools/lfm3/evaluate.py /tmp/lfm3-work/fixtures /tmp/lfm3-work/fp32-trace \
  --generation /tmp/lfm3-work/fp32-greedy --fp32-gate --output /tmp/lfm3-work/artifacts/fp32-parity.json
python3 tools/lfm3/compile.py compile --work /tmp/lfm3-work --head-shards 18 --mlp-shards 1 --workers 4
python3 tools/lfm3/compile.py package --work /tmp/lfm3-work --head-shards 18 --mlp-shards 1
```

All 18 LM head shards share one SmoothQuant input scale derived from the full tied embedding matrix so the v3 runtime can execute them together in one `EXEC_BATCH` call.
