<!-- SPDX-License-Identifier: MIT
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

# Build and run

Use 64-bit little-endian Linux, a C++20 compiler, and the [DEEPX Linux driver](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.0) with the DX-M1 firmware. Reserve /dev/dxrt0 for one process and use trusted DXNN files. The advisory lock coordinates processes that honor it. The driver exposes the device memory map to other processes.

```sh
build=/tmp/dxm1-build
cmake -S runtime -B "$build" -DCMAKE_BUILD_TYPE=Release -DDX_OPEN_NATIVE=ON
cmake --build "$build" --parallel
ldd "$build/dx_open_rt"
ldd "$build/dx_open_llm"
"$build/dx_open_rt" --info
"$build/dx_open_rt" --caps
```

The native build enables CPU-specific instructions and vector reductions for host LLM math. Omit `DX_OPEN_NATIVE` for a portable CPU build. The runtime Makefile also builds both executables and `libdx_open_rt.a`.

## Selecting the driver path

The default probes for [execution ABI 3](../driver/README.md#execution-abi-3) after IDENTIFY. Stock drivers return `exec_abi=0` and use the v2 path. Use `--fast` to require the mapping and execution ioctls, `--v2` for the original two ioctls per graph, or `--split` for separate input and request submission. The runtime never replays a failed execution on another path.

The default spin budget is 250 µs per wait. Use `--spin-us 0` for interrupt sleep or choose up to 2,000 µs. Larger budgets can use more host CPU. `--no-batch` runs the LLM head serially. Both applications report the mapped byte count and pinned buffer count at startup. Large transfers use a result page and persistent host registrations when available. Ensure the process has enough locked memory for both buffers.

## Vision and edge models

Inspect the graph before preparing inputs. Each file holds a contiguous tensor in the reported graph shape and data type. Name the files <tensor>_<frame>.bin and start numbering at zero. FP32 tensors use little-endian floats. UINT8 PRE_IM2COL inputs use packed NHWC RGB bytes. The runtime adds the physical padding during DMA.

```sh
"$build/dx_open_rt" --inspect model.dxnn
"$build/dx_open_rt" --model model.dxnn --inputs inputs --outputs outputs --frames 5 --bench 100
```

The benchmark repeats frame zero. The timer includes packing, DMA, inference, and unpacking after ten warmups. It excludes file I/O and model loading. The firmware reports `device_ms` for NPU execution. --run and --bench also accept the original positional syntax.

The image example uses NumPy and Pillow. The [optional compiler script](../tools/compile_vision.py) exports pretrained TorchVision classifiers or raw Ultralytics YOLO11n heads and invokes DX-COM 2.5.1. Supply Imagenette 320 and COCO128/COCO8 as described in [model preparation](../tools/README.md). Normalization is part of these DXNN exports. Use the `labels.json` file from the classifier output directory for ImageNet names.

```sh
python3 examples/vision.py prepare imagenet sample.jpg inputs/images_0.bin
"$build/dx_open_rt" --model resnet50.dxnn --inputs inputs --outputs outputs
python3 examples/vision.py classify outputs/logits_0.bin labels.json

python3 examples/vision.py prepare yolo sample.jpg inputs/images_0.bin
"$build/dx_open_rt" --model yolo11n.dxnn --inputs inputs --outputs outputs
python3 examples/vision.py detect sample.jpg outputs/head8_0.bin outputs/head16_0.bin outputs/head32_0.bin
```

YOLO decoding applies distribution focal loss decoding and class-aware NMS on the host. Boxes are in original image pixels.

### openpilot replay

Use the Super Leicht 2 driver-monitoring or Springbock driving DXNN from the [openpilot model manifest](https://huggingface.co/Xylolabs/openpilot-DX-M1/blob/main/MANIFEST.json). The [replay example](../examples/openpilot.py) reads already-warped data and the tensors saved with the recording.

- Monitoring expects input_img as one flattened 1,382,400-element UINT8 camera tensor per frame and calib as three FP32 values per frame. The example normalizes and rearranges the image for img_s2d.
- Driving expects imgs as UINT8 [24,128,256] per frame, desire_hist as FP32 [33,8], feat_hist as FP32 [32,1,512], and traffic_convention and action_t as two FP32 values each. The example normalizes imgs and passes through the saved state.

```sh
python3 examples/openpilot.py prepare monitoring monitoring.npz inputs --frames 5
"$build/dx_open_rt" --model dmonitoring_model.dxnn --inputs inputs --outputs outputs --frames 5
python3 examples/openpilot.py decode monitoring outputs/outputs_0.bin

python3 examples/openpilot.py prepare driving driving.npz inputs --frames 5
"$build/dx_open_rt" --model driving_supercombo.dxnn --inputs inputs --outputs outputs --frames 5
python3 examples/openpilot.py decode driving outputs/outputs_0.bin
```

## LLM decoding

Use the balanced SmolLM2-135M-Instruct, Qwen3-0.6B, or LiquidAI/LFM3-1.7B DXNN graph pack. The C++ program accepts input token IDs and writes generated IDs, timings, and optional teacher-forced logits. The tokenizer example uses the model's tokenizer.json to accept text and print the completion.

```sh
"$build/dx_open_llm" --pack model/runtime --graphs model/build/baseline \
  --ids prompt.ids --max-new 16 --ctx 2048 --output results

"$build/dx_open_llm" --lfm3 --pack lfm3/pack --graphs lfm3/graphs \
  --ids prompt.ids --max-new 16 --ctx 1280 --output results

python3 examples/generate.py "$build/dx_open_llm" model/runtime model/build/baseline \
  --prompt 'The capital of France is' --output results
```

Pass --prompt-file with the model's chat template already rendered for chat. For token input, put space-separated token IDs on the first line. Pass --ids more than once to keep the graphs resident across prompts. --trace uses the FP32 reference continuation on the second line as teacher forcing and writes <prompt>.logits.f32 with one vocabulary row per input position (add --continuation-only to skip prefill logits). --temperature 0 selects greedy decoding. Set --temperature and --seed for sampled generation.

### LFM3-1.7B hybrid decoder

Download the precompiled 114-graph pack from [Xylolabs/LFM3-1.7B-DX-M1](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) (`huggingface-cli download Xylolabs/LFM3-1.7B-DX-M1 --local-dir lfm3`), then pass `--lfm3` for `LiquidAI/LFM3-1.7B` (24 hybrid layers: 13 gated width-7 short convolutions, 6 full-attention layers with 0.5 partial RoPE, and 5 sliding-window attention layers with window 256, sandwich RMSNorm, and a tied 128,000-token LM head). Use `--fp32 layers.f32` instead of `--graphs` for host FP32 parity runs, or `--plan` to print graph count and device residency bytes without opening `/dev/dxrt0`.

| File | Contents |
| --- | --- |
| layout.txt | `lfm3 1 <head_shards> <mlp_shards>` (for example `lfm3 1 18 1`) |
| embed.bf16 | Tied little-endian BF16 token embeddings in `[128000, 2048]` order |
| host.f32 | Per-layer sandwich norms, QK norms, depthwise conv kernels, final norm, and full/sliding RoPE inverse frequencies |
| scales.f32 | Per-graph SmoothQuant input and output channel scales in graph order |
| tokenizer.json | Tokenizer and `chat_template.jinja` copied from the upstream checkpoint |

When all vocabulary head shards share one input scaling vector, `--lfm3` executes the 18-shard LM head in one v3 `EXEC_BATCH` call across all three DX-M1 cores (falling back cleanly to serial execution with `--no-batch` or on the stock driver).

### SmolLM2 and Qwen3 runtime pack

| File | Contents |
| --- | --- |
| dims.txt | Layers, model width, FFN width, query heads, KV heads, head dimension, vocabulary size, vocabulary shard width, stored RoPE rows, Q/K RMSNorm flag, RMSNorm epsilon, EOS count, and EOS token IDs in that order |
| embed_head.f16 | Little-endian FP16 token embeddings in [vocabulary, model width] order |
| norms.f32 | Per-layer attention and FFN RMSNorm weights, then Q and K head norms when enabled, followed by final RMSNorm weights |
| qkv_scales.f32 | Three per-layer gains to undo after the fused QKV projection |
| balanced.f32 | Per-channel input and output gains for QKV, output projection, gate/up, and down projection in graph order |
| rotary.f32 | Cosine then sine for each stored RoPE position |
| tokenizer.json | Tokenizer used by the text example |

The graph directory contains lNN_qkv.dxnn, lNN_o.dxnn, lNN_mlp_in.dxnn, and lNN_mlp_out.dxnn for each layer, followed by headNN.dxnn vocabulary shards. All tensors in the two packs use FP32 graph I/O. The host reads each embedding row from a mapped file and computes rescaling, RMSNorm, RoPE, FP32 cached attention, SwiGLU, and sampling. The DX-M1 executes every dense projection and vocabulary shard. The decoder extends each pack's stored RoPE table from the checkpoint's RoPE base. Context defaults to 1024 and was exercised through cache position 1032 with --ctx 2048.

## C++ API and device I/O

Link `libdx_open_rt.a` or use `dx::open_rt` in CMake. Use `dx::Session` for multiple resident graphs. Call run with graph-order tensors or use `run_f32` for one FP32 input and output. The single-model `dx::Runtime` offers named tensor spans. Each run replaces the previous outputs.

The session reserves the activation arena once, checks all declared ranges against LPDDR capacity, and transfers each command/weight pair with `WRITE_MEM`. In v3 a mapped coherent window serves small activations. Use `run_shared_f32(first, count, input, output)` for consecutive independent graphs with identical physical input layouts. The call concatenates logical outputs in graph order. It falls back to serial execution for a single graph or when the group exceeds the available capacity. Use distinct input and output spans and one caller per session.

Qwen3 has 19 head graphs and SmolLM2 has six. Each layer already combines Q/K/V and gate/up. The timing CSV reports summed firmware time in `npu_ms`, elapsed graph execution in `runtime_ms`, elapsed head time in `head_ms`, and summed head firmware time in `head_npu_sum_ms`. Overlapping firmware times can exceed head wall time. To isolate serial overhead subtract the head from both totals before taking the difference.

To time one FP32 vector on a set of vocabulary projections, run the following from the checkout root. The example checks every output against serial execution outside the timer.

```sh
c++ -O3 -std=c++20 -Iruntime examples/bench_shared.cpp "$build/libdx_open_rt.a" -o "$build/bench_shared"
"$build/bench_shared" head_input.f32 model/build/baseline/head*.dxnn
```

On the legacy path the driver registers one host buffer per direction and exact transfer length. `WRITE_INPUT_DMA_CH0` writes input and submits, and `READ_OUTPUT_DMA_CH0` waits for the result and transfers it. --split selects `WRITE_MEM` plus `NPU_RUN_REQ` for submission. If DMA pinning reports an unsupported operation or hits resource limits, the driver maps those transfers individually.

The parser accepts DXNN v9 M1A 4K containers with one NPU partition, aligned FP32 tensors, or packed RGB inputs. It validates the header CRC, section bounds, and tensor extents. Command and weight binaries pass through unchanged. The Linux driver UAPI mirrors `dxrt_drv.h` from the open DEEPX driver.

The --dma-test command overwrites 4 MiB starting 64 MiB below the top of device memory and compares the roundtrip byte for byte.
