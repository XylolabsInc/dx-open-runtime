<!-- SPDX-License-Identifier: MIT
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/xylolabs-lockup.svg">
  <img alt="Xylolabs" src="assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>dxm1-open-runtime</h1>

</div>

Run DXNN v9 models on DEEPX DX-M1 through /dev/dxrt0. The C++20 runtime supports resident LLM decoding, vision inference, and openpilot model replay with zero libdxrt.so linkage.

[Build and usage](runtime/README.md) · [LFM3-1.7B weights](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) · [openpilot weights](https://huggingface.co/Xylolabs/openpilot-DX-M1) · [dxm1-openpilot](https://github.com/XylolabsInc/dxm1-openpilot) · [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks)

## DX-M1 results

The [Linux driver](driver/README.md) (`dxm1-open 3.0.0`) adds shared DMA mappings, synchronous execution (`EXEC_SYNC`), and 3-core batched execution (`EXEC_BATCH`). Measurements used the same DXNN graphs on PCIe Gen3 ×4 M.2 cards running firmware 2.7.6 and Linux 7.0.0-48-generic. Vendor DX-RT (3.5.1 for LFM3; 3.5.0 for earlier SmolLM2, Qwen3, and vision baselines) ran on stock driver 2.7.0; `dxm1-open-runtime` ran on `dxm1-open 3.0.0`.

| Model | Graphs | Vendor DX-RT ms/token | Open runtime ms/token | Open runtime tokens/s | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 126 | 27.826 | 15.701 | 63.69 | 1.77× |
| Qwen3-0.6B | 131 | 42.535 | 27.503 | 36.36 | 1.55× |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) | 114 | 80.341 | 56.324 | 17.75 | 1.43× |

Timing covers greedy decode after the first prediction, with 44 measured SmolLM2 steps, 36 Qwen3 steps, and 106 LFM3 steps across eight English, Korean, math, and code prompts. Both stacks produced identical token IDs on all prompts. All 25,623,040 SmolLM2/Qwen3 logits and all 38,656,000 LFM3 teacher-forced logits matched byte for byte across stacks. On LFM3-1.7B the resident pack uses 1,739,259,904 bytes of device LPDDR5, reaches 0.996870 mean cosine similarity against PyTorch FP32 (278 of 302 top-1 matches), and reaches 0.997446 mean cosine at context length 1,075 with sliding-window attention and short-convolution state active. Qwen3 answered “대한민국의 수도는 서울입니다.” and LFM3 answered “대한민국의 수도는 **서울**입니다.” Both SmolLM2 and Qwen3 reached position 1,032 with a 2,048-token cache.

| Model | Vendor DX-RT ms | Open runtime ms | Open runtime FPS | Speedup | Replay frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 2.405 | 2.155 | 464.04 | 1.12× | 40 |
| MobileNetV2 | 1.013 | 0.810 | 1234.32 | 1.25× | 40 |
| YOLO11n | 13.561 | 10.413 | 96.03 | 1.30× | 5 |
| Springbock driving | 12.582 | 10.456 | 95.64 | 1.20× | 30 |
| Super Leicht 2 driver monitoring | 12.571 | 10.157 | 98.46 | 1.24× | 30 |

Vision timings include packing, transfers, execution and unpacking for one stream. Each run repeated frame zero 100 times after ten warmups. The vendor DX-RT measurements include the Python binding. The open runtime used C++. All 145 replay frames produced byte-identical FP32 outputs. The vendor runtime also reproduced the same outputs and LLM continuations with the `dxm1-open` modules.

## LFM3-1.7B quickstart

Download the compiled 114-graph DXNN v9 package from [Xylolabs/LFM3-1.7B-DX-M1](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1), build the runtime, and run decode:

```sh
huggingface-cli download Xylolabs/LFM3-1.7B-DX-M1 --local-dir lfm3-dxm1
cmake -S runtime -B /tmp/dxm1-build -DCMAKE_BUILD_TYPE=Release -DDX_OPEN_NATIVE=ON
cmake --build /tmp/dxm1-build --parallel
/tmp/dxm1-build/dx_open_llm --lfm3 --plan --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs
/tmp/dxm1-build/dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --output results
```

`lfm3-dxm1/pack/` bundles `tokenizer.json`, `chat_template.jinja`, and the host runtime files from `LiquidAI/LFM3-1.7B`. See [runtime/README.md](runtime/README.md#lfm3-17b-hybrid-decoder) for flag details and [tools/README.md](tools/README.md#lfm3-17b-preparation-and-compilation) to recompile from source weights.

## Weight packing

Two DX-COM 2.5.1 builds of a 576 × 576 pointwise convolution had identical 3,840-byte register maps. Each weight blob stored a 4,608-byte prefix followed by signed INT8 weights in groups of 64 output channels. Within a group, bytes for all 64 outputs are consecutive for each input channel. Repacking the second matrix into the first container reproduced the output of the second build on four DX-M1 inputs. [Reproduce the probe](tools/probe_weights.py).

## Linux Thunderbolt and USB4

The [driver patch and setup guide](thunderbolt-linux/README.md) cover Thunderbolt 3/4 and USB4 M.2 enclosures. The patched modules built on Linux 7.0.0-48-generic. Physical enclosure hotplug testing is pending.

## License

The runtime and examples use [MIT](LICENSE). The Linux driver patches and files under `driver/` use GPL-2.0-only. See [NOTICE](NOTICE).
