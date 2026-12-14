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

[Build and usage](runtime/README.md) · [openpilot weights](https://huggingface.co/Xylolabs/openpilot-DX-M1) · [dxm1-openpilot](https://github.com/XylolabsInc/dxm1-openpilot) · [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks)

## DX-M1 results

Measurements used DX-M1 M.2 modules with Linux driver 2.7.0 and firmware 2.7.6. DX-RT 3.5.0 used the same DXNN files and inputs on each respective device.

| LLM | Resident NPU graphs | Open runtime (ms/token) | Open runtime (tokens/s) | DX-RT (ms/token) | DX-RT (tokens/s) | FP32 cosine | FP32 top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 126 | 18.433 | 54.25 | 22.198 | 45.05 | 0.995979 | 46/49 |
| Qwen3-0.6B | 131 | 31.820 | 31.43 | 37.151 | 26.92 | 0.988235 | 40/41 |

Greedy decode timing excludes model loading, prompt prefill, and the first prediction. Both runtimes generated the same tokens on all nine prompts. Teacher-forced logit vectors matched DX-RT byte for byte. Qwen3 generated “대한민국의 수도는 서울입니다.” Both models decoded after a 1,030-token prompt with a 2,048-token cache.

| Model | NPU / CPU partitions | Maximum difference from DX-RT | Open runtime (ms) | Open runtime (FPS) | DX-RT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 1 / 0 | 0.000000 | 2.258 | 442.85 | 2.287 |
| MobileNetV2 | 1 / 0 | 0.000000 | 0.970 | 1031.04 | 0.939 |
| YOLO11n | 1 / 0 | 0.000000 | 12.144 | 82.34 | 13.231 |
| Super Leicht 2 driver monitoring | 1 / 0 | 0.000000 | 10.827 | 92.36 | 13.495 |
| Springbock driving | 1 / 0 | 0.000000 | 12.146 | 82.33 | 13.077 |

Vision timing uses one stream, ten warmups, and 100 iterations of the same input. It includes tensor packing, transfers, firmware execution, and unpacking. The open runtime and DX-RT returned byte-identical outputs on 145 images or recorded frames.

## Weight packing

Two DX-COM 2.5.1 builds of a 576 × 576 pointwise convolution had identical 3,840-byte register maps. Each weight blob stored a 4,608-byte prefix followed by signed INT8 weights in groups of 64 output channels. Within a group, bytes for all 64 outputs are consecutive for each input channel. Repacking the second matrix into the first container reproduced the output of the second build on four DX-M1 inputs. [Reproduce the probe](tools/probe_weights.py).

## Linux Thunderbolt and USB4

The [driver patch and setup guide](thunderbolt-linux/README.md) cover Thunderbolt 3/4 and USB4 M.2 enclosures. The patched modules built on Linux 7.0.0-48-generic. Physical enclosure hotplug testing is pending.

## License

The runtime, examples, and setup scripts use [MIT](LICENSE). The Linux driver patch uses GPL-2.0-only. See [NOTICE](NOTICE).
