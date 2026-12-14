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

The [Linux driver patches](driver/README.md) add shared DMA buffers and batched execution. The runtime selects the v2 path automatically on the stock driver. Measurements used the same DXNN graphs on one PCIe Gen3 ×4 M.2 card running firmware 2.7.6 and Linux 7.0.0-48-generic. DX-RT 3.5.0 and v2 ran on driver 2.7.0. V3 ran on the patched pair.

| Model | Graphs | DX-RT ms/token | V2 ms/token | V3 ms/token | V3 tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 126 | 27.826 | 18.181 | 15.701 | 63.69 |
| Qwen3-0.6B | 131 | 42.535 | 31.235 | 27.503 | 36.36 |

Timing covers greedy decode after the first prediction, with 44 measured SmolLM2 steps and 36 Qwen3 steps. The three runtimes generated identical token IDs on nine prompts. All 25,623,040 teacher-forced logits matched byte for byte. Qwen3 answered “대한민국의 수도는 서울입니다.” Both decoders reached position 1,032 with a 2,048-token cache.

| Model | DX-RT ms | V2 ms | V3 ms | V3 FPS | Replay frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 2.405 | 2.248 | 2.155 | 464.04 | 40 |
| MobileNetV2 | 1.013 | 0.950 | 0.810 | 1234.32 | 40 |
| YOLO11n | 13.561 | 11.646 | 10.413 | 96.03 | 5 |
| Springbock driving | 12.582 | 12.000 | 10.456 | 95.64 | 30 |
| Super Leicht 2 driver monitoring | 12.571 | 10.311 | 10.157 | 98.46 | 30 |

Vision timings include packing, transfers, execution and unpacking for one stream. Each run repeated frame zero 100 times after ten warmups. The DX-RT measurements include the Python binding. The open runtimes used C++. All 145 replay frames produced byte-identical FP32 outputs. The vendor runtime also reproduced the same outputs and LLM continuations with the patched modules.

## Weight packing

Two DX-COM 2.5.1 builds of a 576 × 576 pointwise convolution had identical 3,840-byte register maps. Each weight blob stored a 4,608-byte prefix followed by signed INT8 weights in groups of 64 output channels. Within a group, bytes for all 64 outputs are consecutive for each input channel. Repacking the second matrix into the first container reproduced the output of the second build on four DX-M1 inputs. [Reproduce the probe](tools/probe_weights.py).

## Linux Thunderbolt and USB4

The [driver patch and setup guide](thunderbolt-linux/README.md) cover Thunderbolt 3/4 and USB4 M.2 enclosures. The patched modules built on Linux 7.0.0-48-generic. Physical enclosure hotplug testing is pending.

## License

The runtime and examples use [MIT](LICENSE). The Linux driver patches and files under `driver/` use GPL-2.0-only. See [NOTICE](NOTICE).
