<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.) -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">dx-open-runtime</h1>

<p align="center"><b>Run DXNN models on DEEPX NPUs without the vendor runtime</b></p>

<p align="center">
  <img alt="DX-M1: supported" src="https://img.shields.io/badge/DX--M1-supported-41B9B9">
  <img alt="libdxrt: not required" src="https://img.shields.io/badge/libdxrt-not%20required-41B9B9">
  <img alt="Rust runtime: in progress" src="https://img.shields.io/badge/Rust%20runtime-in%20progress-lightgrey">
  <br>
  <img alt="DEEPX DX-M1" src="https://img.shields.io/badge/DEEPX-DX--M1-0B4F9C">
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&amp;logoColor=white">
  <a href="https://github.com/XylolabsInc/dx-open-driver"><img alt="Linux driver dxm1-open 3.2.2" src="https://img.shields.io/badge/Linux%20driver-dxm1--open%203.2.2-FCC624?logo=linux&amp;logoColor=black"></a>
  <a href="https://github.com/XylolabsInc/dx-open-driver/tree/main/thunderbolt-linux"><img alt="Thunderbolt / USB4" src="https://img.shields.io/badge/Thunderbolt-USB4-555555"></a>
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

Open-source C++20 runtime for running DXNN v9 models on DEEPX NPUs over `/dev/dxrt0`, with no `libdxrt.so` dependency. Today it runs on DEEPX DX-M1 with the `dxm1-open 3.2.2` Linux driver from [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver).

## Performance

These results predate 3.2. The benchmarks ran on DX-M1 M.2 PCIe Gen3 x4 (3.92 GiB LPDDR5, firmware 2.7.6, Linux 7.0.0-48-generic). Outputs match vendor DX-RT bit for bit (`max_abs_diff = 0`).

| LLM (greedy decode) | Graphs | Vendor DX-RT (tokens/s) | Open runtime (tokens/s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 126 | 35.94 | 63.69 | 1.77× |
| Qwen3-0.6B | 131 | 23.51 | 36.36 | 1.55× |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1) | 114 | 12.45 | 17.75 | 1.43× |

| Vision / openpilot (1 stream) | Vendor DX-RT | Open runtime | Speedup |
| --- | ---: | ---: | ---: |
| ResNet-50 | 415.7 FPS | 464.0 FPS | 1.12× |
| MobileNetV2 | 987.0 FPS | 1,234.3 FPS | 1.25× |
| YOLO11n | 73.7 FPS | 96.0 FPS | 1.30× |
| Springbock driving | 79.5 FPS | 95.6 FPS | 1.20× |
| Super Leicht 2 monitoring | 79.6 FPS | 98.5 FPS | 1.24× |

Full receipts and FP32 accuracy (`LFM3-1.7B`: `0.9969` cosine, `92.05%` top-1) are in [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md) and [LFM3-1.7B-DX-M1](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1/blob/main/BENCHMARKS.md).

## Quickstart

Install the DKMS driver (`dxm1-open 3.2.2`) from [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver):

```sh
git clone https://github.com/XylolabsInc/dx-open-driver.git
sudo env DX_SOURCE=/path/to/dx_rt_npu_linux_driver bash dx-open-driver/driver/install.sh
```

Build the runtime and run [LFM3-1.7B](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1):

```sh
huggingface-cli download Xylolabs/LFM3-1.7B-DX-M1 --local-dir lfm3-dxm1
cmake -S runtime -B /tmp/dx-build -DCMAKE_BUILD_TYPE=Release -DDX_OPEN_NATIVE=ON
cmake --build /tmp/dx-build --parallel
/tmp/dx-build/dx_open_rt --caps
/tmp/dx-build/dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --output results
```

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
