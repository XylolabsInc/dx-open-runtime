<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>dxm1-open-runtime</h1>

</div>

Run DXNN v9 models on DEEPX DX-M1 without `libdxrt.so` using the C++20 runtime, with a Linux driver patch for Thunderbolt and USB4 M.2 enclosures.

[openpilot DXNN weights](https://huggingface.co/Xylolabs/openpilot-DX-M1) · [dxm1-openpilot](https://github.com/XylolabsInc/dxm1-openpilot) · [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks)

The [model manifest](https://huggingface.co/Xylolabs/openpilot-DX-M1/blob/main/MANIFEST.json) lists each upstream revision and binary checksum.

| Task | Model Codename |
| --- | --- |
| Driving | Springbock, Crumbly Cheddar, Smoked Cheddar, Fairy Tale, Light-speed 2, Flip Flop, MD v3, Mountain Dew, Cinque v3 |
| Driver monitoring | Super Leicht 2, Super Leicht, Le Mans GT3 |

## DX-M1 results

Single-stream inference on DX-M1 silicon with 10 warmups and 100 timed iterations for the open runtime. The driving latency measurements use MinMax-300 for the open runtime and IQR-300 for the published DX-RT baseline.

| Model | Parameters | FP32 `max_abs_diff` | Open runtime (ms) | Open runtime (FPS) | DX-RT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Super Leicht 2 (`dmonitoring_model`) | 3.62M | `0.000000` across 16,590 values | 10.783 | 92.74 | 12.013 |
| Springbock (`driving_supercombo`) | 34.30M | `0.000000` across 77,400 values | 11.120 | 89.93 | 11.674 |

Both models matched their DX-RT reference outputs byte for byte across 93,990 FP32 values.

| DMA roundtrip | Host to device (GB/s) | Device to host (GB/s) |
| --- | ---: | ---: |
| 4 MiB, byte-for-byte match | 2.88 | 3.09 |

`ldd` reports zero `libdxrt` dependencies. See the [runtime build and usage guide](runtime/README.md).

## Linux Thunderbolt and USB4

The Thunderbolt 3/4 and USB4 M.2 package includes P0/P1 hotplug and D3cold fixes, ASPM settings, and guidance for keeping IOMMU DMA protection enabled. The patched modules built on Linux `7.0.0-48-generic`. Physical enclosure hotplug testing is pending.

Follow the [driver prerequisites](thunderbolt-linux/README.md) and set `ENCLOSURE_UUID` to the UUID from `boltctl list`. Reboot with the enclosure attached after setup, then run the last command from the same directory.

```sh
git clone https://github.com/XylolabsInc/dxm1-open-runtime.git && cd dxm1-open-runtime/thunderbolt-linux
sudo ./setup-thunderbolt-linux.sh --enroll "$ENCLOSURE_UUID"
./verify-thunderbolt-hotplug.sh --watch 90
```

## License

The runtime and scripts use [MIT](LICENSE). The driver patch uses GPL-2.0-only. See [NOTICE](NOTICE).
