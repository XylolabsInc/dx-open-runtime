<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Glossary

| Term | Meaning in this stack |
| --- | --- |
| ABI 3, ABI 4 | Fast execution ioctl interface and optional extension ([device-interface.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md)) |
| Activation arena | Device DRAM reserved for inputs, outputs, and scratch within output extent ([dxnn-format.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/dxnn-format.md)) |
| Coherent window | Shared host DMA mapping: results page followed by data ([device-interface.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md)) |
| Decode bank | Resident autoregressive graphs; large dense packs swap from a separate prefill bank ([vlm-and-prefill.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/vlm-and-prefill.md)) |
| DXNN, DXPK | Compiled graph container and `.dxpack` bundle container ([dxnn-format.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/dxnn-format.md), [architecture.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/architecture.md)) |
| H2D, D2H, SG | Host-to-device DMA, device-to-host DMA, scatter-gather ([device-interface.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md)) |
| `inf_time` | Firmware inference duration in microseconds (execution-and-latency.md) |
| KV cache | Head-major FP32 keys and values for causal attention ([llm-decode.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/llm-decode.md)) |
| KL | `KL(FP32_ref \|\| device)` logit divergence ([vlm-and-prefill.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/vlm-and-prefill.md)) |
| LM head | Final projection to vocabulary logits, commonly sharded ([llm-decode.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/llm-decode.md)) |
| NPU_ALL | Common scheduling pool (bound value 0) ([device-interface.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md)) |
| Outlier split | Move high-magnitude input channels to host BF16/FP32 ([quantization.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/quantization.md)) |
| Prefill, TPOT, TTFT | Prompt pass, time per output token after the first, time to first token ([performance.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/performance.md)) |
| RMAP | Compiled NPU command payload in `.dxnn` ([dxnn-format.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/dxnn-format.md)) |
| Registered buffer | Pinned, DMA-mapped host range for exact direction and extent ([device-interface.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md)) |
| Response channel | Completion delivery path; graph identity comes from request matching ([device-interface.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md)) |
| Two-plane input | Coarse INT8 code plus scaled residual INT8 code ([quantization.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/quantization.md)) |
| W2, W4, W6, W8 | Stored weight width in bits ([quantization.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/quantization.md)) |
