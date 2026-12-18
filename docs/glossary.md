<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Glossary

| Term | Meaning in this stack |
| --- | --- |
| ABI 3, ABI 4 | Fast execution ioctl interface and optional extension ([device-interface.md](device-interface.md#submission-paths)) |
| Activation arena | Device DRAM reserved for inputs, outputs, and scratch within output extent ([dxnn-format.md](dxnn-format.md#file-layout)) |
| Coherent window | Shared host DMA mapping: results page followed by data ([device-interface.md](device-interface.md#memory-and-ownership)) |
| Decode bank | Resident autoregressive graphs; large dense packs swap from a separate prefill bank ([vlm-and-prefill.md](vlm-and-prefill.md#prompt-graph-sets)) |
| DXNN, DXPK | Compiled graph container and `.dxpack` bundle container ([dxnn-format.md](dxnn-format.md), [architecture.md](architecture.md#bundles-and-hybrid-graphs)) |
| H2D, D2H, SG | Host-to-device DMA, device-to-host DMA, scatter-gather ([device-interface.md](device-interface.md#memory-and-ownership)) |
| `inf_time` | Firmware inference duration in microseconds ([execution-and-latency.md](execution-and-latency.md#what-the-traces-measure)) |
| KV cache | Head-major FP32 keys and values for causal attention ([llm-decode.md](llm-decode.md#dense-decoder)) |
| KL | `KL(FP32_ref \|\| device)` logit divergence ([vlm-and-prefill.md](vlm-and-prefill.md#accuracy-checks)) |
| LM head | Final projection to vocabulary logits, commonly sharded ([llm-decode.md](llm-decode.md#vocabulary-projection)) |
| NPU_ALL | Common scheduling pool (bound value 0) ([device-interface.md](device-interface.md#core-scheduling-and-response-channels)) |
| Outlier split | Move high-magnitude input channels to host BF16/FP32 ([quantization.md](quantization.md#int8-input-and-outliers)) |
| Prefill, TPOT, TTFT | Prompt pass, time per output token after the first, time to first token ([performance.md](performance.md)) |
| RMAP | Compiled NPU command payload in `.dxnn` ([dxnn-format.md](dxnn-format.md#file-layout)) |
| Registered buffer | Pinned, DMA-mapped host range for exact direction and extent ([device-interface.md](device-interface.md#memory-and-ownership)) |
| Response channel | Completion delivery path; graph identity comes from request matching ([device-interface.md](device-interface.md#core-scheduling-and-response-channels)) |
| Two-plane input | Coarse INT8 code plus scaled residual INT8 code ([quantization.md](quantization.md#int8-input-and-outliers)) |
| W2, W4, W6, W8 | Stored weight width in bits ([quantization.md](quantization.md#weight-and-scale-layout)) |
