<!-- SPDX-License-Identifier: Apache-2.0 -->

# Glossary

| Term | Meaning in this stack |
| --- | --- |
| ABI 3, ABI 4 | Fast execution interface and its optional extension. Query their capabilities independently. [Device interface](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md) |
| Activation arena | Device DRAM reserved for inputs, outputs, and graph scratch within the output extent. [DXNN format](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/dxnn-format.md) |
| Coherent window | Driver-allocated host mapping shared with DMA, with a results page followed by data. [DMA ownership](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md) |
| Decode bank | Graphs resident for autoregressive steps. Some dense packs use a different prefill bank and load decode after the first prediction. [Prompt graph sets](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/vlm-and-prefill.md) |
| DXNN, DXPK | Compiled graph container and the separate `.dxpack` bundle container. [Formats](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/dxnn-format.md) and [bundle path](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/architecture.md) |
| H2D, D2H, SG | Host-to-device DMA, device-to-host DMA, and scatter-gather. [Device memory](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md) |
| `inf_time` | Firmware inference duration in microseconds. Timing |
| KV cache | Keys and values retained for causal attention. [Host state](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/llm-decode.md) |
| KL | Kullback-Leibler divergence, scored here with the FP32 reference distribution as the first argument. [Accuracy method](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/vlm-and-prefill.md) |
| LM head | Projection from final hidden state to vocabulary logits, commonly sharded in contiguous ranges. [Vocabulary projection](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/llm-decode.md) |
| NPU_ALL | Common scheduling pool (bound value zero). [Core scheduling](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md) |
| Outlier split | Move high-magnitude input-channel products to the host for selected projections. [Quantization](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/quantization.md) |
| Prefill, TPOT, TTFT | Prompt execution, time per output token after the first, and time to first token. [Measurement definitions](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/performance.md) |
| RMAP | Compiled NPU command payload selected from the `.dxnn` file. [Container sections](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/dxnn-format.md) |
| Registered buffer | Host range pinned and DMA-mapped for a specific direction and extent. [DMA ownership](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md) |
| Response channel | Path used to report a device completion. Graph identity comes from request matching. [Core scheduling](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/device-interface.md) |
| Two-plane input | Coarse INT8 code and a second INT8 code for the residual. [Quantization](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/quantization.md) |
| W2, W4, W6, W8 | Width of the stored weight values, in bits. [Weight layout](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/quantization.md) |
