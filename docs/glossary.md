<!-- SPDX-License-Identifier: Apache-2.0 -->

# Glossary

| Term | Meaning in this stack |
| --- | --- |
| ABI 3, ABI 4 | Fast execution interface and its optional extension. Query their capabilities independently. [Device interface](device-interface.md#submission-paths) |
| Activation arena | Device DRAM reserved for inputs, outputs, and graph scratch within the output extent. [DXNN format](dxnn-format.md#file-layout) |
| Coherent window | Driver-allocated host mapping shared with DMA, with a results page followed by data. [DMA ownership](device-interface.md#memory-and-ownership) |
| Decode bank | Graphs resident for autoregressive steps. Some dense packs use a different prefill bank and load decode after the first prediction. [Prompt graph sets](vlm-and-prefill.md#prompt-graph-sets) |
| DXNN, DXPK | Compiled graph container and the separate `.dxpack` bundle container. [Formats](dxnn-format.md) and [bundle path](architecture.md#bundles-and-hybrid-graphs) |
| H2D, D2H, SG | Host-to-device DMA, device-to-host DMA, and scatter-gather. [Device memory](device-interface.md#memory-and-ownership) |
| `inf_time` | Firmware inference duration in microseconds. [Timing](execution-and-latency.md#what-the-traces-measure) |
| KV cache | Keys and values retained for causal attention. [Host state](llm-decode.md#dense-decoder) |
| KL | Kullback-Leibler divergence, scored here with the FP32 reference distribution as the first argument. [Accuracy method](vlm-and-prefill.md#accuracy-checks) |
| LM head | Projection from final hidden state to vocabulary logits, commonly sharded in contiguous ranges. [Vocabulary projection](llm-decode.md#vocabulary-projection) |
| NPU_ALL | Common scheduling pool (bound value zero). [Core scheduling](device-interface.md#core-scheduling-and-response-channels) |
| Outlier split | Move high-magnitude input-channel products to the host for selected projections. [Quantization](quantization.md#int8-input-and-outliers) |
| Prefill, TPOT, TTFT | Prompt execution, time per output token after the first, and time to first token. [Measurement definitions](performance.md) |
| RMAP | Compiled NPU command payload selected from the `.dxnn` file. [Container sections](dxnn-format.md#file-layout) |
| Registered buffer | Host range pinned and DMA-mapped for a specific direction and extent. [DMA ownership](device-interface.md#memory-and-ownership) |
| Response channel | Path used to report a device completion. Graph identity comes from request matching. [Core scheduling](device-interface.md#core-scheduling-and-response-channels) |
| Two-plane input | Coarse INT8 code and a second INT8 code for the residual. [Quantization](quantization.md#int8-input-and-outliers) |
| W2, W4, W6, W8 | Width of the stored weight values, in bits. [Weight layout](quantization.md#weight-and-scale-layout) |
