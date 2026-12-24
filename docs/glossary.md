<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Glossary

| Term | Meaning |
| --- | --- |
| ABI 3, ABI 4 | Fast execution interface of the driver and its extension ([submission paths](device-interface.md#submission-paths)) |
| Activation arena | Device memory for the inputs, outputs and scratch data of the graphs |
| Bank swap | Loading the decode graphs after the prompt graphs when both don't fit on the card |
| Coherent window | Host memory shared with the card for results, inputs and outputs ([memory](device-interface.md#memory)) |
| DXNN, `.dxpack` | Compiled graph file ([format](dxnn-format.md)) and bundle of graphs ([bundles](architecture.md#bundles)) |
| H2D, D2H | Transfers from host to device and back |
| KL | Divergence of the card's token probabilities from the FP32 reference; 0 is identical ([accuracy checks](vlm-and-prefill.md#accuracy-checks)) |
| LM head | Last projection, from the hidden state to vocabulary logits; usually split into shards |
| `NPU_ALL` | Schedule in which any NPU core takes the next graph |
| Outliers | Very large input channels that the host computes ([outliers](quantization.md#int8-input-and-outliers)) |
| Prefill | Pass over the prompt in chunks of rows |
| Registered buffer | Pinned host buffer for transfers larger than the coherent window |
| TTFT, TPOT | Time to the first token, and time per later token |
| Two-plane input | An INT8 input and a second one with its scaled rounding error |
| W2, W4, W6, W8 | Weight width in bits |
