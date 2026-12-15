<!-- SPDX-License-Identifier: Apache-2.0 -->

# Quantization and packed projections

## Weight and scale layout

The compiled graph's weight width and the activation representation are separate. DX-M1 executed signed W2, W4, W6 and W8 tiles with INT8 activation codes in our silicon experiments. We established the packing by comparing graphs made from our own inputs and weights, and by comparing packed output with the same integer weights stored as INT8. The runtime uploads both forms as opaque byte sections. [Runtime loader](../runtime/crates/dx-rt/src/session.rs) and [open compiler format notes](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md)

For the measured full-width linear tiles the weight section has FP32 output-scale and bias arrays followed by tiled integer data. Each group has 64 output channels, with one row per input channel. For width `w`, each row packs consecutive signed two's-complement lanes, least-significant bits first. A full row occupies `8 * w` bytes. The compiled command data gives the tile's fetch extent and the scale and bias locations. [Format and origin notes](https://github.com/XylolabsInc/dx-open-compiler/blob/main/ORIGINS.md) and [DXNN parser](../runtime/crates/dxnn/src/lib.rs)

The runtime also reads per-projection host scales from pack files. In the ordinary scaled path it multiplies an input by per-channel scales, divides by an absolute-maximum gain for that row, and restores scale and gain after the graph. VLM scaled body records have an input block and an output block. Fused decode FFNs and `raw.txt` graphs take the norm output directly, with the input scale folded into the norm by the pack. Fused 128-row prompt FFNs have an input scale block for host two-plane encoding and return real output values. Dense packs use `balanced.f32` and `head_scale.f32`, with `balanced_prefill.f32` for a different prompt calibration. LFM3 uses `scales.f32` and optionally `prefill_scales.f32`. Keep each scale file with the projection set that produced it. [Dense scaling](../runtime/crates/dx-llm/src/dense.rs), [LFM3 scaling](../runtime/crates/dx-llm/src/lfm3.rs), and [VLM record handling](../runtime/crates/dx-llm/src/vlm/mod.rs)

## INT8 input and outliers

Some prompt graphs accept `FORMATTED` INT8 input directly. `device_input_q` reproduces the fixed input grid observed on silicon, including the offset at zero. The host uses scalar, AVX2 or NEON encoders. For the two-plane path the pack supplies a static inverse step `inv_x` and residual multiplier `k`. The encoder forms a coarse code from the scaled input and a second code from the scaled remainder. The result is clamped to the INT8 range per plane. The FP24 product is rounded once, ties to even. The two-plane prompt codec stores both planes inside each 64-channel block, with the coarse rows followed by the residual rows. The graph combines the planes with its calibration. [Input code and self-tests](../runtime/crates/dx-llm/src/quant.rs) and [VLM block packing](../runtime/crates/dx-llm/src/vlm/project.rs)

For a down projection with large input spikes, the split path ranks channels by `abs(x * scale)` per token. It zeros the selected channels before taking the NPU input gain, then adds their products from BF16 weight columns in host FP32. Dense packs describe the split with `outlier_k.txt` and `down_wt.bf16`. For VLM the `--outliers` flag loads `outliers.txt` and `outliers_wt.bf16`, with a matching scaled prefill twin also eligible to use those columns. A full fused FFN needs its own calibration and static grids because the intermediate activation stays inside the graph. [Dense outlier path](../runtime/crates/dx-llm/src/dense.rs) and [VLM outlier path](../runtime/crates/dx-llm/src/vlm/mod.rs)

In Qwen3-VL-2B, eight host outlier inputs per split down projection preserve resolution for the rest of the row. In the silicon ablation, fusing just layer 27 increased every-row chat KL from 0.0789 to 0.1502. In the released pack with 15 fused layers, every-row chat KL was 0.1683 against 0.1312 for Q4_K_M. The large chat-template activations sometimes clipped the static down-input grid. The released 16-row prompt graphs kept ordinary scaled projections, yielding continuation chat KL of 0.0325 against 0.0875 for Q4_K_M on those rows, and 30/33 correct greedy answers with prefill. Measure a candidate on both row sets before fusing a sensitive layer. [Accuracy method](vlm-and-prefill.md#accuracy-checks)

## Packed weight measurements

On DX-M1, the LFM3 `gate_up` and `down` packed outputs matched byte for byte against INT8 storage of the same integer weights. The wider packed validation compared 114 LFM3 graphs using W4 or W6 and 40 GPTQ W6 attention and head graphs. Those experiments isolate the storage format. Comparing requantized weights requires a separate accuracy test.

The silicon projection study measured one-core firmware time and concurrent three-core graph throughput for the same LFM3 shapes. Use the column units to distinguish latency from throughput. [Bandwidth interpretation](execution-and-latency.md#multiplier-and-dram-limits)

| LFM3 graph or metric | W8 | W6 | W4 | W2 |
| --- | ---: | ---: | ---: | ---: |
| `gate_up` firmware time (µs) | 756 | 614 | 600 | 543 |
| `down` firmware time (µs) | 489 | 416 | 409 | 381 |
| `gate_up` throughput (graphs/s) | 1,368 | 1,819 | 2,668 | 3,858 |
| `down` throughput (graphs/s) | 2,705 | 3,520 | 4,890 | 6,615 |

The LFM3 quantization emulator used GPTQ per output channel, INT8 activations, two-plane FFNs, and chat calibration to compare weight widths. Its WikiText/chat KL was 0.016/0.0075 for W8, 0.046/0.040 for W6, and 0.308/0.314 for W4 everywhere. A 5.22-bit mix scored 0.080/0.081, with 41% of weights at W4. These are emulator measurements. The released W6 pack was separately measured on silicon. [Released accuracy and timing](vlm-and-prefill.md#accuracy-checks)

To reproduce a format comparison, compile a graph with known quantized weights, validate the artifact with the open compiler, and compare packed and INT8-storage copies of the same values on a known-good device. Use the open compiler's `pack` command to keep tile offsets and lengths consistent. In our public DX-COM 2.5.1 output tests, `wbit=4` reduced the quantization levels while the emitted weights still occupied eight bits each. Treat a bit-count setting as a storage result only after inspecting the artifact. [Open compiler commands](https://github.com/XylolabsInc/dx-open-compiler) and [runtime weight-layout probe](../tools/README.md#weight-layout-probe)
