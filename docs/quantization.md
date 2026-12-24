<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Quantization and packed projections

## Weights and scales

A graph can hold its weights with 8, 6, 4 or 2 bits (W8, W6, W4, W2), also mixed; activations are INT8. `dxcc pack` writes the packed widths, and the runtime runs such a graph like any other ([weight layout](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md#3a-packed-weights)). Fewer bits give smaller files and faster decoding, at a cost in accuracy. For LFM3-1.7B with GPTQ weights in the simulator:

| Weights | KL, WikiText | KL, chat |
| --- | ---: | ---: |
| W8 | 0.016 | 0.0075 |
| W6 | 0.046 | 0.040 |
| W6 and W4 mixed, 5.22 bits on average | 0.080 | 0.081 |
| W4 | 0.308 | 0.314 |

Each graph belongs to its scale tables: `balanced.f32`, `balanced_prefill.f32`, `head_scale.f32`, `scales.f32` or `prefill_scales.f32`. Replace them together. The host multiplies an input row by its channel scales, divides it by its largest absolute value and undoes both on the output. Fused decode FFNs and the graphs in `raw.txt` take the normalized state directly.

## INT8 input and outliers

An FP32 graph input is converted to INT8 on the card. A graph with a `FORMATTED` input takes INT8 codes from the host instead. Two-plane graphs take a coarse INT8 plane and a second plane with the scaled rounding error, which keeps more of the input's precision.

A few very large input channels can take up the INT8 range of a down projection. For split down projections the host handles them: it zeroes the `k` largest channels of each token in the input and adds their share in FP32 with BF16 weight columns. Dense packs use `outlier_k.txt` and `down_wt.bf16`, VLM packs `--outliers` with `outliers.txt` and `outliers_wt.bf16`. Fused FFNs cannot do this, so keep layers with such spikes split. Fusing layer 27 of Qwen3-VL-2B alone raised the chat KL from 0.079 to 0.150.

## Mixed widths and quantization metadata

Before a load path opens the device, [`dx_pack::quant`](../runtime/crates/dx-pack/src/quant.rs) reads the width of every weight tile and compares it with the metadata. A mismatch stops the load with an error that names the file, the command, the PE and both widths. Files without metadata load without this comparison.

| Load path | Compares with |
| --- | --- |
| `dx_open_llm`, `dx_open_vlm`, `dx_open_tts`, `dx_open_vla`; C `dx_llm_*`; Python `Llm` | `xylo_ext` of every graph, then the pack's `quant.json` |
| Standalone encoders, `dx_open_rt`, `dx_open_pack run`; C `dx_session_open` and `dx_runtime_open`; Python `Session` and `Runtime` | `xylo_ext` of every graph |

Words of a 240-word command that the check reads:

| Field | PE0 | PE1 |
| --- | ---: | ---: |
| Weight fetch present if `0x4001` | 130 | 215 |
| Fetch length, twice, in 64-byte units; 0 means no fetch | 131 | 216 |
| Width in bits (bits 7:3): 8, 7, 6, 5, 4 or 2 | 125 | 210 |
| Output channels (low half) | 94 | 179 |
| Input rows (high half) | 99 | 184 |

Any other width is an error, and so is a packed width on a fetch that is not a weight tile. INT8 fetches of other data, such as RMSNorm weights, are not compared.

The `quant` section of a graph's `xylo_ext` ([`schema.rs`](../runtime/crates/dx-pack/src/schema.rs)) has these fields, all optional. On a graph without weight tiles it must not name a width.

| Field | Check |
| --- | --- |
| `blocks[].cmd_range` `[a, b]` | tiles of commands `a` to `b` (inclusive) have the block's `weight_bits` |
| `blocks[].tile_indices` | tiles at these positions, in command order with PE0 before PE1, have `weight_bits` |
| block with neither | every tile has `weight_bits` |
| `default_bits` | every tile outside the blocks has this width |
| `imatrix` | `sha256` is 64 lowercase hex digits and `format` is `gguf` or `dat`; `datasets`, `chunk_count`, `chunk_size` and `entries` are only reported |
| `method`, `calibration` | free text, only reported |

`quant.json` in the `--pack` directory gives the width of each projection group. The compiler's `tools/llm/qwen3_plus.py` writes it:

```json
{
  "version": 1,
  "method": "plus",
  "bits": {"l00_qkv": 6, "l00_o": 8, "l00_mlp_in": 4, "l00_mlp_out": 6, "head": 6},
  "imatrix": {"sha256": "<64 hex digits>", "format": "gguf", "datasets": ["<file>"], "chunk_count": 100, "chunk_size": 512},
  "calibration": "<calibration data>"
}
```

A group is the graph `<name>.dxnn` in the `--graphs` directory, then in `--prefill-dir`. If neither has it, the group is the shards `<name>00.dxnn`, `<name>01.dxnn` and so on without gaps. All tiles of a group must have its width. A group without a graph is an error; graphs that no group names and unknown keys are skipped. The loader prints one line to stderr:

```text
quant: <method>, <G> groups in <N> graphs, W8 <n> / W6 <n> / W4 <n>, <b> bits/weight, <s> GiB weights; imatrix <8 hex digits>...
```

`GiB weights` includes the FP32 scales and biases. [`dx_open_pack quant`](runtime-reference.md#dx_open_pack-quant) runs the same checks without a card.

### Down rotation on the NPU (`quant.json` version 3)

`qwen3_plus.py build --rotate-down search` rotates the input of each layer's down projection with Walsh-Hadamard blocks in W2 graphs, and writes `quant.json` version 3 with this record:

```json
"down_rotation": {
  "version": 1, "planes": 2, "plane_scale": 256, "inv": 127.498046875, "off": -0.5019378662109375,
  "graph_widths": {"rot2048_b0512": 2048},
  "layers": [{"block": 512, "graphs": ["rot2048_b0512", "rot2048_b0512", "rot2048_b0512"]}, {"block": 0, "graphs": []}]
}
```

Only `dx_open_llm` with split decode graphs (`lXX_mlp_in`, `lXX_mlp_out`) runs these packs, without prefill graphs or NPU attention. Every other loader refuses version 3. List each rotation graph in `bits` as W2.

In a rotated layer the host computes the SwiGLU product `x`, sends it through the layer's graphs in two INT8 planes and passes the result to `mlp_out`:

- `v = x * (127 / max|x|)`, `hi = rint(v)` in [-127, 127], `lo = rint(256 (v - hi))` in [-128, 127]; each code `q` is sent as `(q - off) / inv`;
- the result is `((y_hi - B) + (y_lo - B) / 256) * (max|x| * (inv / 127))`, where `B` is the graph's output for code 0, read once from the card.

The rotation's signs are already in the `up` rows. The `quant:` line ends with `; down rotation on the NPU in <n> layers (two planes)`.
