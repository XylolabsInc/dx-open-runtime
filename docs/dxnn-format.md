<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DXNN format read by the runtime

The [`dxnn`](../runtime/crates/dxnn/src/lib.rs) crate reads DXNN version 9. Command and weight blobs are uploaded as they are. The compiler's [FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md) describes their contents.

## File layout

| Offset | Preamble field (little-endian) |
| ---: | --- |
| 0 | `DXNN` magic |
| 4 | u32 container version, 9 |
| 8 | u32 header byte count, at most 16 MiB |
| 12 | u32, must be zero |
| 16 | u32 CRC-32 of the header text |
| 20 | 12 bytes, ignored |
| 32 | UTF-8 JSON header without escaped strings, then the payload at `payload_offset` |

The header needs `version = 9`, `schema_version = 1`, `hw_config` `M1A` (`mac = 4`) and nonzero typed payload sections. A metadata text section holds at most 4 MiB.

| Section | Contents |
| --- | --- |
| `data.graph_info` (`str`) | `graphs`, `toposort_order`, graph I/O names |
| `data.compiled_data.M1A_4K.<graph>.rmap_info` (`str`) | NPU graph name, target, command count, memory regions, tensor descriptors |
| `rmap` (`bytes`) | Commands, 960 bytes each, at least one |
| `weight` (`bytes`) | Weights |

The NPU graph comes last, and all graphs before it must be CPU graphs. Your program supplies the inputs of the NPU graph. `rmap_info` lists the DRAM regions `RMAP`, `WEIGHT`, `INPUT`, `OUTPUT` and `TEMP`, each at offset 0 and `TEMP` with size 0. `OUTPUT` covers the whole activation arena; the runtime copies back only as far as the last output tensor.

## Tensor layouts

Tensors have 1 to 8 dimensions, must not overlap, and use a power of two up to 64 as `align_unit`.

| Layout | Bytes the runtime sends or reads |
| --- | --- |
| `FLOAT32 ALIGNED` | FP32 with channels last, each row padded with zeros to `align_unit` elements; `scale` and `bias` null |
| `UINT8 PRE_IM2COL` input | Packed RGB, rows padded to `align_unit` |
| `UINT8 PRE_FORMATTER` input | Packed RGB without padding |
| `FLOAT32 FORMATTED` input (`dtype_encoded = INT8`) | INT8 codes from the caller, batch 1, channels divisible by 64, scale near 1, bias -128; element at `((channel / 64) * rows + row) * 64 + channel % 64` |
