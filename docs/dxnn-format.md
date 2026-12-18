<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DXNN format read by the runtime

Subset parsed by `dxnn::Container` and `dxnn::parse` (opaque command/weight blobs; [`container.rs`](../runtime/crates/dxnn/src/container.rs), [`lib.rs`](../runtime/crates/dxnn/src/lib.rs)).

## File layout

32-byte little-endian preamble, UTF-8 JSON header (max 4 MiB; unescaped-string subset), and payload through EOF ([`container.rs`](../runtime/crates/dxnn/src/container.rs), [`json.rs`](../runtime/crates/dxnn/src/json.rs)):

```text
File offset  Preamble fields read
0            DXNN magic
4            u32 container version, 9
8            u32 header byte count
12           u32 required to be zero
16           u32 CRC-32 of the header text
32           JSON header, then payload at payload_offset
```

Bytes 20 through 31 are ignored. Header requires `version = 9`, `schema_version = 1`, `hw_config` `M1A` (`mac = 4`), and nonzero typed payload sections (metadata text max 4 MiB each). DX-RT and `dxcc` allow JSON headers up to 16 MiB, so a `dxcc` file with a 4 to 16 MiB header loads in DX-RT and fails in `dx-open-runtime`:

| Section | Consumer |
| --- | --- |
| `data.graph_info` (`str`) | `graphs`, `toposort_order`, graph I/O names |
| `data.compiled_data.M1A_4K.<graph>.rmap_info` (`str`) | NPU graph name, target, command count, memory regions, tensor descriptors |
| `rmap` (`bytes`), `weight` (`bytes`) | Uploaded command (`960 * commands` bytes, `commands > 0`) and weight blobs |

Expects one final NPU graph (preceding entries must be CPU, e.g. prefill CPU `Cast`; caller supplies NPU-facing inputs). `rmap_info` must list distinct DRAM regions `RMAP`, `WEIGHT`, `INPUT`, `OUTPUT`, and `TEMP` at offset `0` (`TEMP` size `0`); `Session` assigns device offsets. `OUTPUT` reserves the full arena while D2H stops at the last declared output tensor ([`lib.rs`](../runtime/crates/dxnn/src/lib.rs), [`formatted.rs`](../runtime/crates/dxnn/tests/formatted.rs)).

## Logical tensors and DMA layouts

Ranks 1 through 8, nonoverlapping extents, power-of-two `align_unit <= 64`. `ALIGNED` row stride rounds channels up to `align_unit` times element size, transposing channels last when needed ([`tensor.rs`](../runtime/crates/dxnn/src/tensor.rs)):

| Accepted layout | Encoding in the runtime |
| --- | --- |
| `FLOAT32 ALIGNED` | FP32 copy/transpose with zeroed padding (`scale`/`bias` null) |
| `UINT8 PRE_IM2COL` input | Packed RGB, rows padded to `align_unit` |
| `UINT8 PRE_FORMATTER` input | Tightly packed RGB rows |
| `FLOAT32 FORMATTED` input (`dtype_encoded = INT8`) | Scale near 1, bias -128, batch 1, channels divisible by 64; runtime type `I8`, index `((channel / 64) * rows + row) * 64 + channel % 64` (caller supplies codes) |

`dx_open_rt --inspect` prints `npu=1 cpu=0 commands=<N>` and each input/output tensor's direction, name, dtype, logical shape, and logical byte size (`dx_open_pack inspect` reports `input`, `output`, and `output_arena` DMA extents plus optional `xylo_ext`, whose archive version is independent of DXNN; [`dx_open_rt.rs`](../runtime/crates/dx-cli/src/bin/dx_open_rt.rs), [`xylo_ext.rs`](../runtime/crates/dx-pack/src/xylo_ext.rs)).
