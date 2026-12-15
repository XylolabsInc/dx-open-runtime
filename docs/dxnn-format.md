<!-- SPDX-License-Identifier: Apache-2.0 -->

# DXNN format read by the runtime

This is the subset implemented by `dxnn::Container` and `dxnn::parse`. The files used in testing came from public DX-COM runs and our own graph generation. The runtime validates the container and transports its command and weight payloads as bytes. [Container reader](../runtime/crates/dxnn/src/container.rs) and [graph parser](../runtime/crates/dxnn/src/lib.rs)

## File layout

The reader uses a 32-byte preamble with little-endian words, followed by UTF-8 JSON and the payload. The CRC covers the exact header bytes. Bytes 20 through 31 of the preamble are ignored by this reader. Every selected section must have the expected type and a nonzero size within the payload. [Preamble and section checks](../runtime/crates/dxnn/src/container.rs)

```text
File offset  Preamble fields read
0            DXNN magic
4            u32 container version, 9
8            u32 header byte count
12           u32 required to be zero
16           u32 CRC-32 of the header text
32           JSON header, then payload at payload_offset
```

The JSON carries `version = 9`, `schema_version = 1`, the payload offset and size, and `hw_config` for `M1A` with `mac = 4`. The payload begins immediately after the header and ends at EOF. Section records carry `type`, `offset` relative to the payload, and `size`. Header and selected metadata text each have a 4 MiB limit. JSON strings must fit the parser's unescaped-string subset. [Header validation](../runtime/crates/dxnn/src/container.rs) and [JSON parser](../runtime/crates/dxnn/src/json.rs)

| Section | Consumer |
| --- | --- |
| `data.graph_info` (`str`) | Supplies `graphs`, `toposort_order`, and the graph I/O names. |
| `data.compiled_data.M1A_4K.<graph>.rmap_info` (`str`) | Supplies the NPU graph name and target, command count, memory regions and tensor descriptors. |
| `rmap` (`bytes`) and `weight` (`bytes`) under that compiled record | The runtime uploads these extents as command and weight blobs. The parser checks that `rmap` is exactly 960 bytes times the nonzero command count. |

The parser expects a single final NPU graph. Any preceding entries must be marked CPU. It uses the final graph's own I/O names when CPU entries are present, which supports prefill exports whose CPU `Cast` precedes the NPU graph. The caller supplies the NPU-facing inputs. `rmap_info` must describe `RMAP`, `WEIGHT`, `INPUT`, `OUTPUT` and `TEMP` as distinct DRAM regions at offset zero in the metadata, with `TEMP` size zero. The session assigns device offsets. `OUTPUT` is the reserved arena, while the returned span stops at the end of the last declared output tensor. [Graph selection and memory checks](../runtime/crates/dxnn/src/lib.rs) and [formatted graph tests](../runtime/crates/dxnn/tests/formatted.rs)

## Logical tensors and DMA layouts

The parser checks tensor names against the graph I/O lists. It checks nonoverlapping tensor extents, logical and encoded shapes, and declared strides. Ranks range from one through eight. Channel alignment is in elements and must be a power of two at most 64. For `ALIGNED`, the physical row stride is the channel count rounded up to that unit, times the element size. A transpose can move the logical channel axis to the last dimension for the device. [Tensor parser and codecs](../runtime/crates/dxnn/src/tensor.rs)

| Accepted layout | Encoding in the runtime |
| --- | --- |
| `FLOAT32 ALIGNED` | FP32 in both views. Copy or transpose rows and zero padding as needed. `scale` and `bias` are null. |
| `UINT8 PRE_IM2COL` input | Packed RGB with each row rounded to the declared alignment. |
| `UINT8 PRE_FORMATTER` input | Packed RGB with tightly packed rows. The tensor tests compare the raw and encoded bytes. |
| `FLOAT32 FORMATTED` input with `dtype_encoded = INT8` | Scale near 1, bias −128, one batch item, and channels divisible by 64. The runtime tensor type is `I8`. Rows are stored inside each channel block, so the index is `((channel / 64) * rows + row) * 64 + channel % 64`. The caller supplies the input codes. |

`dx_open_rt --inspect` prints graph names, shapes and DMA extents before opening a session. The `dx-pack` crate can read the optional `xylo_ext` JSON separately for graph planning and preprocessing hints. Its archive version is independent of the DXNN version. [Inspection command](../runtime/crates/dx-cli/src/bin/dx_open_rt.rs) and [extension reader](../runtime/crates/dx-pack/src/xylo_ext.rs)
