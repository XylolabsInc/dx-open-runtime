<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# File Formats

This page covers container and input formats only as needed to run and inspect models with `npu40-rt`.

## `.n40` Files and Bundle Directories

`npu40-rt` reads `.n40` container versions 7 and 8 (`N40File` in `runtime/crates/npu40-n40`).

- Inspect a standalone `.n40` file and verify its checksums:

  ```sh
  npu40-rt inspect model.n40 --verify-checksums
  ```

- Inspect a Hugging Face bundle directory (`HF_RUNTIME_MANIFEST.json`, `config.json`, model `.n40` file, embeddings, and tokenizer files) and verify listed SHA-256 digests:

  ```sh
  npu40-rt inspect ./bundle-dir --verify-checksums
  ```

- Inspect optional `@MMA` `"xylo_ext"` metadata embedded inside an `.n40` file:

  ```sh
  npu40-rt ext-inspect model.n40 --json
  ```

## `.n40pack` (`N40P`) Bundles

`.n40pack` is a memory-mapped archive format (`N40P` version 3 and extended version 4) with CRC-32 checks on the header and manifest and per-entry CRC-32 / SHA-256 metadata (`runtime/crates/npu40-ext/src/archive.rs`).

```sh
npu40-rt bundle-inspect pack.n40pack --verify
```

Manifest fields read at load time:

- `min_runtime_version`: optional `"MAJOR.MINOR.PATCH"` string. If present and newer than the running `npu40-rt` version, the archive is rejected before loading.
- `required_features`: list of feature tokens required by the pack. Recognized tokens in this codebase include:
  - `hadamard_block_v1`
  - `a16_s8s8_v1`
  - `batched_gemm_v1`
  - `w6_planes_v1`
  - `variant_io_v1`
  - `onnx_plan_v2`
  - `onnx_plan_v3`
- Entry compression codes: uncompressed (`none`), `lz4`, and `zstd`.

For the full archive specification, see [the compiler format notes](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/npu40/formats.md).

## ONNX Pack Plan (`onnx_pack_plan.json`)

`npu40-rt pack-onnx` reads `onnx_pack_plan.json` inside a `.n40pack` (`ONNX_PACK_PLAN_VERSION = 3`):

- Version 1: core hybrid graph ops (`npu_conv2d`, `npu_linear`, host conv/linear/norm/pool/spatial/activation ops).
- Version 2 (requires `onnx_plan_v2`): adds `host_unary` (`gelu_erf`, `trunc`, `non_zero`, `wrap`).
- Version 3 (requires `onnx_plan_v3`): adds additional `host_unary` functions (`exp`, `log`, `erf`, `sin`, `cos`, `tan`, `abs`, `reciprocal`, `softplus`, `mish`, `hard_swish`, `hard_sigmoid`, `leaky_relu`, `celu`, `quick_gelu`) and `host_binary`, `host_reduce_min`, `host_group_norm`, `host_conv_transpose2d`, `host_resample`, and `host_recurrent`.

Host math in these ops uses deterministic `libm`-backed FP64/FP32 helpers (`onnx_unary.rs`, `onnx_kernels.rs`, `portable_math.rs`).

## Linear Projection Manifest (`linears_manifest.json`)

`npu40-rt pack-linears` reads `linears_manifest.json` inside a `.n40pack`. Each projection entry specifies `name`, `role`, `n`, `k`, optional `prefill_rows`, and optional `k_pad`. Optional `<name>.bias` host tensors are added automatically on the host.

## Decision Model Config (`decision_config.json`)

`npu40-rt decide` reads `decision_config.json` from a decision `.n40pack` (`format_id = "d4-code-readout-v1"`, `mode = "prefix_bidir"`). Request JSON schema:

```json
{
  "state": [182, 355, 401],
  "questions": [
    {"type": "choice", "ids": [152, 16, 409], "options": ["positive", "neutral", "negative"]}
  ]
}
```

Supported question types are `choice`, `noul`, and `score` (2 to 10 ordered levels). Up to 128 questions and up to 255 options per question are accepted per request.

## Tool Input File Formats

| Command | Accepted input formats |
| --- | --- |
| `run` | `.npy` (`<f4`/`f4` float32 or `|u1`/`u1` uint8), raw little-endian `f32` (`.bin`/`.f32`), binary `P6` `.ppm` (for 3-channel vision models) |
| `pack-onnx` | `.npy` (`<f4`/`f4` float32 or `|u1`/`u1` uint8) |
| `pack-linears` | Raw little-endian `f32` `[rows, K]` file (one-shot mode) or framed stream (`--serve`) |
| `vlm`, `llm --vision-pack`, `pack-llm --vision-pack`, `smolvla` | `RgbImage::from_file` supports PNG (8-bit or lower; rejects 16-bit), JPEG, binary `P6` `.ppm`, and uncompressed 24/32-bit `.bmp` |
| `asr`, `llm --audio-pack`, `pack-llm --audio-pack` | RIFF WAVE (`.wav`), 16-bit signed PCM or 32-bit IEEE float; downmixed to mono and resampled to 16 kHz |
| `llm --prompt-ids` | Text file with whitespace- or comma-separated integers, or JSON object `{"ids": [...]}` |
| `pack-llm --prompt-ids` | Comma-separated integers directly on the command line |

The `pack-llm` and `llm` CLI help text for `--image` mentions `.ppm` and uncompressed 24/32-bit `.bmp`; `RgbImage::from_file` in `runtime/crates/npu40-rt/src/vlm.rs` also decodes PNG and JPEG by magic bytes.
