# Changelog

## v0.18.0

- Run Qwen3-VL 2B vision and its image-conditioned prompt on DX-M1.
- Run the covered Ling, openpilot, SmolVLA and Qwen3-TTS operations on
  DX-M1. Register the DMA window for plans whose device output stays on
  the card.
- Verify the four-frame XyloQ smoke bundle from compiler v0.13.0 on a DX-M1.

## v0.17.0

- Build a standalone `xyloq` CLI archive for Linux x86-64 and aarch64. Run the format conformance suite on each staged binary before publishing.
- Run DX-M1 XyloQ bundles through the runtime host simulator. The cross-backend smoke test compiles one quantized model per target and checks both runtime outputs against FP32 ONNX.

## v0.16.1

The Linux release workflow now checks the `.N40` header of the W6 test program and runs `npu40-rt inspect --verify-checksums` on it for both x86-64 and aarch64. Packs that work with v0.16.0 still work with this release.

## v0.16.0

Breaking for npu40: program files now open with the magic `.N40`. The converted packs on Hugging Face need `npu40-rt` from this release or later, and it no longer loads packs in the earlier layout. To build your own, use `n40c` from xylo-npu-compiler v0.12.0 or later. The DEEPX tools are unchanged.

## v0.7.6

The release also has a prebuilt archive for Linux aarch64, and `install.sh --prebuilt` picks the one for your machine.

Wrong results with no error:

- Whisper AVX2/AVX-512 zero-offset INT8 packing double-rounded 9-bit inverse scales.
- LFM3 dropped KV entries on thread or numerics changes and trailing fused-FFN prefill rows, truncated DeepStack residuals on width mismatch, and listed incomplete/untiled prefill graphs.
- 4-width conv graphs with `filter < 4` read stale DMA bytes; missing or non-contiguous head shards zeroed logits or ran body graphs as heads.
- Invalid TTS `--repetition-penalty`, vocabularies over 65,536, and non-finite `host.f32` gave bad logits, wrapped tokens, or token 0; `tts.json` read nested keys.
- `dx_llm_forward` returned `wall_ms` `0.0`. `dx-python` labeled INT8 `"uint8"`, bit-cast wrong buffer types or endianness, accepted ints/lists, and used stale or zeroed inputs for omitted keys.
- SwiGLU ops serialized as `"swi_glu"`, negative host-op times skewed percentages, and Ling 3 relative error dropped `NaN`.
- RoPE offsets wrapped; bad buffer aliases overlapped or bound invalid addresses; skip-output flags were misplaced; padded NHWC RGB normalization mislabeled padding or failed.
- `dx_open_pack` truncated `--abi`, `--loops`, `--spin-us` at 2³²; `dx_open_whisper` wrapped `--warmup` + `--runs` to zero.

Crashes and hangs:

- Failed KV spin-pool spawns leaked earlier workers, buffers, and CPU.
- Oversized ShortConv kernels hung or panicked.
- Overflows panicked or wrapped in dense rotary/MRoPE/prefill, LFM3 prefill, VLM alignment, Ling 3 configs (also zero dims), Whisper manifests/packs, tensors, KV sizing, `dx_open_pack` inputs, and `--max-new`/`--steps`.
- Bad `chains.txt`, short `qkv_scales.f32`, and failed BF16-to-INT8 KV switches panicked dense decoding.
- Bad Gemma 4 or Qwen3/3.5 dimensions, `filter > 4` conv graphs, oversized head shards, bad `ffn.txt` names, and invalid VLM batches panicked.
- Extra Whisper graph indices, overlong `--force` sequences, and CTC packs with >16 subsampling layers panicked or risked OOM.

Wrong or missing errors:

- `dx_open.h` omitted `DxNumerics` and `DX_NUMERICS_*`.
- Single-graph arena sessions got batch capacity 0 and ignored `packed_window`.
- Oversized sharded-decode/whole-prefill packs failed instead of swapping banks.
- Ling 3 rejected valid MLA (`v_head_dim != head_dim`), miscounted slot/expert memory, undersized coherent windows, and dropped non-integer slot entries.
- Malformed or truncated `tts.json` was accepted.

## v0.7.5

Wrong output that is fixed. v0.7.4 gave no error in these cases:

- With mega packs and more than one thread, on a host where the card's DMA window could not be mapped, a layer computed from the previous token's buffer instead of the output of the layer before it.
- In VLM packs with outlier channels on the vocabulary head, batched head calls and `head_argmax` left the outliers out.
- Prompt graphs that take their input in several parts (more than 4096 input channels) ran without the RMSNorm or the residual they were asked for.

None of the published `-DEEPX` packs has outlier channels on its head or a prompt graph of the third kind.

Malformed packs, checkpoints and arguments now end in an error instead of a panic, an overflow or a large allocation: compressed sections with a false size, memory plans, `chains.txt`, CTC dimensions, Ling 3.0 slot and expert tables and tensor shapes, Gemma 4 KV sharing and windows, letterbox sizes, `--target` of `dx_open_vlm` and `--embed` of `dx_open_llm`. `dx_llm_generate` of the C API accepts one buffer as prompt and output.

If the second ioctl of a legacy request fails (`dx_uapi::Device::run_legacy`), the device now stays marked as busy, so the buffers of a transfer that may still run cannot be read, released or reused.

## v0.7.4

`dx_open_llm --prefill` now runs two prompt chunks at a time if the pack has 32-, 64- or 128-row prompt graphs and the card has room for the second chunk. The published packs work as they are, and the output tokens stay the same. `DX_PIPELINE_PREFILL=0` goes back to one chunk at a time.

| DX-M1 pack | Prompt tokens | One chunk at a time, first token | Two chunks, first token |
| --- | ---: | ---: | ---: |
| Llama-3.2-3B | 128 | 964 ms | 699 ms |
| LFM2.5-2.6B | 128 | 832 ms | 584 ms |
| MiniCPM5-1B | 128 | 262 ms | 232 ms |
| MiniCPM5-2B | 128 | 642 ms | 552 ms |
| Qwen3-1.7B | 128 | 452 ms | 393 ms |
| Qwen3-0.6B | 256 | 365 ms | 354 ms |

Measured on 27 December 2026 with firmware 2.8.1 and dxm1-open 3.2.3. Both ways gave the same output IDs in every run.

- New tool `dx_open_whisper` (and `dx_open_whisper_sim` for the simulated card) runs Whisper large-v3-turbo and large-v3. It takes the published packs and the three-core encoder packs. `DX_WHISPER_BATCH3=0` runs the encoder on one core at a time, `DX_WHISPER_FAST_HOST=0` uses the reference host math, and `DX_WHISPER_SIMD=avx2` turns AVX-512 off.
- The faster host code for Qwen3.5 and for the attention of the Gemma vision encoder is now on by default. `DX_QWEN35_FAST_HOST=0` and `DX_VISION_FAST_ATTN=0` turn it off. On x86-64 both give the same values as the reference code, bit for bit, and so does the fast host code of `dx_open_whisper`.
- The `prefill_pipeline` line at startup and in `run.json` says whether chunks run in pairs, and if not, why.
- Large pairs need locked memory. They only take what the other graphs leave free under `ulimit -l`; if no pair fits, the runtime frees the card memory it had set aside and runs one chunk at a time.
- `dx_open_vlm` warns when a prompt lacks the start token that the pack declares. It still runs the IDs as given.

Install the prebuilt Linux x86-64 tools from the release checkout.

```sh
./scripts/install.sh --prebuilt --version v0.7.4
```

The prebuilt tools require AVX2, FMA and glibc 2.39 or newer. For a source install, check out v0.7.4 and run `./scripts/install.sh`.

## v0.7.3

Gemma-4-E4B can run each fused feed-forward projection across three DX-M1 cores in decode and S16 prefill. Download the three-core text graph bank and use `dx_open_vlm --prefill`. The runtime discovers complete shard sets automatically. The existing whole-graph bank still runs in v0.7.3.

| Gemma-4-E4B on DX-M1 | Published whole graphs | Three-core graphs |
| --- | ---: | ---: |
| Time to first token, 128 input tokens | 1,027.4 ms | 915.1 ms |
| Time per output token | 107.48 ms | 103.39 ms |

These are medians of four card runs per arm after warm-up on 27 December 2026, using firmware 2.8.1 and dxm1-open 3.2.3. Every run produced the same 128 greedy tokens.

- Pack the output of eligible LFM3 prompt FFN and dense decode groups. Each group uses the ordinary transfer layout when its checks fail. Set `DX_PACKED_GROUPS=0` to disable the new layout.
- Add opt-in Qwen3.5 host acceleration and tiled Gemma vision attention. Set `DX_QWEN35_FAST_HOST=1` or `DX_VISION_FAST_ATTN=1` to use them where supported.
- Report selected paths, SIMD levels, fallback reasons and installed FFN and packed group counts at startup and in `run.json`.

Install the prebuilt Linux x86-64 tools from the release checkout.

```sh
./scripts/install.sh --prebuilt --version v0.7.3
```

The prebuilt tools require AVX2 and FMA and glibc 2.39 or newer. For a source install, check out v0.7.3 and run `./scripts/install.sh`.

## v0.7.2

Gemma-4-E2B selects fused two-plane decode when the pack supplies those graphs. The release adds opt-in compact prefill readback, strengthens runtime and model validation, and fixes session recovery for interrupted Ling-3 execution.
