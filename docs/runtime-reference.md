<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime reference

Detailed pack layouts, host math rules, profiler trace semantics, weight-sharing checks, and C++ 3.0 parity notes for [runtime/README.md](../runtime/README.md).

## Pack layouts

| Family | Files |
| --- | --- |
| LFM3 (`--lfm3`) | `layout.txt`, `embed.bf16`, `host.f32`, `scales.f32`, `tokenizer.json`, `chat_template.jinja`, `graphs/*.dxnn` (18 shared-input head shards). Optional: `lXX_down` (`x0`/`x1`), `lXX_downA`/`lXX_downB` host-summed pairs, `pXX_{operator_in,operator_out,gate_up,down}` prefill, fused `lXX_ffn` (replaces `gate_up`+`down`), fused `lXX_conv` (replaces `operator_in`+`operator_out`, host keeps 6 prior `B*x` rows; fused disables pairs). Prefill tiles `pXX_KIND_tT_J` (`J = 0..T-1`) batch across 3 cores and may take INT8 `FORMATTED` input behind a CPU `Cast`; `pXX_ffn_tT_J` + `pffn_manifest.json` (`inv_x`, `k`) run two-plane fused prefill FFN. Optional `prefill_scales.f32`. |
| SmolLM2 / Qwen3 | `dims.txt`, `embed_head.f16`, `norms.f32`, `qkv_scales.f32`, `balanced.f32`, `rotary.f32`, `tokenizer.json`, `lNN_{qkv,o,mlp_in,mlp_out}.dxnn`, `headNN.dxnn`. Optional fused graphs: per-layer `lNN_ffn.dxnn` (`DENSE_NO_FUSED=1` disables), `lNN_shortconv.dxnn` (`DX_NO_SHORTCONV=1` disables), `lNN_mega.dxnn`/`lNN_conv_mega.dxnn` (`DX_NO_MEGA=1` disables; `DX_MEGA_HOST_BIAS=1` applies host `qkv_bias.f32`), `chains.txt` (`DX_NO_CHAIN=1` disables), and fused LM head (`DX_NO_FUSED_HEAD=1` disables). |
| `zoo.txt` packs | As above without `qkv_scales.f32`, plus `zoo.txt` (ShortConv width and layer kinds) and `head_scale.f32`; `qkv_bias.f32` (Qwen2.5), `short_conv.f32` (LFM2.5). Llama-3.2 and MiniCPM5 extrapolate `rotary.f32` frequencies up to `--ctx 4096`. |
| Dense extras | `outlier_k.txt` (`k <= 16`) + `down_wt.bf16`: top-`k` scaled `mlp_out` channels zeroed on NPU and added on host in decode/prefill (skipped in fused `lNN_ffn`). `balanced_prefill.f32` overrides `pXX` scales. Last prefill row runs decode head + `head_scale.f32`. |

## Host math

Every reduction accumulates 16 lanes in index order (tail in lane 0, summed from lane 0); dense decoders fuse FMA in RoPE, value sums, and dot tails. This matches `cpp-runtime-3.0.0` built with `-DDX_OPEN_NATIVE=ON` on GCC 15.2 / Zen 5 (AVX-512) bit for bit on any CPU (glibc libm reference; musl libm can differ in last bits). KV caches are head-major.

LFM3 default (S2 numerics): f64 non-fused norms, f32 4-head GQA with 8 fused score lanes, 8-wide Cephes `exp` in softmax/SwiGLU (`--compat-3.0` restores 3.0 f64 attention + libm SwiGLU; C `dx_llm_set_numerics`, Python `Llm(..., numerics="compat-3.0")`).

LFM3 env vars: `LFM3_NO_PREFILL=1`, `LFM3_NO_PAIR=1`, `LFM3_NO_FUSED=1`, `LFM3_NO_FUSED_CONV=1`, `LFM3_NO_SHORTCONV=1`, `LFM3_NO_MEGA=1`, `LFM3_NO_CHAIN=1`, `LFM3_SHORTCONV_POST_NORM=1` (apply host post-op RMSNorm to fused ShortConv outputs), `LFM3_PF_TILE_SPEC` (default `operator_in:2,gate_up:3,down:2,ffn:3`), `LFM3_TILE_SPEC` (off by default: INT8 decode is DRAM-bound), `LFM3_NO_TILES=1`, `LFM3_PF_FFN_SERIAL=1`, `LFM3_PREFILL_SCALES`.

## Weight sharing

Weight sharing assumes each graph writes only to its declared I/O and activation arena; the runtime forwards graph commands to firmware without inspecting write addresses. `--verify-shared-weights` (`DX_VERIFY_SHARED_WEIGHTS=1`) uses `READ_MEM` to report shared regions, payload bytes, matches, and mismatches in `dx_open_llm` and `dx_open_vlm`.

Because a mapped execution window takes exclusive use of the device and blocks `READ_MEM`, the fast path verifies after upload before mapping and again on a fresh device fd after closing the session (sessions without a mapped window also check after each prompt). Any mismatch exits with an error. Checks validate bytes at those checkpoints only; set `DX_NO_WEIGHT_SHARE=1` to allocate separate weight regions per graph.

## Profiler traces

`--profile TRACE.json` exports Chrome Trace / Perfetto JSON (`M`/`X`/`C` events) with zero clock calls and zero timing-state writes when omitted:

- Single-op `EXEC_SYNC` / `EXEC_BATCH`: timestamps and durations are captured strictly at driver ioctl boundaries (excluding host fill/read and completion parsing), separating NPU firmware duration (`fw_us`) and driver/IRQ ioctl gap.
- `--async-reap`: `EXEC_SUBMIT` and `EXEC_WAIT` export as two separate spans at their measured timestamps without a fabricated `npu_fw` start slice. Firmware duration and traffic metadata attach once to `EXEC_WAIT`; their sum gives aggregate ioctl duration, `wall_bw_gbs` divides by the elapsed `EXEC_SUBMIT` start to `EXEC_WAIT` end interval, and the async driver/IRQ gap reports `n/a`.
- Concurrent `EXEC_BATCH`: exports wall spans with summed member work (`fw_work_us`, gap `n/a`); serial fallbacks emit individual single-op spans.
- Counters and metadata: `temp_c`, `lpddr5_mib`, `tpot_ms`, and `tok_per_sec`. `metadata.model` defaults to `"dense"` or `"lfm3"` without copying `--pack` paths; pass `--profile-label` (`[A-Za-z0-9_-]`) to override, and `--peak-bw-gbs` to enable `% peak` reporting.

## Parity with 3.0

Compared against `cpp-runtime-3.0.0` (`-DDX_OPEN_NATIVE=ON`, GCC 15.2) on AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic), DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), FW 2.7.6, `dxm1-open 3.0.0`, `3.1.0`, and `3.2.2`:

- Vision/openpilot (ResNet-50, MobileNetV2, YOLO11n, both openpilot models): byte-identical over 5 to 40 frames; frame times within ~2% noise.
- Dense LLMs (SmolLM2-135M, Qwen3-0.6B, Qwen2.5-0.5B/1.5B, Llama-3.2-1B, MiniCPM5-1B, LFM2.5-1.2B) and LFM3-1.7B `--compat-3.0`: byte-identical teacher-forced logits, 128 greedy tokens, and seeded sampling.
- LFM3-1.7B default (S2 numerics): byte-identical to the S2 LFM3 runtime across decode, `--prefill` (including 128-row), fused `lXX_ffn`, 1/4 threads, and `target-cpu=native`.
- `dx_open_vlm` (`17cf5df`, `dxm1-open 3.2.2`): logits and greedy tokens matched C++ `dx_open_vlm` (`cpp-runtime-3.2.2`, GCC 15.2 `-O3 -march=native -fopenmp`, Zen 5) on Qwen3.5-0.8B (decode and `--prefill`), Qwen3-VL-2B text (with/without `--outliers`), and Gemma-4-E2B.

Paired timing on `dxm1-open 3.2.2` (alternated in one lock hold, 128 prompt / 128 decode tokens; C++ ref = 3.0 for SmolLM2/Qwen3, S2 runtime for LFM3):

| Measurement | C++ reference | Rust |
| --- | ---: | ---: |
| SmolLM2-135M TPOT | 12.03 ms | 11.74 ms |
| Qwen3-0.6B TPOT | 27.35 ms | 27.11 ms |
| Qwen3-0.6B TPOT, Rust with `--threads 4` | 28.03 ms | 26.30 ms |
| LFM3-1.7B S2 TPOT | 53.56 ms | 53.55 ms |
| LFM3-1.7B S2 TTFT (`--prefill`) | 423.5 ms | 422.1 ms |

On Ryzen 5 9600X (AVX-512), `RUSTFLAGS="-C target-cpu=native"` keeps identical logits and trims ~5 ms from LFM3 prefill and ~0.3 ms from SmolLM2 TPOT.

## Migrating from 3.0

Binary names, commands, and flags stay the same; builds live under `/tmp/dx-build/release/`; LLM CSV gains `host_cpu_ms` and `since_prompt_ms`. The C ABI and Rust crates replace the C++ API (archived at tags `cpp-runtime-3.0.0` and `cpp-runtime-3.2.2`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
