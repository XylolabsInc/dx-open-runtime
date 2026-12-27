<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime reference

Commands and common flags are in the [runtime README](../runtime/README.md).

## Pack layouts

`XX` and `NN` are layer or shard numbers. Files marked "optional" change how the pack runs when they are present.

### LFM3 (`--lfm3`)

`layout.txt`, `embed.bf16`, `host.f32`, `scales.f32`, `tokenizer.json`, `chat_template.jinja` and `graphs/*.dxnn` with 18 head shards.

| Optional graphs | Use |
| --- | --- |
| `lXX_down` with inputs `x0` and `x1`, or `lXX_downA` and `lXX_downB` | down projection in two parts, summed |
| `lXX_ffn` | replaces `gate_up` and `down` |
| `lXX_conv` | replaces `operator_in` and `operator_out` |
| `pXX_{operator_in,operator_out,gate_up,down}` | prefill; scales in the optional `prefill_scales.f32` |
| `pXX_KIND_tT_J`, `J` from 0 to `T-1` | prefill tiles, run together on the three cores |
| `pXX_ffn_tT_J` and `pffn_manifest.json` (`inv_x`, `k`) | fused prefill FFN with two-plane input |

### Dense (SmolLM2, Qwen3 and `zoo.txt` packs)

`dims.txt`, `embed_head.f16`, `norms.f32`, `qkv_scales.f32`, `balanced.f32`, `rotary.f32`, `tokenizer.json`, `lNN_{qkv,o,mlp_in,mlp_out}.dxnn` and `headNN.dxnn`.

A `zoo.txt` pack has `zoo.txt` (ShortConv width and layer kinds) and `head_scale.f32` in place of `qkv_scales.f32`, plus `qkv_bias.f32` for Qwen2.5 and `short_conv.f32` for LFM2.5. Llama-3.2 and MiniCPM5 extend `rotary.f32` up to `--ctx 4096`.

| Optional files | Use | Turn off with |
| --- | --- | --- |
| `lNN_ffn.dxnn` | fused FFN | `DENSE_NO_FUSED=1` |
| `lNN_shortconv.dxnn` | fused ShortConv | `DX_NO_SHORTCONV=1` |
| `lNN_mega.dxnn`, `lNN_conv_mega.dxnn` | one graph from a layer to the next layer's `qkv`; `DX_MEGA_HOST_BIAS=1` adds `qkv_bias.f32` on the host | `DX_NO_MEGA=1` |
| `chains.txt` | graphs to run as a chain | `DX_NO_CHAIN=1` |
| fused LM head | | `DX_NO_FUSED_HEAD=1` |
| `outlier_k.txt` (`k <= 16`) and `down_wt.bf16` | the `k` largest down inputs run [on the host](quantization.md#int8-input-and-outliers); not used with `lNN_ffn` | |
| `balanced_prefill.f32` | scales for the `pXX` prefill graphs | |

### Conformer CTC (`dx_open_ctc`)

| File | Contents |
| --- | --- |
| `dims.txt` | layers, width, FFN width, heads, head dim, attention block, max relative position, vocabulary, CTC shard width, rows per graph, subsampling layers |
| `io_aux.f32` | input, CTC and self-conditioning biases |
| `layers.f32` | per layer: norms, biases, relative position table, depthwise filter with the BatchNorm folded in |
| `scales.f32` | input scales in graph order |
| `graphs/` | `input_linear`, `lNN_{ff1_1,ff1_2,qkv,o,pw1,pw2,ff2_1,ff2_2}`, `ctc_outNN`, `out_mid_hN` |

`--sim DXCC_SIM` runs the graphs in `dxcc-sim` without a card.

### Gemma 4 vision

```sh
python3 tools/llm/export_gemma4_pixels.py --output pixels photo.jpg
dx_open_vision --pack vision/pack --graphs vision/graphs --pixels pixels/photo.f32 --output out --threads 6
```

`export_gemma4_pixels.py` needs NumPy and Pillow. The published packs take a fixed grid of 48×48 patches, so the script squeezes every picture to a square; what that costs in answer quality is not measured. It refuses pictures with more than 8 bits per channel, such as 16-bit X-rays: convert those to 8 bits with the brightness range you need.

A `--pixels` file holds `[2520][768]` little-endian FP32 values, as the Hugging Face image processor returns with `max_soft_tokens=280`: 2,304 patches, then zeros. `FILE.grid` beside `FILE.f32` names the grid (`48 48`). The first repeat writes 256 embeddings to `out/<stem>.embeds.f32` for `dx_open_vlm --embeds`. Existing output files and duplicate input names are refused.

| Option | Effect |
| --- | --- |
| `--threads N` | host threads, default 1; use the number of CPU cores you can spare |
| `--repeat N` | repeat each image and print the time per part |
| `--model-config CONFIG.json` | the model's config; otherwise `config.json` in the vision pack, in `pack/` beside `vision/`, or beside `vision/` |
| `--sim DXCC_SIM` | run the graphs in `dxcc-sim`, without a card |
| `--fp32 DENSE.bf16` | run the original BF16 matrices on the host, concatenated in the order of `vit_graphs.txt`; not in the published packs |
| `--split`, `--v2`, `--fast`, `--spin-us N` | [submission path](device-interface.md#submission-paths) |

Only models with `gelu_pytorch_tanh` and `standardize` set to `false` are supported. Packs that need more than 4 GiB of host buffers for one image are refused.

| File | Contents |
| --- | --- |
| `g4vit.txt`, `vit_host.f32` | dimensions; position and rotary tables and RMSNorm weights |
| `vit_graphs.txt`, `scales.f32` | graph shapes and clip bounds; input and output scales |
| `graphs/` | `patch`, `vNN_{q,k,v,o,gate,up,down}`, `embed_proj`, or with shared inputs `patch`, `vNN_{qkv,o,mlp_in,down}`, `embed_proj` |

With shared inputs, a line of `vit_graphs.txt` is `NAME INPUT OUTPUT ROWS IN_MIN IN_MAX PARTS`, then `WIDTH MIN MAX` for each projection in the order `q k v` or `gate up`. A graph can take FP32 rows or one INT8 plane (`dxcc vla-row`), which is a quarter of the upload. The INT8 input range must reach 1 on both sides, with `inv` of at least 126.

### Nemotron 3.5 ASR

Export the host pack from the Hugging Face snapshot and the graph build's `scales.npz` (NumPy and Safetensors), and the features with PyTorch and Transformers with audio support:

```sh
python3 tools/llm/export_rnnt_pack.py --snapshot SNAPSHOT --scales BUILD/pack/scales.npz --output pack
dx_open_rnnt --pack pack --graphs BUILD/graphs --dry-run
python3 tools/llm/export_rnnt_feats.py --snapshot SNAPSHOT --output feats clip.wav
dx_open_rnnt --pack pack --graphs BUILD/graphs --feats feats/clip.f32 --output out
```

If you write the feature files yourself: they are log-mel frames of 128 bins as little-endian FP32, without padding. Cut `input_features` to the first `attention_mask.sum()` frames, also for a single clip, because the runner treats every frame as speech.

`out/<stem>.tokens` has the greedy token IDs, blanks included, without the start token. `dx_open_rnnt` and `dx_open_ctc` delete the earlier outputs of their clips when they start, even if the pack then fails to load.

| Option | Effect |
| --- | --- |
| `--prompt-id N` | conditioning prompt, default 101 |
| `--planes 2` | run all graphs except `joint` a second time on the rounding error of the INT8 input; they need an input grid with `inv` 127 and `\|off\| <= 0.002` |
| `--sim DXCC_SIM`, `--dry-run` | run in `dxcc-sim`, or only check the pack; no card needed |

`dims.txt` is `rnnt-v1` and then these unsigned integers:

```text
layers width ffn_width heads conv_kernel mel_bins sub_channels max_positions
sliding_window lookahead decoder_width decoder_layers vocab blank start prompts
prompt_width default_prompt max_symbols graph_rows joint_width
```

Graph order: `sub_pw0`, `sub_pw1`, `sub_linear`, `lNN_{ff1_1,ff1_2,qkv,o,pw1,pw2,ff2_1,ff2_2}` per layer from `l00`, `prompt_1`, `prompt_2`, `enc_proj`, `joint`. Graphs of the S128 build take 128 rows, `joint` takes one. `sub_pw0` and `sub_pw1` take a channel vector per time and frequency position, `sub_linear` a row per frame with channel-major frequencies. `joint` returns 13,184 channels, of which the first 13,088 are used.

The `.f32` files hold little-endian FP32 values in row-major order:

| File | Contents in order |
| --- | --- |
| `subsampling.f32` | Stem, then the two depthwise stages. Each has a filter `[3, 3, sub_channels]` (time, frequency, channel) and a bias per channel. |
| `layers.f32` | Per layer: LayerNorm weights and bias for FF1, attention, convolution input, after the depthwise convolution, FF2 and block output; `bias_u` and `bias_v`; the projected relative keys; the causal depthwise filter `[width, conv_kernel]` and its bias. The relative keys have `width` columns, with offsets from `-lookahead` up to `((sliding_window - 1) // (lookahead + 1)) * (lookahead + 1) + lookahead`. |
| `predictor.f32` | Embedding `[vocab, decoder_width]`; per LSTM layer the input weights, recurrent weights, input bias and recurrent bias, with gates in the order input, forget, candidate, output, matrices `[4 * decoder_width, decoder_width]` and biases `4 * decoder_width`; the decoder projector `[decoder_width, decoder_width]` and its bias. |
| `biases.f32` | An output bias per graph in graph order, zeros where the model has none. `joint` has `vocab` values. |
| `scales.f32` | One positive input scale per input channel in graph order. |

### Whisper (`dx_open_whisper`)

Runs Whisper `large-v3-turbo` and `large-v3` encoder and decoder graphs in one `dx_rt::Session` on one open device:

```sh
WHISPER_MODE=fast WHISPER_SPIN_US=2000 OMP_NUM_THREADS=6 \
  dx_open_whisper run PACK AUDIO.f32 OUT --runs 1 --warmup 0
```

`AUDIO.f32` is raw little-endian FP32 mono 16 kHz PCM, non-empty and at most 30 s (480,000 samples). The run writes `OUT/ids.txt`, `OUT/encoder.f32` and `OUT/timing.json`, prints the selected `path=...` lines to stderr, and prints `timing.json` to stdout. `dx_open_whisper_sim` runs the same command on the simulated card without hardware.

| File or folder | Contents |
| --- | --- |
| `manifest.txt` | model name, dimensions, prompt/suppress/EOT IDs, block-Hadamard sizes, cross-K/V groups, decoder graph paths and `host.f32` offsets |
| `embed.f32`, `pos.f32`, `host.f32`, `mel_filters.f32` | token and position embeddings, decoder/encoder host parameters and `[201, n_mels]` mel filterbank |
| `graphs/` | `dec.*` graphs (`dec.ckvg*` or `dec.lNN.ckv`, `dec.lNN.{qkv,o,cq,co,mlp\|fc1,fc2}`, `dec.headNN`); older packs also keep `enc.front` and `enc.lNN.{attn,mlp}` here |
| `encoder/` (optional) | three-core encoder beside `graphs/`: `encoder/graphs/enc_lNN_{q,k,v,o,mlp}.dxnn` and `encoder/source/{conv1,conv2,position,final,lNN/*}.f32` |

The tool picks the three-core encoder when `encoder/` is present and the legacy one-core encoder when `manifest.txt` lists `enc.front` and `enc.l*`. Three-core packs work with `dx_open_whisper` starting in v0.7.4. If there is no mapped execution ABI 3/4 window or the coherent window is smaller than the three-core batches need, the default path prints a message and runs the encoder chunks one after another on the same session without keeping the three-core arena in card memory.

| Variable or option | Effect |
| --- | --- |
| `WHISPER_MODE=fast\|legacy\|split` | submission path (`fast` requires ABI 3/4 and registered large buffers; `legacy` uses legacy submission; `split` and `WHISPER_SPLIT=1` are accepted compatibility names for the retired split-session mode, print one line on stderr, and run in one session with automatic submission) |
| `WHISPER_SPIN_US=N` | completion spin budget in microseconds (default 250) |
| `OMP_NUM_THREADS=N`, `DX_HOST_THREADS=N` | host worker threads |
| `WHISPER_NO_INPLACE=1` | disable in-place DMA buffer I/O on decoder and legacy encoder graphs (`1` on, `0` or unset off; any other value is an error) |
| `DX_WHISPER_BATCH3=0` | run the three-core encoder graphs serially instead of in three-core batches (on by default; setting `1` requires three-core batches and fails if unavailable) |
| `DX_WHISPER_FAST_HOST=0` | use the reference host code of the three-core encoder instead of the AVX-512 or AVX2 one, which is the default where the CPU has it. All give the same encoder values, bit for bit |
| `DX_WHISPER_SIMD=avx2` | cap the three-core encoder's host SIMD path to AVX2 + FMA (`avx512` or `auto` leaves the highest level enabled; unknown values fall back to default detection with `reason=invalid_value` on `path=whisper_host` unless `unsupported_arch`, `unsupported_shape`, `no_avx2`, or `legacy_encoder` applies) |
| `--runs N`, `--warmup N`, `--max-new N`, `--enc-only`, `--enc-file FILE`, `--force IDS.txt`, `--dump` | benchmark counts, decode limit, encoder-only or teacher-forced runs and tensor dumps (`mel.f32` and `enc_layer*.f32` on both three-core and legacy packs) |

## Host math

| Option | Tools | Effect |
| --- | --- | --- |
| `--fast-math` | `dx_open_llm`, `dx_open_vlm`, `dx_open_tts` | faster host sums and activations (AVX2 or NEON); results differ by about 1e-5 relative |
| `--threads N` | LLM and VLM | attention and prefill on N host threads, same results |
| `--kv-dtype fp32\|bf16\|int8` | dense `dx_open_llm`; Gemma 4 and Qwen3-VL in `dx_open_vlm` | KV cache type, default `fp32`. `bf16` and `int8` are experimental; their accuracy is not measured yet. Other decoders accept only `fp32`. |
| `DX_QWEN35_FAST_HOST=0` | Qwen3.5 in `dx_open_vlm` | use the reference host path instead of the AVX2 or NEON one. On x86-64 both give the same values, bit for bit. |
| `DX_VISION_FAST_ATTN=0` | `dx_open_vision` | use the reference attention instead of the tiled AVX-512, AVX2 or NEON one. On x86-64 both give the same values, bit for bit. |
| `--compat-3.0` | `--lfm3` | arithmetic of the 3.0 runtime (C `dx_llm_set_numerics`, Python `Llm(..., numerics="compat-3.0")`) |

LFM3 environment variables:

| Variable | Effect |
| --- | --- |
| `LFM3_NO_PREFILL=1`, `LFM3_NO_PAIR=1`, `LFM3_NO_FUSED=1`, `LFM3_NO_FUSED_CONV=1`, `LFM3_NO_SHORTCONV=1`, `LFM3_NO_MEGA=1`, `LFM3_NO_CHAIN=1`, `LFM3_NO_TILES=1` | ignore the graphs of that kind |
| `LFM3_SHORTCONV_POST_NORM=1` | apply RMSNorm on the host to the outputs of fused ShortConv graphs |
| `LFM3_PF_TILE_SPEC` | prefill tiles, default `operator_in:2,gate_up:3,down:2,ffn:3` |
| `LFM3_TILE_SPEC` | decode tiles; off by default because they make decoding slower |
| `LFM3_PF_FFN_SERIAL=1` | run the prefill FFN slices one after another |
| `LFM3_PREFILL_SCALES` | path of another `prefill_scales.f32` |

## Weight sharing

Graphs with identical weights share one copy on the card. `DX_NO_WEIGHT_SHARE=1` gives each graph its own. To find a graph that overwrites weights:

- `--verify-shared-weights` or `DX_VERIFY_SHARED_WEIGHTS=1` (`dx_open_llm`, `dx_open_vlm`) reads the shared weights back after the upload and again at the end, and stops with an error on a difference.
- `DX_CHECK_OUTPUTS=1` finds graphs that report success without writing their output. It ends the session with an error and prints at the end how many calls it covered and which kinds it did not. It does not cover the first pass over the graphs, chains, arena calls or batches with separate inputs. It slows decoding, so leave it off for timing.

## `dx_open_pack quant`

```sh
dx_open_pack quant [--graphs DIR]... <MODEL.dxnn|DIR|quant.json>...
dx_open_pack quant --graphs qwen3/graphs --graphs qwen3/prefill qwen3/pack/quant.json
dx_open_pack quant qwen3/graphs/l00_qkv.dxnn
```

The command prints the weight widths of graphs without opening the card. A directory adds its `*.dxnn` files and its `quant.json`. The groups in a `quant.json` are looked up in each `--graphs` directory in order, or beside the file if there is none.

| Line | Fields |
| --- | --- |
| `graph` | `fetches=`, `tiles=` (weight tiles), `widths=` (`-` without tiles), `weight=` and `rmap=` in bytes; from `xylo_ext`: `quant=` (`default_bits`, `-` or `none`), `blocks=`, `method=`, `imatrix=`, `calibration=` |
| `quant.json` | the directories searched and the loader's `quant:` line |
| `total` | graphs, fetches, tiles, mean `bits/weight`, weight and command bytes, and `fits=` for the 3.92 GiB (4,208,996,352 B) of the card, without page alignment, weight sharing and activation arena |

A [mismatch](quantization.md#mixed-widths-and-quantization-metadata) prints `quant FAIL: ...` to stderr, and the command exits with status 1.

## Profiler traces

`--profile TRACE.json` writes a trace for Perfetto or Chrome.

| Span or field | Meaning |
| --- | --- |
| `EXEC_SYNC`, `EXEC_BATCH` | time of the driver call, with the graph's run time on the card (`fw_us`) and the rest |
| `EXEC_SUBMIT`, `EXEC_WAIT` | the two halves of a call with `--async-reap`; run time and traffic are on `EXEC_WAIT` |
| `fw_work_us` | sum over the graphs of a concurrent batch |
| `temp_c`, `lpddr5_mib`, `tpot_ms`, `tok_per_sec` | counters |
| `metadata.model` | `dense` or `lfm3`; `--profile-label` (`[A-Za-z0-9_-]`) changes it |

`--peak-bw-gbs` adds the share of a peak bandwidth that you supply.

## C API

```c
#include <stdio.h>
#include "dx_open.h"

int run_heads(const float *input, size_t input_len, float *output, size_t output_len) {
  const char *graphs[] = {"head00.dxnn", "head01.dxnn"};
  DxSession *s = dx_session_open(graphs, 2, DX_SUBMISSION_AUTOMATIC, 250);
  if (!s) {
    fprintf(stderr, "%s\n", dx_last_error());
    return 1;
  }
  uint64_t firmware_us = 0;
  DxStatus st = dx_session_run_shared_f32(s, 0, 2, input, input_len, output, output_len, &firmware_us);
  if (st != DX_STATUS_OK) {
    fprintf(stderr, "%s\n", dx_last_error());
    dx_session_close(s);
    return 1;
  }
  dx_session_close(s);
  return 0;
}
```

The library also has `DxRuntime` and `DxLlm` (`dx_llm_generate`, `dx_llm_forward`, `dx_llm_logits`, `dx_llm_set_numerics`). Panics return `DX_STATUS_INTERNAL` or null. Link `-ldx_open` (or `libdx_open.a -lm`). Another example: [`smoke.c`](../runtime/crates/dx-capi/tests/c/smoke.c).

## Python API

```python
import dx_open, numpy as np

rt = dx_open.Runtime("yolo11n.dxnn")
out = rt.run({"images": np.fromfile("inputs/images_0.bin", np.uint8)})
head8 = np.frombuffer(out["head8"], "<f4")

llm = dx_open.Llm("model/runtime", "model/build/baseline", ctx=1024)
ids = llm.generate(prompt_ids, max_new=32)
```

The module also has `dx_open.Session` (`run_f32`, `run_shared_f32`), `device_info()`, `driver_capabilities()`, `inspect(path)` and `dma_test()`.

## Rust API

```rust
let mut s = dx_rt::Session::new(&["l00_qkv.dxnn"], dx_rt::Submission::Automatic, dx_rt::DEFAULT_SPIN_US)?;
let r = s.run_f32(0, &input, &mut output)?;
```

Examples: [`bench_shared.rs`](../runtime/crates/dx-rt/examples/bench_shared.rs), [`dispatch_bench.rs`](../runtime/crates/dx-rt/examples/dispatch_bench.rs).

## SmolVLA details

- A `.obs` file (`DXVLAOB1`, [`observation.rs`](../runtime/crates/dx-llm/src/vla/observation.rs)) holds RGB camera frames in their own size, prompt token IDs, raw joint state and optional initial noise. The outputs are `NAME.actions.f32` (50 actions in dataset units), `NAME.run.txt` and `NAME.timings.csv`.
- A run first removes the earlier outputs of every observation it names. If it stops early, those are gone; to continue, name only the missing observations.
- NaN or infinity in the weights or at a graph input or output stops the run before that observation's action file is written. Files of finished observations stay.
- Exit codes: `0` no error (also when `--stop-file` ended the run early), `1` a failed `--score`, `2` an error. A usage error removes nothing, so old files stay in `--out`.
- `twoplane.txt` lists projections, one per line, that run a second time on the rounding error of their INT8 input.
- `token_embed.bf16` (vocabulary x prefix width) replaces the FP32 `token_embed` table; `host.f32` then leaves that table empty.
- Graphs from `dxcc vla-row` take INT8 rows and can be mixed with FP32-input graphs in one directory.
- `--score REF_DIR` reads `REF_DIR/score.json` (`cases`, `first_k` from 1 to 50, `tolerances` per dimension). For each case it needs `<case>.actions.f32` and `<case>.run.txt` in `REF_DIR` (FP32 reference), in `REF_DIR/rtn4` (RTN4 baseline) and in `--out`, all from the same observation, noise and steps. The score passes when the mean normalized L2 of `--out` is at most that of the baseline and it has at least as many successful cases.
- `--host-fp32 FILE` runs every projection on the host in FP32, `--vision-profile` writes times per vision kernel, and `--stop-file PATH` stops the run between observations once that file exists.
- Builds for x86-64 without AVX2 and FMA need `--allow-generic-build` or `DX_ALLOW_GENERIC_BUILD=1`.

## Migrating from C++

The tools keep the names, commands and flags of the earlier C++ runtime, and the LLM CSV has two more columns, `host_cpu_ms` and `since_prompt_ms`. The C and Rust APIs replace the C++ API (last C++ snapshot: tag `cpp-runtime-3.2.2`). Dense, vision and openpilot outputs match the C++ build byte for byte, LFM3 with `--compat-3.0`; [`parity.sh`](../tools/README.md#c-parity) compares the two.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
