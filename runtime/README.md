<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime

Rust workspace running DXNN v9 models on DX-M1 over `/dev/dxrt0` with [`dxm1-open 3.2.2`](https://github.com/XylolabsInc/dx-open-driver) (3.0.0 and 3.1.0 also work) and firmware 2.7.6. Builds `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_pack`, `dx_open_prof`, `libdx_open`, and Python `dx_open`.

## Build

Rust 1.100+:

```sh
cargo build --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
/tmp/dx-build/release/dx_open_rt --caps
```

`/tmp/dx-build/release/` holds `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_pack`, `dx_open_prof`, `libdx_open.so`, and `libdx_open.a`; C header: [`crates/dx-capi/include/dx_open.h`](crates/dx-capi/include/dx_open.h), C++20 profiler header: [`include/dx_profiler.hpp`](include/dx_profiler.hpp). x86-64 builds target `x86-64-v3` (AVX2/FMA, [`.cargo/config.toml`](../.cargo/config.toml)); set `RUSTFLAGS="-C target-cpu=native"` for local ISA (equivalent to C++ `DX_OPEN_NATIVE=ON`, same logits; on Ryzen 5 9600X AVX-512: -5 ms LFM3 prefill, -0.3 ms SmolLM2 TPOT). Raspberry Pi 5: `--target aarch64-unknown-linux-gnu`.

Python module (Python 3.11+):

```sh
pip install maturin
maturin build --profile release-unwind -m runtime/crates/dx-python/Cargo.toml -o /tmp/dx-build/wheels
pip install /tmp/dx-build/wheels/dx_open-*.whl
```

Offline tests (C/Python device tests take paths from their file headers):

```sh
cargo test --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
```

| Crate | Contents |
| --- | --- |
| `dx-uapi` | Driver ABI mirror (legacy messages + execution ABI 3/4); `os` isolates OS and device `unsafe` calls (`dx-llm` SIMD and `dx-capi` also use `unsafe`). |
| `dxnn` | DXNN v9 container, JSON header subset, tensor encodings (`align_unit` 16 to 64). |
| `dx-rt` | `Session` (resident multi-graph arena; 1 MiB coherent DMA window when I/O fits, registered buffers otherwise; `run_f32_with`, `run_raw_with`, `run_shared_f32`, `run_batch_raw_with`) and `Runtime` (single model, named buffers). |
| `dx-pack` | Zero-copy `mmap` `.dxpack` (`DXPK` v1) loader, `.dxnn` `xylo_ext` reader, single-copy LPDDR5 `SharedWeightPlanner`, ABI 4 `ExecChainScheduler`, declarative `PrePostProcessor`, `HybridGraphExecutor`, `DeclarativeModelConfig`. |
| `dx-profiler` | Perfetto / Chrome Trace JSON exporter (`M`/`X`/`C` spans separating NPU `fw_us`, `ioctl_us` gaps, host CPU ops, and counters) and LPDDR5 roofline / hotspot analyzer; mirrored for C++20 callers in [`include/dx_profiler.hpp`](include/dx_profiler.hpp). |
| `dx-llm` | Decoders, host math, sampling, prompt driver. |
| `dx-cli` | `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_pack`, `dx_open_prof`. |
| `dx-capi` | C ABI (`libdx_open`, cbindgen header). |
| `dx-python` | Python `dx_open` module (pyo3). |

## Device

```sh
/tmp/dx-build/release/dx_open_rt --info
/tmp/dx-build/release/dx_open_rt --caps
/tmp/dx-build/release/dx_open_rt --dma-test
```

On device-wide `EIO` after a firmware timeout, close all clients and run `sudo dx_open_rt --recover [DEVICE]` (default `/dev/dxrt0`, issues `DXRT_CMD_RECOVERY` to reset DMA channels and reboot firmware, then prints firmware version; refuses if open holders are visible unless `--force`; do not reload `dxrt_driver`). Details: [troubleshooting.md](../docs/troubleshooting.md#recover-a-fenced-device).

## Vision and openpilot

Inputs are contiguous raw tensor files named `<tensor>_<frame>.bin` starting at frame `0`.

```sh
/tmp/dx-build/release/dx_open_rt --inspect model.dxnn
/tmp/dx-build/release/dx_open_rt --model model.dxnn --inputs inputs --outputs outputs --frames 5 --bench 100
```

Examples:

```sh
# ResNet-50 / MobileNetV2 / YOLO11n
python3 examples/vision.py prepare yolo sample.jpg inputs/images_0.bin
/tmp/dx-build/release/dx_open_rt --model yolo11n.dxnn --inputs inputs --outputs outputs
python3 examples/vision.py detect sample.jpg outputs/head8_0.bin outputs/head16_0.bin outputs/head32_0.bin

# openpilot (models from https://huggingface.co/Xylolabs/openpilot-DEEPX)
python3 examples/openpilot.py prepare driving driving.npz inputs --frames 5
/tmp/dx-build/release/dx_open_rt --model driving_supercombo.dxnn --inputs inputs --outputs outputs --frames 5
python3 examples/openpilot.py decode driving outputs/outputs_0.bin
```

## LLM decoding

Projections and LM-head shards stay resident in DX-M1 LPDDR5 (`NPU 1 / CPU 0`); embeddings, norms, RoPE, FP32 KV-cache attention, ShortConv, SwiGLU, and sampling run on host CPU.

```sh
# LiquidAI/LFM3-1.7B (weights: https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX)
/tmp/dx-build/release/dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --prefill --spin-us 2000 --output results

# SmolLM2-135M / Qwen3-0.6B, and dims.txt + zoo.txt packs
/tmp/dx-build/release/dx_open_llm --pack model/runtime --graphs model/build/baseline \
  --ids prompt.ids --max-new 32 --ctx 2048 --output results

# zoo.txt pack with 16-row prefill graphs (Qwen3, Qwen2.5, Llama-3.2, MiniCPM5, LFM2.5)
/tmp/dx-build/release/dx_open_llm --pack model/pack --graphs model/graphs \
  --prefill --prefill-dir model/prefill_s16 --ids prompt.ids --ctx 512 --max-new 128 \
  --fast --fast-math --threads 6 --output results

# Text prompt through the Python module
python3 examples/generate.py model/runtime model/build/baseline --prompt 'The capital of France is'
```

`--ids` reads prompt token IDs from line 1 (line 2 = reference continuation for `--trace`). Outputs: `<stem>.tokens`, `<stem>.csv` (`wall_ms`, `npu_ms`, `runtime_ms`, `head_ms`, `host_cpu_ms`), and `<stem>.logits.f32` (`--trace`). `host_cpu_ms` sums CPU time across all process threads via `CLOCK_PROCESS_CPUTIME_ID` (including spin workers).

Common flags:

- `--fast`: require execution ABI 3 (default probes).
- `--spin-us N`: completion spin budget in µs (`0..2000`, default `250`; on 3.1.0+ use `>=` longest graph time, e.g. `2000`, for reply-slot polling).
- `--no-batch`: run LM-head shards serially instead of 3-core `EXEC_BATCH`.
- `--verify-shared-weights` or `DX_VERIFY_SHARED_WEIGHTS=1` checks shared weights after load and at exit in `dx_open_llm` and `dx_open_vlm`. Sessions without a mapped window also check after each prompt.
- `--plan` prints the LFM3 inference graph count and LPDDR5 footprint without opening `/dev/dxrt0`. It honors `--prefill`, the submission mode and the same fused and tiled graph selection as inference.
- `--trace` / `--continuation-only`: teacher-forced logit dump; `--ref-topk DIR` scores against `DIR/<stem>.lp16` (FP16 log-softmax) + `.arg` (i32 argmax) and writes `<stem>.stats` (rows, KL sum, top-1, NLL sum).
- `--prefill`: load `pXX_*` prefill graphs (LFM3: 32 or 128 rows; dense: `pXX_{qkv,o,mlp_in,mlp_out}`, any row count `> 1`); CSV writes one `first` row for the prompt. With `--trace --continuation-only`, only the prompt runs through prefill.
- `--prefill-dir DIR`: dense packs; read `pXX` from `DIR` (implies `--prefill`). Swaps prefill+head and decode banks if combined footprint exceeds ~3.82 GiB.
- `--ignore-eos` (`--fixed-length`): keep decoding past EOS tokens.
- `--fp32 layers.f32`: host FP32 reference instead of NPU graphs (`--lfm3`).
- `--temperature T --seed S`: sampling (`0` = greedy; seeded runs match 3.0 C++).
- `--compat-3.0`: LFM3 3.0 C++ host math (f64 attention, libm `exp` SwiGLU; C `dx_llm_set_numerics`, Python `Llm(..., numerics="compat-3.0")`).
- `--fast-math`: fused tree-reduced host sums and polynomial `exp` (LFM3: f32 norms); faster, differs in rounding. Leaves KV cache in FP32.
- `--kv-dtype fp32|bf16|int8`: host KV-cache precision for dense decoders (default `fp32`). `bf16` and `int8` (`SpinKvPool`) are experimental opt-in modes pending full-vocab KL verification versus FP32 on DX-M1 (`--lfm3` supports `fp32` only).
- `--async-reap`: opt-in adaptive `EXEC_SUBMIT`/`EXEC_WAIT` reaping on `dxm1-open 3.2+` (off by default; default stays synchronous `EXEC_SYNC`/`EXEC_BATCH`).
- `--threads N`: parallelize attention heads (`>= 64` live positions dense, `>= 4` LFM3) and `--prefill` scaling, SwiGLU, INT8 quant, FFN slice sums, and LFM3 mixers; bit-exact.
- `--profile TRACE.json` / `--profile-summary` / `--profile-json SUMMARY.json` / `--profile-label LABEL` / `--peak-bw-gbs GB/s`: export Chrome Trace / Perfetto JSON separating single-op NPU firmware spans, driver/IRQ ioctl gaps (timestamps and durations captured strictly at the driver ioctl boundaries for `EXEC_SYNC`/`EXEC_BATCH`, excluding host fill/read and completion parsing; under `--async-reap`, `EXEC_SUBMIT` and `EXEC_WAIT` export as two separate spans at their measured timestamps without a fabricated `npu_fw` start slice, firmware duration and traffic metadata attach once to `EXEC_WAIT`, their sum gives aggregate ioctl duration, `wall_bw_gbs` divides by the elapsed `EXEC_SUBMIT` start to `EXEC_WAIT` end interval, and the async driver/IRQ gap is reported as `n/a`), concurrent `EXEC_BATCH` wall spans with summed member work (`fw_work_us`, gap reported as `n/a`; serial fallbacks emit individual single-op spans), host CPU ops, and telemetry counters (`temp_c`, `lpddr5_mib`, `tpot_ms`, `tok_per_sec`), and print or save the achieved LPDDR5 bandwidth and top-10 hotspot summary (zero clock calls and zero timing-state writes when omitted; defaults `metadata.model` to `"dense"` or `"lfm3"` without copying `--pack` paths, accepts an explicit `[A-Za-z0-9_-]` label via `--profile-label`, and omits `% peak` unless `--peak-bw-gbs` provides a measured reference peak). Offline inspection: `dx_open_prof report TRACE.json [--peak-bw-gbs GB/s]` or `python3 tools/dx_profile_report.py TRACE.json [--peak-bw-gbs GB/s]`.

Weight sharing assumes that each graph writes only to its declared I/O and
activation arena. The runtime passes the graph commands to firmware without
checking their write addresses. `--verify-shared-weights` uses `READ_MEM` to
report regions, payload bytes, matches and mismatches for the pack you run.
The mapped execution window takes exclusive use of the device and blocks
`READ_MEM`. The fast path checks after upload before mapping and again on a
fresh device file after closing the session. A mismatch exits with an error.
Checks confirm the shared bytes at those checkpoints, so a graph can change
and restore bytes between checks without detection. Set `DX_NO_WEIGHT_SHARE=1`
to allocate a separate weight region per graph.

### Pack layouts

| Family | Files |
| --- | --- |
| LFM3 (`--lfm3`) | `layout.txt`, `embed.bf16`, `host.f32`, `scales.f32`, `tokenizer.json`, `chat_template.jinja`, `graphs/*.dxnn` (18 shared-input head shards). Optional: `lXX_down` (`x0`/`x1`), `lXX_downA`/`lXX_downB` host-summed pairs, `pXX_{operator_in,operator_out,gate_up,down}` prefill, fused `lXX_ffn` (replaces `gate_up`+`down`), fused `lXX_conv` (replaces `operator_in`+`operator_out`, host keeps 6 prior `B*x` rows; fused disables pairs). Prefill tiles `pXX_KIND_tT_J` (`J = 0..T-1`) batch across 3 cores and may take INT8 `FORMATTED` input behind a CPU `Cast`; `pXX_ffn_tT_J` + `pffn_manifest.json` (`inv_x`, `k`) run two-plane fused prefill FFN. Optional `prefill_scales.f32`. |
| SmolLM2 / Qwen3 | `dims.txt`, `embed_head.f16`, `norms.f32`, `qkv_scales.f32`, `balanced.f32`, `rotary.f32`, `tokenizer.json`, `lNN_{qkv,o,mlp_in,mlp_out}.dxnn`, `headNN.dxnn`. Optional fused graphs: per-layer `lNN_ffn.dxnn` (`DENSE_NO_FUSED=1` disables), `lNN_shortconv.dxnn` (`DX_NO_SHORTCONV=1` disables), `lNN_mega.dxnn`/`lNN_conv_mega.dxnn` (`DX_NO_MEGA=1` disables; `DX_MEGA_HOST_BIAS=1` applies host `qkv_bias.f32`), `chains.txt` (`DX_NO_CHAIN=1` disables), and fused LM head (`DX_NO_FUSED_HEAD=1` disables). |
| `zoo.txt` packs | As above without `qkv_scales.f32`, plus `zoo.txt` (ShortConv width and layer kinds) and `head_scale.f32`; `qkv_bias.f32` (Qwen2.5), `short_conv.f32` (LFM2.5). Llama-3.2 and MiniCPM5 extrapolate `rotary.f32` frequencies up to `--ctx 4096`. |
| Dense extras | `outlier_k.txt` (`k <= 16`) + `down_wt.bf16`: top-`k` scaled `mlp_out` channels zeroed on NPU and added on host in decode/prefill (skipped in fused `lNN_ffn`). `balanced_prefill.f32` overrides `pXX` scales. Last prefill row runs decode head + `head_scale.f32`. |

### Host math

Every reduction accumulates 16 lanes in index order (tail in lane 0, summed from lane 0); dense decoders fuse FMA in RoPE, value sums, and dot tails. This matches `cpp-runtime-3.0.0` built with `-DDX_OPEN_NATIVE=ON` on GCC 15.2 / Zen 5 (AVX-512) bit for bit on any CPU (glibc libm reference; musl libm can differ in last bits). KV caches are head-major.

LFM3 default (S2 numerics): f64 non-fused norms, f32 4-head GQA with 8 fused score lanes, 8-wide Cephes `exp` in softmax/SwiGLU (`--compat-3.0` restores 3.0 f64 attention + libm SwiGLU). Env vars: `LFM3_NO_PREFILL=1`, `LFM3_NO_PAIR=1`, `LFM3_NO_FUSED=1`, `LFM3_NO_FUSED_CONV=1`, `LFM3_NO_SHORTCONV=1`, `LFM3_NO_MEGA=1`, `LFM3_NO_CHAIN=1`, `LFM3_SHORTCONV_POST_NORM=1` (apply host post-op RMSNorm to fused ShortConv outputs), `LFM3_PF_TILE_SPEC` (default `operator_in:2,gate_up:3,down:2,ffn:3`), `LFM3_TILE_SPEC` (off by default: INT8 decode is DRAM-bound), `LFM3_NO_TILES=1`, `LFM3_PF_FFN_SERIAL=1`, `LFM3_PREFILL_SCALES`.

## C API

```c
#include "dx_open.h"

const char *graphs[] = {"head00.dxnn", "head01.dxnn"};
DxSession *s = dx_session_open(graphs, 2, DX_SUBMISSION_AUTOMATIC, 250);
if (!s) fprintf(stderr, "%s\n", dx_last_error());
uint64_t firmware_us;
dx_session_run_shared_f32(s, 0, 2, input, input_len, output, output_len, &firmware_us);
dx_session_close(s);
```

Also exposes `DxRuntime` and `DxLlm` (`dx_llm_generate`, `dx_llm_forward`, `dx_llm_logits`, `dx_llm_set_numerics`). Panics return `DX_STATUS_INTERNAL` or null. Link `-ldx_open` (or `libdx_open.a -lm`). Smoke test: [`tests/c/smoke.c`](crates/dx-capi/tests/c/smoke.c).

## Python API

```python
import dx_open, numpy as np

rt = dx_open.Runtime("yolo11n.dxnn")
out = rt.run({"images": np.fromfile("inputs/images_0.bin", np.uint8)})
head8 = np.frombuffer(out["head8"], "<f4")

llm = dx_open.Llm("model/runtime", "model/build/baseline", ctx=1024)
ids = llm.generate(prompt_ids, max_new=32)
```

Also exposes `dx_open.Session` (`run_f32`, `run_shared_f32`), `device_info()`, `driver_capabilities()`, `inspect(path)`, `dma_test()`.

## Rust API

```rust
let mut s = dx_rt::Session::new(&["l00_qkv.dxnn"], dx_rt::Submission::Automatic, dx_rt::DEFAULT_SPIN_US)?;
let r = s.run_f32(0, &input, &mut output)?;
```

Examples: [`crates/dx-rt/examples/bench_shared.rs`](crates/dx-rt/examples/bench_shared.rs), [`crates/dx-rt/examples/dispatch_bench.rs`](crates/dx-rt/examples/dispatch_bench.rs) (`cargo run --release --example dispatch_bench -- --spin-us 2000 graph.dxnn...`).

## `dx_open_vlm`

Runs VLM text decoders (`dims.txt`: `kind qwen3`, `qwen35`, `gemma4`) with projections/head on DX-M1 and embeddings, norms, RoPE, attention/DeltaNet state, and activations on host ([vlm-and-prefill.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/vlm-and-prefill.md)).

```sh
/tmp/dx-build/release/dx_open_vlm --pack qwen35/pack --graphs qwen35/graphs --ids prompt.ids \
  --prefill --threads 4 --max-new 128 --output results
```

- `--prefill` (`--threads N`): loads `prefill.txt`, plus `prefill128.txt` (128-row projections + fused FFN) in the same session when present.
- `--prefill-split-rows T`: dual-set Qwen chunking (default `64`; 128-token chunks use 128-row graphs, tail `< T` uses 16-row; `0` = 128-only, `129` = 16-only).
- `--prefill-reference`: token-by-token Qwen prompt mixers (matches legacy C++ Qwen3.5).
- `--prefill-chunked`: 16-row DeltaNet mixer tiles for Qwen3.5 (off by default due to last-bit tie flips; Qwen3 uses exact batched attention).
- `--outliers`: host BF16 outliers from `outliers.txt` + `outliers_wt.bf16`.
- `ffn.txt` (`lLL_ffn D F`, disabled by `--no-fused-ffn`): per-layer fused FFN taking raw f32 norm output. `graph_map.txt` (`NAME FILE [BITS]`): graph overrides.
- `--trace [--continuation-only]` (`--ref DIR` scores against `NAME.lp16` + `.arg` into `NAME.stats`), `--fp32 dense.bf16` (host BF16 check), `ZOO_ZERO=1` / `ZOO_SHIFT=c` / `ZOO_SHIFT_ON=PATTERN`.

At `17cf5df` (`dxm1-open 3.2.2`), logits and greedy tokens matched C++ `dx_open_vlm` (`cpp-runtime-3.2.2`, GCC 15.2 `-O3 -march=native -fopenmp`, Zen 5) on Qwen3.5-0.8B (decode and `--prefill`), Qwen3-VL-2B text (with/without `--outliers`), and Gemma-4-E2B.

Driver probes `chain_test`, `map_probe`, and `dispatch_bench` ([tools/README.md](../tools/README.md#dx-m1-dispatch-benchmark)) call `dxm1-open 3.2` ABI 4 (`FAST_CAPS_V2`, `EXEC_SUBMIT`/`EXEC_WAIT`, `EXEC_CHAIN`) via `dx_uapi::Device`; `Session` defaults to synchronous execution (`EXEC_SYNC`/`EXEC_BATCH`, opt-in `--async-reap`) and uses the `FAST_CAPS_V2` window (up to 4 MiB) when available.

## `dx_open_vla`

Runs SmolVLA action chunks (`vla.txt`: `model smolvla`) with the projections as DX-M1 row graphs (`prefill.txt`) and image resizing, attention, norms, activations, state normalization and the flow-matching loop on host.

```sh
/tmp/dx-build/release/dx_open_vla --pack smolvla/pack --graphs smolvla/graphs --obs obs/*.obs --out actions
/tmp/dx-build/release/dx_open_vla --score smolvla/eval --out actions
```

- Each `DXVLAOB1` `.obs` file holds RGB camera frames at native size, prompt token IDs, the raw joint state and optional initial noise ([`observation.rs`](crates/dx-llm/src/vla/observation.rs)). Output: `NAME.actions.f32` (50 actions in dataset units), `NAME.run.txt` and `NAME.timings.csv`.
- `twoplane.txt` in the pack (one op name per line) runs those projections twice, on the INT8 input and its residual, and sums the results.
- `token_embed.bf16` (vocabulary x prefix width, BF16), when present, replaces the FP32 `token_embed` table, which `host.f32` then holds empty.
- Graphs re-emitted by `dxcc vla-row` take FORMATTED INT8 rows, which the host encodes with each graph's own input constants (`rmap_info.vla_input`); a two-plane graph takes a coarse and a residual plane in one call. FP32-input graphs in the same folder keep working, and the runtime picks the input form per graph.
- `--score REF_DIR` compares against `REF_DIR/score.json` (`first_k`, per-joint tolerances); `--host-fp32 FILE` runs every projection in host FP32; `--vision-profile` writes per-kernel vision timings; `--stop-file PATH` ends a run between observations.
- x86-64 builds without AVX2 and FMA refuse to run unless `--allow-generic-build` or `DX_ALLOW_GENERIC_BUILD=1` is given.

## Parity with 3.0

Compared against `cpp-runtime-3.0.0` (`-DDX_OPEN_NATIVE=ON`, GCC 15.2) on AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic), DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), FW 2.7.6, `dxm1-open 3.0.0`, `3.1.0`, and `3.2.2`:

- Vision/openpilot (ResNet-50, MobileNetV2, YOLO11n, both openpilot models): byte-identical over 5 to 40 frames; frame times within ~2% noise.
- Dense LLMs (SmolLM2-135M, Qwen3-0.6B, Qwen2.5-0.5B/1.5B, Llama-3.2-1B, MiniCPM5-1B, LFM2.5-1.2B) and LFM3-1.7B `--compat-3.0`: byte-identical teacher-forced logits, 128 greedy tokens, and seeded sampling.
- LFM3-1.7B default (S2 numerics): byte-identical to the S2 LFM3 runtime across decode, `--prefill` (including 128-row), fused `lXX_ffn`, 1/4 threads, and `target-cpu=native` (not byte-identical to 3.0).

Paired timing on `dxm1-open 3.2.2` (alternated in one lock hold, 128 prompt / 128 decode tokens; C++ ref = 3.0 for SmolLM2/Qwen3, S2 runtime for LFM3):

| Measurement | C++ reference | Rust |
| --- | ---: | ---: |
| SmolLM2-135M TPOT | 12.03 ms | 11.74 ms |
| Qwen3-0.6B TPOT | 27.35 ms | 27.11 ms |
| Qwen3-0.6B TPOT, Rust with `--threads 4` | 28.03 ms | 26.30 ms |
| LFM3-1.7B S2 TPOT | 53.56 ms | 53.55 ms |
| LFM3-1.7B S2 TTFT (`--prefill`) | 423.5 ms | 422.1 ms |

## Migrating from 3.0

Binary names, commands, and flags stay the same; builds move to `/tmp/dx-build/release/`; LLM CSV gains `host_cpu_ms` and `since_prompt_ms`. The C ABI and Rust crates replace the C++ API (archived at tags `cpp-runtime-3.0.0` and `cpp-runtime-3.2.2`).
