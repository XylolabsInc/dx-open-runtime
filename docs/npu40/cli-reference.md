<!-- SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# CLI Reference (`npu40-rt`)

All subcommands below are implemented in `crates/npu40-cli`. Run `npu40-rt <command> --help` for generated help text.

## Backends

Commands that open a PCIe NPU card accept:

- `--device PATH`: device node path (default: `/dev/npu40_0`).
- `--mock`: use the in-memory mock device without hardware. Checks placement, memory transfers, and scheduling, but does not compute real model outputs.
- `--cpu-sim` (on `pack-llm`, `decide`, `pack-linears`, `pack-onnx`, and `smolvla`): run the exact host CPU simulator without hardware.

USB NPU stick commands (`info` with a USB device path and `npu40u-copy-check`) default to `/dev/npu40_usb0` and accept `--mock`.

Execution mode flag `--mode` (where accepted) takes one of `single`, `multi`, `global4`, or `global8`.

## Device and Diagnostics

### `info`

Show device identity and telemetry.

- `--device PATH` (default `/dev/npu40_0`, or `/dev/npu40_usb0` for a USB NPU stick)
- `--mock`, `--json`

### `npu40u-copy-check`

Run host-to-device copy and guard-byte checks on a USB NPU stick without submitting programs.

- `--device PATH` (default `/dev/npu40_usb0`)
- `--mock`

### `selftest`

Run the built-in self-test suite.

- `--device PATH` (default `/dev/npu40_0`), `--mock`

### `bench`

Benchmark an `.n40` model across execution modes, or run a raw device microbenchmark if `MODEL` is omitted.

- `[MODEL]` (optional `.n40` path)
- `--device PATH`, `--mock`, `--mode MODE`
- `--iters N` (default `50`), `--workers N` (default `4`)
- Profiling flags, `--json`

### `profile-report`

Summarize a Perfetto / Chrome Trace JSON file written by `--profile`.

- `TRACE` (path to trace JSON)
- `--top N` (default `10`), `--json`, `--out PATH`

## Inspection

### `inspect`

Inspect an `.n40` file or Hugging Face bundle directory.

- `PATH`
- `--verify-checksums`, `--json`

### `ext-inspect`

Inspect `@MMA` `xylo_ext` metadata inside an `.n40` file.

- `FILE`, `--json`

### `bundle-inspect`

Inspect and optionally verify a `.n40pack` (`N40P`) bundle.

- `FILE`, `--verify`, `--json`

## Generic Model Execution

### `run`

Load and run an `.n40` model.

- `MODEL`
- `--device PATH`, `--mock`, `--mode MODE`
- `--input PATH`: `.npy` (`f32`/`u8`), raw little-endian `f32` (`.bin`/`.f32`), or binary `P6` `.ppm` image
- `--inputs PATH,...`: repeatable or comma-separated input files for multi-input models
- `--iters N` (default `1`), profiling flags, `--json`

### `bundle-run`

Load and run a `.n40pack` bundle directly.

- `FILE`
- `--device PATH`, `--mock`, `--mode MODE`
- `--iters N` (default `5`), profiling flags, `--json`

### `pack-onnx`

Run a compiled ONNX `.n40pack` (`onnx_pack_plan.json`).

- `PACK`
- `--inputs PATH,...`: repeatable or comma-separated `.npy` (`f32`/`u8`) input files
- `--device PATH`, `--mock`, `--cpu-sim`
- `--banks N` (default `4`), `--timeout-ms MS` (default `10000`), `--no-mmap-imem`
- `--warmup N` (default `1`), `--iters N` (default `1`)
- `--out-npy PATH`: write output 0 as a float32 `.npy` file
- `--out-dir DIR`: write all outputs as `<idx>_<name>.npy`
- `--json`

## LLM, Decision, and Linear Runners

### `pack-llm`

Run a compiled `.n40pack` LLM.

- `PACK`
- `--prompt TEXT`, `--prompt-ids IDS` (comma-separated raw token IDs, overrides `--prompt`)
- `--eval-logits-out PATH`: write one little-endian `f32` logits row per prompt token
- `--prompts-file PATH`: JSON/text file of prompts for single-load batch execution
- `--mmlu-eval PATH`, `--mmlu-out PATH`, `--mmlu-require-pinned`: single-load JSONL evaluation options
- `--vision-pack PATH`, `--image PATH`, `--max-soft-tokens N`: optional vision sidecar and input image (`.ppm` or uncompressed 24/32-bit `.bmp`)
- `--audio-pack PATH`, `--audio PATH`: optional audio sidecar and input 16 kHz mono PCM16 WAV file
- `--chat`: wrap `--prompt` in the model family's chat template
- `--chat-date DATE`: pin the date used by `--chat` (for Llama 3 Instruct and Muse Glimmer)
- `--thought-stub true|false`: toggle thinking for templates that support it
- `--reasoning-effort low|medium|high|xhigh`: set reasoning effort for templates that support it (Muse Glimmer)
- `--max-tokens N` (default `32`), `--max-seq-len N` (default `2048`)
- `--prefill-overlap` (on by default), `--no-prefill-overlap`, `--prefill-overlap-lag PHASES`
- `--prefill-slots 1|2` (default `1`), `--prefill-threads 1|2` (default `1`)
- `--kv-compact`: keep a secondary compact host KV cache copy for decode
- `--ple-file PATH`: external host PLE table for Qwen4-MoE packs
- `--expert-budget-mib MIB`: memory budget for mixture-of-experts weights; when exceeded, weights stay host-mapped and move through a pool
- `--dispatch-stats`: include per-phase dispatch timing breakdowns in the report
- `--dispatch-trace FILE.jsonl`: record dispatch timings to a new JSONL file (fails if the file exists; ignored with `--cpu-sim`)
- `--device PATH`, `--mock`, `--mock-npu-us US` (with `--mock`), `--cpu-sim`
- `--banks N` (default `4`), `--json`, `--verbose`

### `decide`

Run a decision model `.n40pack` (`mobius-1`) on JSON state/question requests and output probabilities per option.

- `PACK`
- `--request PATH` or `--requests FILE` (JSON Lines; mutually exclusive with `--request` and `--json`)
- `--logits-out PATH`: write raw little-endian `f32` readout logits (`255` floats per question)
- `--device PATH`, `--mock`, `--cpu-sim`, `--banks N` (default `4`)
- `--max-seq-len N` (default `2048`), `--timeout-ms MS`, `--json`, `--verbose`

### `pack-linears`

Run a `.n40pack` containing independent linear projections listed in `linears_manifest.json`.

- `PACK`
- `--device PATH`, `--mock`, `--cpu-sim`, `--banks N` (default `4`), `--timeout-ms MS` (default `10000`)
- `--list`: print projections as JSON and exit
- `--serve`: serve framed binary requests on stdin/stdout (see [api-and-profiling.md](api-and-profiling.md#pack-linears---serve-protocol))
- `--dump-tables DIR`: write CPU-simulator tables and exit (`--cpu-sim`)
- `--name NAME`, `--input PATH`, `--output PATH`: one-shot execution with raw little-endian `f32` `[rows, K]` input and `[rows, N]` output

### `pack-probe`

Verify named `.n40pack` projections against `CpuSim`, stopping on the first mismatch or error.

- `PACK`, `--names NAME,...` (required unless `--write-placement` is used)
- `--rows N` (default `128`), `--m1-stages` (with `--rows 1`), `--repeats N` (default `1`)
- `--modes LIST` (default `seq`; comma-separated from `seq`, `split`, `split_dma`, `split_dma_read`)
- `--dma-noise-bytes N` (default `0`), `--dma-noise-reps N` (default `0`), `--scratch-bank N`
- `--reference-dir DIR`, `--write-reference`, `--dump-failed DIR`
- `--placement FILE`, `--write-placement FILE`, `--prefill-slots 1|2` (requires `--write-placement`)
- `--seed N` (default `20261219`), `--device PATH`, `--mock`, `--banks N` (default `4`), `--timeout-ms MS` (default `10000`; `5000` with `--m1-stages`), `--json`

### `pack-cores`

Run one projection repeatedly over selected program indices from a step file (`label|idx,idx,...|seconds`, with an empty index list for loaded idle). Prints one JSON line per step.

- `PACK`, `--steps FILE`, `--name NAME` (default `lm_head`)
- `--device PATH`, `--mock`, `--banks N` (default `4`), `--timeout-ms MS` (default `5000`)

## Bundle Directory and Policy Runners

### `llm`

Run autoregressive text decoding from a Hugging Face bundle directory.

- `--model DIR` (or positional bundle directory)
- `--prompt TEXT`, `--prompt-ids FILE` (whitespace/comma-separated integers or JSON `{"ids": [...]}`)
- `--eval-logits-out FILE` (with `--prompt-ids`), `--ignore-eos`
- `--vision-pack PATH`, `--image PATH`, `--max-pixels N`
- `--audio-pack PATH`, `--audio PATH`
- `--max-new N` (alias `--max-tokens`, default `16`), `--temperature F` (default `0.0`), `--probe-kv`
- `--device PATH`, `--mock`, `--mode MODE`, profiling flags, `--json`

### `vlm`

Run a vision-language model bundle directory (auto-detects Qwen2-VL, Qwen2.5-VL, or Qwen3-VL).

- `--model DIR`, `--image PATH` (repeatable; omit for synthetic image)
- `--prompt TEXT`, `--system TEXT`, `--max-new N` (default `32`), `--temperature F` (default `0.0`), `--ignore-eos`
- `--device PATH`, `--mock`, `--mode MODE`, profiling flags, `--json`

### `asr`

Run audio-language/ASR transcription from a bundle directory.

- `--model DIR`, `--audio PATH` (WAV PCM16 or F32; omit for synthetic tone), `--language TEXT`
- `--max-new N` (default `64`)
- `--device PATH`, `--mock`, `--mode MODE`, profiling flags, `--json`

### `smolvla`

Run the SmolVLA robot policy (`lerobot/smolvla_base`): 1 to 3 camera frames, a task string, and joint positions in; 50 actions out.

- `PACK`
- `--host PATH` (`smolvla_host.safetensors`), `--tokenizer PATH`, `--stats PATH` (`meta/stats.json`)
- `--task TEXT`, `--image PATH` (repeatable, 1 to 3 frames: `.png`, `.jpg`, `.ppm`, `.bmp`), `--state F,F,...`
- `--noise PATH` (50 × 32 raw little-endian `f32`), `--seed N` (default `0`)
- `--requests FILE` (JSON Lines: `id`, `task`, `images`, `state`, optional `noise`)
- `--steps N` (default `10`), `--out PATH` (default stdout)
- `--record PATH` (record linear calls and results), `--replay PATH` (replay and compare bit for bit)
- `--device PATH`, `--mock`, `--cpu-sim`, `--timeout-ms MS` (default `10000`)

`scripts/smolvla_host_file.py` builds `smolvla_host.safetensors` from a checkpoint's `model.safetensors`:

```sh
python3 scripts/smolvla_host_file.py model.safetensors smolvla_host.safetensors
```

## Profiling Flags

Accepted by `run`, `bench`, `bundle-run`, `llm`, `vlm`, and `asr`:

| Flag | Effect |
| --- | --- |
| `--profile TRACE_JSON` | Export Perfetto / Chrome Trace Event Format JSON |
| `--profile-summary` | Print the summary table after the run |
| `--profile-json SUMMARY_JSON` | Write the profile summary as JSON |
| `--profile-interval-ms MS` | Telemetry polling interval in ms (default `500`; `0` disables polling) |
| `--profile-top N` | Number of slowest subgraphs in the summary (default `10`) |

## Environment Variables

Only variables read by the source code are listed:

| Variable | Effect |
| --- | --- |
| `NPU40_DMA_CHUNK_BYTES` | Decimal byte size for DMA transfer chunks on Linux (at least one system page) |
| `NPU40_NO_CHUNKED_POLL=1` | Used by the `dma_bw` example to pin each buffer as a single registration |
| `NPU40_OUT_LINEAR` | When set, disables tiled-64 output unpacking in `npu40-rt` |
| `NPU40_PROFILE_STAGES=1` | Enables per-stage timing counters printed by `bench` |
| `NPU40_DYN_REG_BASE` | Override dynamic parameter base address (hex; `0` or `none` disables) in `llm` |
| `NPU40_ID2_IS_CACHE_POS` | Treat dynamic parameter ID 2 as cache position in `llm` |
| `NPU40_KV_TOUCH=0` | Disable host KV-cache prefetch during decode polling (on by default) |
| `NPU40_MOE_CHAIN=0` | Disable chained mixture-of-experts dispatches |
| `NPU40_MOE_GROUP_IO=0` | Disable grouped transfers for mixture-of-experts layers |
| `NPU40_MOE_PROGRAM_MIB=N` | Limit extra memory in MiB kept for mixture-of-experts programs (`0`/`off` disables) |
| `NPU40_PREFILL_SLOT_DEFER=1` | Defer output downloads to overlap with `--prefill-slots 2` |
| `NPU40_CACHE_DIR` | Default cache root for `scripts/run-hf.sh` |
| `NPU40_RT` | Explicit `npu40-rt` binary path for `scripts/run-hf.sh` |
