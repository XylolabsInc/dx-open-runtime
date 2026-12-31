<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# C API, Server Protocol, and Profiling

## C Library (`libnpu40_open_rt`)

`runtime/crates/npu40-ffi` builds `libnpu40_open_rt` (`cdylib`, `staticlib`, and `rlib`). Its header is `runtime/crates/npu40-ffi/include/npu40_open_rt.h`. Build and install it with `./scripts/npu40/install.sh --with-ffi`.

### Status Codes and Core Modes

`Npu40OpenStatus`:

- `NPU40_OPEN_OK = 0`
- `NPU40_OPEN_ERR_NULL_PTR = -1`
- `NPU40_OPEN_ERR_INVALID_ARG = -2`
- `NPU40_OPEN_ERR_IO = -3`
- `NPU40_OPEN_ERR_RUNTIME = -4`
- `NPU40_OPEN_ERR_BUF_TOO_SMALL = -5`

`Npu40OpenCoreMode`:

- `NPU40_OPEN_MODE_AUTO = 0`
- `NPU40_OPEN_MODE_SINGLE = 1`
- `NPU40_OPEN_MODE_MULTI = 2`
- `NPU40_OPEN_MODE_GLOBAL4 = 3`
- `NPU40_OPEN_MODE_GLOBAL8 = 4`

### Functions

| Function | Purpose |
| --- | --- |
| `npu40_open_rt_version()` | Static NUL-terminated library version string |
| `npu40_open_rt_last_error()` | Thread-local error message from the last failed call |
| `npu40_open_rt_inspect_n40(path, verify_checksums, out_info)` | Read `.n40` metadata into `Npu40OpenN40Info` without opening hardware |
| `npu40_open_rt_open_mock()` | Open an in-process mock runtime handle |
| `npu40_open_rt_open_device(device_path)` | Open a Linux device handle (for example `/dev/npu40_0`) |
| `npu40_open_rt_close(rt)` | Close and release a runtime handle |
| `npu40_open_rt_telemetry(rt, out_tel)` | Read device or mock telemetry into `Npu40OpenTelemetry` |
| `npu40_open_rt_load_model(rt, n40_path, core_mode)` | Load an `.n40` model under the requested `Npu40OpenCoreMode` |
| `npu40_open_rt_unload_model(model)` | Unload a model and release its device allocation |
| `npu40_open_rt_input_count(model)` / `npu40_open_rt_input_len(model, input_index)` | Input count and logical `float` element count |
| `npu40_open_rt_output_count(model)` / `npu40_open_rt_output_len(model, output_index)` | Output count and logical `float` element count |
| `npu40_open_rt_infer_f32(model, input, input_len, output, output_cap, out_written)` | Synchronous single-input, single-output `float` inference |
| `npu40_open_rt_infer_f32_multi(model, input, input_len, outputs, output_caps, num_outputs, out_written)` | Synchronous single-input, multi-output `float` inference |
| `npu40_open_rt_infer_multi_f32(model, inputs, input_lens, num_inputs, outputs, output_caps, num_outputs, out_written)` | Synchronous multi-input, multi-output `float` inference |
| `npu40_open_rt_profile_start(rt, interval_ms)` | Enable profiling (`interval_ms = 0` disables telemetry polling) |
| `npu40_open_rt_profile_stop(rt)` | Stop profiling and telemetry polling, keeping captured data |
| `npu40_open_rt_profile_export_trace(rt, out_path)` | Write captured Perfetto / Chrome Trace Event Format JSON |
| `npu40_open_rt_profile_summary_json(rt, top_n)` | Allocate a JSON summary string |
| `npu40_open_rt_free_string(ptr)` | Free a string returned by `npu40_open_rt_profile_summary_json` |

Struct definitions (`Npu40OpenTelemetry` and `Npu40OpenN40Info`) are in `runtime/crates/npu40-ffi/include/npu40_open_rt.h`.

## `pack-linears --serve` Protocol

`npu40-rt pack-linears PACK --serve` answers framed requests over `stdin` and `stdout`. All integers are little-endian `u32` and all tensor values are little-endian `f32`.

| Message | Layout |
| --- | --- |
| Projection request | `b"LNRQ"`, `name_len`, UTF-8 `name`, `rows`, `k`, then `rows * k` `f32` values |
| Projection reply | `b"LNRS"`, `rows`, `n`, then `rows * n` `f32` values |
| Error reply | `b"LNER"`, `msg_len`, UTF-8 error message |
| List request | `b"LNRQ"`, `0` (zero-length name) |
| List reply | `b"LNLS"`, `json_len`, UTF-8 JSON array of projections |

Send one request, flush, and read the reply before sending the next. Unknown projection names or mismatched `k` return `LNER` and keep the server running. A bad tag, a name longer than `4096` bytes, an impossible size, or a truncated stream stops the process.

## Rust Profiler API (`npu40-prof`)

```rust
let prof = npu40_prof::Profiler::new(npu40_prof::ProfilerConfig::default());
let rt = npu40_rt::Npu40Runtime::open_mock().with_profiler(prof.clone());
prof.start_telemetry(rt.device().clone());
// load models and run inference
prof.stop_telemetry();
prof.write_chrome_trace("trace.json")?;
let summary = prof.summarize(10);
```

When profiling is disabled, `TraceGuard` hooks do not record spans or allocate.

Traces written by `--profile` or `write_chrome_trace` use Chrome Trace Event Format (`X` duration spans, `M` metadata, `C` counter tracks) and can be opened in `ui.perfetto.dev` or `chrome://tracing`. Re-analyze a saved trace with:

```sh
npu40-rt profile-report trace.json --top 10
npu40-rt profile-report trace.json --json --out report.json
```

The summary aggregates duration spans, latency percentiles, host operator breakdowns, and telemetry samples collected during the run.

## Multi-Device Mesh Module

The Rust crate `npu40-ext` exposes `npu40_ext::mesh` (`MeshCoordinator`, `MeshPlan`, `CardPartition`, `MeshCollectiveInput`, `MAX_MESH_CARDS`). It is exported as a library module; no CLI command or model runner in this repository uses it.
