<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Device interface

## Run without a card

`dx_open_llm_sim`, `dx_open_vlm_sim`, `dx_open_vision_sim`, `dx_open_whisper_sim` and `dx_open_pack_sim` run their runtime tools on the [compiler simulator](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/simulator.md). Build them from the `sim/` workspace with Rust 1.101 or newer. They take the usual options, except profiling.

```sh
cargo build --release --manifest-path sim/Cargo.toml --target-dir /tmp/dx-build
/tmp/dx-build/release/dx_open_llm_sim --pack PACK/pack --graphs PACK/graphs --ids prompt.ids --output out --max-new 16
```

Runs are slow, and their NPU times are estimates. An unsupported graph, or a read of device memory that the run never wrote, stops with an error that names the graph and the command. The simulator cannot tell whether a graph would hang the card. `DX_SIM_THREADS` limits the graphs computed in parallel (default: the number of host CPUs). The simulated device memory takes up to 4 GiB of RAM on top of the model's host data.

### Compare with a card run

`tools/check_pack.py` checks a pack before it goes on a card. It fails if the simulator refuses a graph or a logit is not finite. With `--card` it also compares every logit with a recorded run, and with `--ref` it scores the pack against FP32 references and applies your limits:

```sh
python3 tools/check_pack.py PACK
python3 tools/check_pack.py PACK --card RECORDED_OUTPUT
python3 tools/check_pack.py PACK --ref FP32_REFERENCES --max-kl 0.05
```

Two runs give the same logits only with the same host arithmetic. `dx_open_llm` and `dx_open_vlm` write theirs to `run.json` in the output folder (not yet for `--embed` or Ling-3.0 packs), and `--card` reads it from there:

| Field | Meaning |
| --- | --- |
| `numerics` | `fast` with `--fast-math`, else `default` or `compat-3.0` |
| `kv_dtype`, `prefill` | KV cache format, `--prefill` or `--prefill-dir` given or not |
| `device` | `card` or `simulated` |
| `arch`, `libm` | CPU architecture, and a mark for how the C library rounds `exp` and `tanh` |

Without `--fast-math`, `dx_open_vlm` takes `exp` and `tanh` from the C library, and glibc versions round them differently. Compare logits only between runs with the same `libm` value.

## Submission paths

| Option | Rust `Submission` | Driver calls |
| --- | --- | --- |
| none | `Automatic` | ABI 3 if the driver has it, else as `--v2` |
| `--fast` | `Fast` | ABI 3 only: `FAST_CAPS`, `FAST_PLAN`, then `EXEC_SYNC` or `EXEC_BATCH` |
| `--v2` | `Combined` | `WRITE_INPUT_DMA_CH0`, `READ_OUTPUT_DMA_CH0` |
| `--split` | `Split` | `WRITE_MEM`, `NPU_RUN_REQ`, `READ_OUTPUT_DMA_CH0` |

ABI 3 needs 4 KiB host pages. The legacy calls all go through `DXRT_IOCTL_MESSAGE`. ABI 4 (driver 3.2 and newer) adds `FAST_CAPS_V2`, `EXEC_CHAIN` for `Session::run_chain`, and `EXEC_SUBMIT` and `EXEC_WAIT` for `--async-reap` (`Session::set_async_reap(true)`). Until an asynchronous submission completes, the session rejects further submissions and access to its buffers.

The driver documents [numbers and limits of these calls](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/interfaces.md#execution-abi). Their structures are in [`abi.rs`](../runtime/crates/dx-uapi/src/abi.rs).

## Memory

`Session` puts a reserved page and the shared activation arena at the bottom of device memory and the command and weight blobs, rounded to pages, at the top. Host buffers are one of these ([choosing storage](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/dma-and-memory.md#choosing-storage)):

- the coherent window, shared by all plans: page 0 holds results, then input, then output;
- registered buffers, pinned per direction and size, which count toward `RLIMIT_MEMLOCK`;
- a buffer per transfer on the legacy paths.

Graphs that share an input get separate output areas, and the input is uploaded once. `Session::run_chain` keeps matching intermediates on the device and passes the others through the host.

`Session` schedules with `NPU_ALL`, which lets any core take a graph, and removes the schedule when it closes. Prefer that to a bound core: a killed process does not remove its binding, and later runs can then miss that core.
