<!-- SPDX-License-Identifier: Apache-2.0 -->

# Execution and latency

## Lifetime of a projection

`Session` packs input into DMA storage and launches the plan: H2D copy, queue lock/post, reply wait, D2H copy, and unpack. With coherent polling and overlap enabled, H2D runs during the queue-lock handshake (FW 2.7.6 times out without the lock handshake; [`session.rs`](../runtime/crates/dx-rt/src/session.rs), [driver dispatch](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#dispatch-latency)).

Default completion spin budget is 250 µs. On the fast path, the driver polls eDMA status for coherent transfers and reads the single-graph reply slot while spinning (falling back to IRQ on longer waits; ISR mismatch disables slot reads for that session). Registered pages avoid repeated pin/map work and use dmaengine by default.

## What the traces measure

`inf_time` is firmware execution time (µs). `dispatch_bench` times call wall clock and prints `fast_trace` phase stamps (H2D, queue lock/submit, reply, D2H; [`dispatch_bench.rs`](../runtime/crates/dx-rt/examples/dispatch_bench.rs)). Across small graphs, ~36 µs of wall minus `inf_time` is fixed firmware overhead between queue release and reply.

Driver 3.1.0 on AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic), DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), FW 2.7.6 (8 LFM3 layer graphs, 300 calls each, 100 µs gap, 3 alternating rounds; decode: 128 prompt / 128 greedy, MTP off, 3 alternating pairs; [driver table](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#dispatch-latency)):

| Dispatch settings | Wall minus firmware (µs/call) | LFM3-1.7B TPOT (ms) | Qwen3-0.6B TPOT (ms) |
| --- | ---: | ---: | ---: |
| 3.0.0 sequence, `fast_opt=0` | 116.8 | 55.72 | 29.86 |
| 3.1.0 default, `fast_opt=0x15f` | 71.7 | 52.16 | 25.80 |
| Default with keep-alive on a spare CPU | 69.4 | | |

In the pre-review phase trace on an 8 KiB LFM3 projection, H2D fell from 29.1 to 14.8 µs, submit from 13.3 to 3.0 µs, and D2H from 14.0 to 5.9 µs; keep-alive exposed an inter-call idle delay whose root cause remains open. On driver 3.0.0, serial `EXEC_SYNC` on a 9-step Qwen3-0.6B replay (1,179 calls/arm, mean FW 115.58 µs) averaged 222.10 µs (0 spin) vs 216.82 µs (250 µs spin). The 4 MiB DMA round-trip measured 3.050441 GB per second write and 3.198355 GB per second read, byte-identical ([`dx-rt/src/lib.rs`](../runtime/crates/dx-rt/src/lib.rs)).

## Shared input and core utilization

Independent graphs with identical encoded input (LM-head shards, projection output tiles, host-summed FFN slices) share one H2D via `EXEC_BATCH` (up to 3 in flight across the common pool, disjoint output arenas, plan-order results; [`session.rs`](../runtime/crates/dx-rt/src/session.rs), [`bench_shared.rs`](../runtime/crates/dx-rt/examples/bench_shared.rs)).

On driver 3.0.0 (same host/FW, 10 warmups, 100 timed calls, byte-identical), the 19-shard Qwen3-0.6B LM head dropped from 5,999.59 µs serial to 4,078.12 µs batched (summed `inf_time` 9,091.24 µs).

## Multiplier and DRAM limits

Single-core packed LFM3 projections hit multiplier limits: `gate_up` took 756 µs (W8), 614 µs (W6), and 600 µs (W4). INT8 weight streaming approached 43 GB per second effective device traffic; 3 concurrent cores scale packed throughput to the shared DRAM limit ([quantization.md](quantization.md#packed-weight-measurements)).

On LFM3-1.7B W6 decode (`3.2.2`), 3-core FFN slicing gave 40.70 ms/token vs ~40.0 ms/token unsliced due to extra dispatch, output span gaps, and host reduction, so decode tiling stays off by default. Prefill benefits from weight reuse, though the 3-slice LFM3 batch still returns ~8.4 MB/layer including arena gaps ([`lfm3.rs`](../runtime/crates/dx-llm/src/lfm3.rs)).
