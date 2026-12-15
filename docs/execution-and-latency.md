<!-- SPDX-License-Identifier: Apache-2.0 -->

# Execution and latency

## Lifetime of a projection

The session packs a logical input into the DMA region, then starts an execution plan. The fast driver copies the input, acquires and posts to the firmware queue, waits for the reply, and copies output back. With coherent polling and overlap enabled, input DMA and the queue-lock handshake can run concurrently. On silicon with firmware 2.7.6, a post without the lock handshake timed out. The driver accepts valid replies, associates them with their graph descriptors, and publishes the results for the runtime to validate and unpack. [Session path](../runtime/crates/dx-rt/src/session.rs) and [driver timing and defaults](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#dispatch-latency)

The session's default completion spin budget is 250 µs. On the fast path the driver can poll eDMA status for coherent transfers and read a single-graph reply slot while spinning. Longer response waits use the interrupt-driven path. The driver compares the interrupt copy to the polled reply and disables slot reads for that session if the copies disagree. A spin budget reduces wakeup overhead at the cost of CPU time. Registered pages save repeated pin and map work, and use dmaengine by default. H2D and D2H still cross PCIe. [Spin default and results](../runtime/crates/dx-rt/src/session.rs) and [polling controls](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#dispatch-latency)

## What the traces measure

`inf_time` reports firmware inference in microseconds. `dispatch_bench` measures wall time around the call and can print the driver's phase trace when enabled. The phase stamps distinguish input transfer, queue lock and submit, reply handling, and output transfer. The difference between call wall time and firmware inference includes firmware work outside `inf_time` as well as host and PCIe costs. Across the small graphs in the silicon study, the queue-release-to-reply interval left about 36 µs per call after subtracting reported inference. [Probe](../runtime/crates/dx-rt/examples/dispatch_bench.rs) and [dispatch measurement](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#dispatch-latency)

The reviewed driver 3.1.0 was measured on a Ryzen 5 9600X, DX-M1 over PCIe Gen3 ×4, and firmware 2.7.6. The per-call figure uses eight LFM3 layer graphs, 300 calls per graph and a 100 µs host gap, with three alternating rounds and identical outputs. The decode columns use three alternating pairs of 128 prompt tokens and 128 greedy outputs, with MTP off. [Measurement conditions](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#dispatch-latency)

| Dispatch settings | Wall minus firmware (µs/call) | LFM3-1.7B TPOT (ms) | Qwen3-0.6B TPOT (ms) |
| --- | ---: | ---: | ---: |
| 3.0.0 sequence, `fast_opt=0` | 116.8 | 55.72 | 29.86 |
| 3.1.0 default, `fast_opt=0x15f` | 71.7 | 52.16 | 25.80 |
| Default with keep-alive on a spare CPU | 69.4 | | |

In the original phase trace on an LFM3 projection with 8 KiB input and output, input copy fell from 29.1 to 14.8 µs, submission from 13.3 to 3.0 µs, and output copy from 14.0 to 5.9 µs. These silicon numbers describe the pre-review trace run, so use the table for the reviewed aggregate. The keep-alive test found a delay after gaps between calls. Its cause in the I/O path remains open.

On driver 3.0.0 with the same host class and firmware, serial `EXEC_SYNC` on a nine-step Qwen3-0.6B replay averaged 222.10 µs per call with a zero spin budget and 216.82 µs with 250 µs of spin. Mean firmware time stayed at 115.58 µs across the 1,179 calls per arm. The independent 4 MiB DMA round trip on that PCIe link reproduced every byte, at 3.050441 gigabytes per second on writes and 3.198355 on reads. [DMA control implementation](../runtime/crates/dx-rt/src/lib.rs)

## Shared input and core utilization

Only independent graphs with the same encoded input can share an upload. Examples are vocabulary shards, projection output tiles, and FFN slices with a host sum. The driver can post three requests before it waits for a reply and refills. The kernel and firmware select cores through the common pool. Keep per-graph output locations disjoint and use plan order when assembling logits or summing slices. A response on each channel shows channel participation. For concurrency compare group wall time with the sum of the firmware durations and with a serial run of the same graphs. Summed `inf_time` can exceed wall time when requests overlap. [Runtime group API](../runtime/crates/dx-rt/src/session.rs) and [batch benchmark](../runtime/crates/dx-rt/examples/bench_shared.rs)

On driver 3.0.0, a Qwen3-0.6B head with 19 shards took 5,999.59 µs serial and 4,078.12 µs batched on a Ryzen 5 9600X with firmware 2.7.6. The batched sum of firmware durations was 9,091.24 µs. The run used ten warmups, one hundred timed projections, the same head input, and byte comparison. Use this kind of comparison before splitting a dependent projection into multiple calls.

## Multiplier and DRAM limits

Single-core silicon probes found that packed LFM3 projections could become multiplier-bound. The `gate_up` graph took 756 µs with INT8 weights, 614 µs with W6 and 600 µs with W4. An INT8 weight-streaming run reached about 43 gigabytes per second of effective device weight traffic. With three cores working on independent packed graphs, throughput increased until those cores shared the device DRAM limit. The [quantization measurements](quantization.md#packed-weight-measurements) give the corresponding graph rates. PCIe transfer rate and on-device weight bandwidth describe different parts of the path.

On an LFM3-1.7B W6 decode experiment with 3.2.2, splitting each FFN across three cores gave 40.70 ms/token against about 40.0 ms/token with unsliced fusion. This silicon comparison includes the extra dispatch, intermediate-output spans and host sum. The runtime therefore leaves decode tiling off by default. Prefill can benefit because it reuses weights across many rows. In the released LFM3 prefill, the three-slice batch still returns about 8.4 MB per layer once the earlier output arenas are counted. The effect of a driver that copies back each result extent separately remains unmeasured. [Tile selection and reduction](../runtime/crates/dx-llm/src/lfm3.rs)
