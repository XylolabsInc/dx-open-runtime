<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Troubleshooting

## Check a known-good graph

Run on an idle device with a known-good `.dxnn`, raw `<tensor>_<frame>.bin` inputs, and saved reference outputs ([`dx_open_rt.rs`](../runtime/crates/dx-cli/src/bin/dx_open_rt.rs), [vision CLI](../runtime/README.md#vision-and-openpilot)):

```sh
dx_open_rt --info
dx_open_rt --caps
dx_open_rt --dma-test
dx_open_rt --inspect known-good.dxnn
dx_open_rt --run known-good.dxnn inputs actual 1
for expected in expected/*_0.bin; do
    cmp "$expected" "actual/${expected##*/}" || exit 1
done
```

`--info` probes the mailbox; `--dma-test` writes and reads 4 MiB near top of DRAM (run only while idle). Both can pass during an inference hang, so require a byte-exact run. After a bad experimental graph, discard that session, keep failing artifacts/logs, and run the known-good graph in a fresh session ([`dx-rt`](../runtime/crates/dx-rt/src/lib.rs), [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler)).

## Interpret the first failure

| Symptom | Check and action |
| --- | --- |
| Device missing, or `ENODEV` after removal | Confirm PCI enumeration, driver binding, and `/dev/dxrt0`; wait for ready and reopen ([thunderbolt-linux](https://github.com/XylolabsInc/dx-open-driver/tree/main/thunderbolt-linux)) |
| Opening or mapping fails with `EACCES` or `EBUSY` | Check permissions (`dxnpu` udev rule) and competing holders; fast `mmap` is exclusive ([`device.rs`](../runtime/crates/dx-rt/src/device.rs), [install](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#install-dkms)) |
| `v3 driver required` or empty base capabilities | Confirm driver version and 4 KiB host pages; `Automatic` falls back to legacy combined ([`device.rs`](../runtime/crates/dx-rt/src/device.rs)) |
| `registered prefill buffers unavailable`, or mapping `ENOMEM` | Check `ulimit -l`, registered I/O extent, and memory pressure; 128-row VLM needs registered buffers; ABI 4 4 MiB can `ENOMEM` while ABI 3 succeeds ([`session.rs`](../runtime/crates/dx-rt/src/session.rs), [DMA storage](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/dma-and-memory.md#choosing-storage)) |
| `resident graphs exceed device memory` | Compare page-rounded weights/commands + arena against `--info`; use `--prefill-dir` bank swapping on dense packs ([`session.rs`](../runtime/crates/dx-rt/src/session.rs), [prompt sets](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/vlm-and-prefill.md)) |
| `invalid preamble`, `header CRC mismatch`, `memory regions`, `encoding` | Inspect version, target, extents, and tensor layout ([dxnn-format.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/dxnn-format.md)) |
| Reply fails and later calls on the same session return `EIO` | Session invalidated without device fence; reopen and run known-good graph ([ABI 4](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/recovery-and-reset.md#session-failure-and-device-fence)) |
| Firmware reply or queue ACK times out, and new clients get `EIO` | Device fenced; stop clients and run `--recover` ([ABI 4](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/recovery-and-reset.md#session-failure-and-device-fence)) |
| DMA and inference succeed, but logits or answers differ | Match pack, scales, tokenizer, reference rows, mixer, threads, and `--fast-math`; inspect logits before sampling ([accuracy checks](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/vlm-and-prefill.md)) |

## Recover a fenced device

Stop all clients first. `--recover` issues `DXRT_CMD_RECOVERY` without initial `IDENTIFY` (resetting DMA and rebooting firmware), retries `IDENTIFY` for up to 5 s, and checks visible open holders (run as root with the full binary path, replacing `/tmp/dx-build/release` with `/tmp/dx-build/<triple>/release` for cross-compiled builds; avoid `--force` normally; [`device.rs`](../runtime/crates/dx-rt/src/device.rs)):

```sh
sudo /tmp/dx-build/release/dx_open_rt --recover /dev/dxrt0
dx_open_rt --info
dx_open_rt --caps
```

Follow with a known-good byte comparison. Do not clear a fence by reloading `dxrt_driver` (skips DMA reset and firmware reboot). If recovery fails, isolate the board and save kernel logs (a warm host reboot left inference hung in earlier tests; [ABI 4 recovery](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/recovery-and-reset.md#session-failure-and-device-fence)).
