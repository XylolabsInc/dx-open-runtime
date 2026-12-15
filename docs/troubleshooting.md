<!-- SPDX-License-Identifier: Apache-2.0 -->

# Troubleshooting

## Check a known-good graph

Before running new graphs or changing driver settings, use an idle device. Keep a previously successful DXNN, matching inputs and saved output bytes. Compare a fresh output after loading a new module or recovering from a timeout. The CLI implements the checks below, with files named `<tensor>_<frame>.bin`. [Device commands](../runtime/crates/dx-cli/src/bin/dx_open_rt.rs) and [vision file inputs](../runtime/README.md#vision-and-openpilot)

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

`--info` checks the mailbox. `--dma-test` writes and reads 4 MiB near the top of device DRAM. Its test address can overlap a resident graph, so use it only while the card is idle. In lab hangs both probes could succeed while inference timed out, so require a byte comparison for the known-good graph. After a failure on an experimental artifact, discard that session. Reopen a fresh session with the known-good graph only. Preserve the failing artifact, configuration, and logs for diagnosis before attempting further graph changes. [DMA control implementation](../runtime/crates/dx-rt/src/lib.rs) and [compiler validation command](https://github.com/XylolabsInc/dx-open-compiler)

## Interpret the first failure

| Symptom | Check and action |
| --- | --- |
| Device missing, or `ENODEV` after removal | Confirm PCI enumeration, the driver binding and device node. Wait for readiness and reopen after a reconnect. Old files belong to the previous binding. [Driver enclosure checks](https://github.com/XylolabsInc/dx-open-driver/tree/main/thunderbolt-linux) |
| Opening or mapping the device fails with `EACCES` or `EBUSY` | Check the node permissions and other users of the device. The runtime uses an advisory lock and the fast mapping requires exclusive use. The driver's udev rule gives trusted group members access. [Runtime device code](../runtime/crates/dx-rt/src/device.rs) and [driver install](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#install-dkms) |
| `v3 driver required` or empty base capabilities | `Session` rejected the fast capability check. Check driver version and host page size. For stock-compatible graphs, automatic mode can use legacy combined submission. [Capability check](../runtime/crates/dx-rt/src/device.rs) |
| `registered prefill buffers unavailable`, or mapping `ENOMEM` | Check `ulimit -l`, the registered I/O extent, and memory pressure. The 128-row VLM path requires reusable registered buffers. The ABI 4 size can fail even if an ABI 3 window maps. [Session allocation](../runtime/crates/dx-rt/src/session.rs) and [driver mapping policy](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#dma-storage) |
| `resident graphs exceed device memory` | Compare the graph bank's page-rounded weights and commands and the full activation arena with `--info`. For supported dense packs use the prefill-bank path. [Session placement](../runtime/crates/dx-rt/src/session.rs) and [prefill banks](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/vlm-and-prefill.md) |
| `invalid preamble`, `header CRC mismatch`, `memory regions` or `encoding` | Inspect the exact file. Check version, target, extent and supported tensor layout before submission. [Parser limits](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/dxnn-format.md) |
| A reply fails and later calls on the same session return `EIO` | A matching error reply can retire its job and invalidate the session. Reopen and try the known-good graph. [Driver error handling](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#execution-abi-4-extensions) |
| Firmware reply or queue ACK times out, and new clients also get `EIO` | The driver can fence the whole device if outstanding work may still use its memory. Stop traffic and recover. [Driver fence behavior](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#execution-abi-4-extensions) |
| DMA and inference succeed, but logits or answer checks differ | Confirm that the graph pack, scale files, tokenizer, reference rows, prompt mixer, thread and math settings match. Check logits before diagnosing sampling. [Accuracy checks](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/vlm-and-prefill.md) |

## Recover a fenced device

Stop all clients and services using the device before recovery. `--recover` sends the recovery ioctl without an initial `IDENTIFY`. The driver resets DMA and reboots firmware, and the runtime retries `IDENTIFY` for up to five seconds. Its check for open holders depends on process visibility and can race new opens. Use a reserved device, with the permissions needed to inspect its users, and leave `--force` off for normal recovery. [Recovery implementation](../runtime/crates/dx-rt/src/device.rs)

```sh
sudo dx_open_rt --recover /dev/dxrt0
dx_open_rt --info
dx_open_rt --caps
```

Then run the known-good graph and compare its output. A module reload can clear a software fence without quiescing DMA or rebooting firmware, so use the recovery path for these failures. If recovery or the known-good inference still fails, isolate the device from jobs and preserve the kernel log. A warm host reboot left inference hung in earlier silicon tests. Use the [driver's recovery checks](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/README.md#execution-abi-4-extensions) and the enclosure procedures if enumeration failed.
