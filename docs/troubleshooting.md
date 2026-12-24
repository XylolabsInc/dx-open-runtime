<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Troubleshooting

## Check a known-good graph

`--info` and `--dma-test` can pass while inference hangs. Run a graph with inputs and saved outputs that you know are good, on an idle card:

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

After a graph of your own fails, close the session and run the known-good graph in a new one.

## Interpret the first failure

| Symptom | Check and action |
| --- | --- |
| Device missing, or `ENODEV` after removal | Check that the card shows up on PCI, that the driver is bound and that `/dev/dxrt0` exists. Wait for `ready` and reopen ([Thunderbolt](https://github.com/XylolabsInc/dx-open-driver/tree/main/thunderbolt-linux)). |
| Opening or mapping fails with `EACCES` | Add the `dxnpu` udev rule ([device permissions](https://github.com/XylolabsInc/dx-open-driver#device-permissions)). |
| Opening or mapping fails with `EBUSY` | Another process uses the card. Stop it. |
| `v3 driver required` or empty base capabilities | Check the driver version; the host needs 4 KiB pages. Without `--fast` the runtime uses the slower legacy path. |
| `registered prefill buffers unavailable`, or mapping `ENOMEM` | Raise `ulimit -l` and free host memory. 128-row VLM graphs need registered buffers. The 4 MiB window can fail where the 1 MiB one works ([storage](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/dma-and-memory.md#choosing-storage)). |
| `resident graphs exceed device memory` | Compare weights, commands and arena with `--info`. Dense packs can load prompt graphs separately with `--prefill-dir` ([prompt graphs](vlm-and-prefill.md#prompt-graph-sets)). |
| `invalid preamble`, `header CRC mismatch`, `memory regions`, `encoding` | The file is damaged or not a supported DXNN v9 graph ([format](dxnn-format.md)). |
| A reply fails and later calls of the same session return `EIO` | Only the session is lost. Reopen it and run the known-good graph. |
| A reply or queue ACK times out and new clients get `EIO` | The driver has fenced the card. [Recover it](#recover-a-fenced-device). |
| Inference works, but logits or answers differ | Compare pack, scales, tokenizer, reference rows, `--threads`, `--fast-math` and prefill options. Look at logits before sampling ([accuracy checks](vlm-and-prefill.md#accuracy-checks)). |

## Recover a fenced device

Stop all clients, then reset the card's DMA and restart its firmware:

```sh
sudo "$(command -v dx_open_rt)" --recover /dev/dxrt0
dx_open_rt --info
dx_open_rt --caps
```

The full path is needed because `sudo` usually drops `~/.local/bin` from `PATH`. `--recover` refuses to run while another process has the card open; `--force` skips that check and is only for a stale holder. Then run the known-good graph and compare its output.

Do not reload `dxrt_driver` instead; that skips the reset. If recovery fails, save the kernel log and stop using the card; a warm reboot can leave inference hung ([driver recovery](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/recovery-and-reset.md#session-failure-and-device-fence)).
