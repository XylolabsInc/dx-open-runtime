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

The driver's [execution ABI](#execution-abi) lists the numbers and limits of these calls. Their structures are in [`abi.rs`](../runtime/crates/dx-uapi/src/abi.rs).

## Memory

`Session` puts a reserved page and the shared activation arena at the bottom of device memory and the command and weight blobs, rounded to pages, at the top. Host buffers are one of these ([choosing storage](#choosing-storage)):

- the coherent window, shared by all plans: page 0 holds results, then input, then output;
- registered buffers, pinned per direction and size, which count toward `RLIMIT_MEMLOCK`;
- a buffer per transfer on the legacy paths.

Graphs that share an input get separate output areas, and the input is uploaded once. `Session::run_chain` keeps matching intermediates on the device and passes the others through the host.

`Session` schedules with `NPU_ALL`, which lets any core take a graph, and removes the schedule when it closes. Prefer that to a bound core: a killed process does not remove its binding, and later runs can then miss that core.

## DX-M1 driver interfaces

`/dev/dxrtN` takes DEEPX's message ioctl `DXRT_IOCTL_MESSAGE` (`0x40184400`), unchanged, and the fast ioctls below (implemented in [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), packaged for DKMS as `dxm1-open` 3.3.3).

### Execution ABI

Defined in [`dx_fast.h`](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/modules/include/dx_fast.h). `EXEC_SYNC`, `EXEC_BATCH`, `EXEC_SUBMIT` and `EXEC_WAIT` take a slot number, the others a struct pointer.

| ioctl | Request | What it does |
| --- | --- | --- |
| `FAST_CAPS` | `0x80184440` | ABI 3 limits: 32 graphs per plan, 1,024 slots, 1 MiB mapping with results, 2,000 µs spin, 3 channels |
| `FAST_PLAN` | `0x43284441` | Install a plan: offsets, sizes, inputs and outputs, spin time |
| `EXEC_SYNC` | `0x4442` | Run one graph |
| `EXEC_BATCH` | `0x4443` | Run independent graphs with one shared input; results in plan order |
| `FAST_CAPS_V2` | `0x80184444` | ABI 4 features and limits: mapping size, SG bytes and blocks, chain length |
| `EXEC_SUBMIT` | `0x4445` | Copy the input, post up to 3 graphs, return |
| `EXEC_WAIT` | `0x4446` | Wait for the submitted slot, copy the output, publish results |
| `EXEC_CHAIN` | `0x40244447` | Run 2 to 8 single-graph plans in a row, with intermediate data on the card |

- Use ABI 4 only if `FAST_CAPS_V2` succeeds; on `EINVAL`, `ENOTTY` or `EOPNOTSUPP` stay on ABI 3. Feature bits 0, 1 and 2 stand for async, polled SG and chains. Bit 1 needs `fast_opt` bit 9 and an SG block limit above 0.
- One job per open file. While it runs, a plan update, another run or a scheduler delete returns `EBUSY`. `EXEC_WAIT` with the wrong slot returns `EINVAL` and leaves the job alone.
- Results are 40-byte records in page 0 of the mapping. Read them only after completion.
- In a chain, the producer sets `SKIP_OUT`, the consumer `SKIP_IN` and steps in between both. Offset, byte count and tensor layout of each link must match.

### ABI versions

| `dxm1-open` | Execution ABI | Runtime support |
| --- | --- | --- |
| 3.3.0 to 3.3.3 | 3 + ABI 4 (`FAST_CAPS_V2`, `EXEC_SUBMIT`/`EXEC_WAIT`, `EXEC_CHAIN`) | Synchronous `Session` by default; opt-in `--async-reap`, `Session::run_chain`, and `dx_uapi` probes |

### Sysfs

`/sys/class/dxrt/dxrtN/recovery/` has `link_state`, `recovery_count`, `recovery_fail_count`, `last_recovery_jiffies`, `last_recovery_reason` and `config`, all read-only.

### Module parameters

`queue_proto` selects DEEPX's request queue protocol: `1` (default) the old one, `2` the new one, `0` by firmware capability on the first request. The automatic choice holds for all cards until the module is unloaded; `queue/protocol` in the device directory shows it. The fast ioctls and the fast mapping return `EOPNOTSUPP` with the new protocol. After reloading with another `queue_proto`, run `--recover` before sending requests.

Under `/sys/module/<module>/parameters/`:

| Parameter | Default | Effect |
| --- | --- | --- |
| `dxrt_driver.fw_reboot_ready_timeout_ms` | `30000` | Wait for the firmware after `--recover`, a firmware update or a CPU reset |
| `dxrt_driver.late_ready_window_ms` | `120000` | How long to go on watching after a firmware update or CPU reset ran into that timeout (`0` disables). `--recover` has no such watch: run it again |
| `dxrt_driver.queue_proto` | `1` | Request queue protocol, see above |
| `dxrt_driver.fast_opt` | `0x15f` | Fast-path switches. Bits 0 and 1: fewer register reads; 2: poll coherent DMA; 3: overlap input copy and queue lock; 4: poll the reply of a single graph; 6: high priority; 7: bound submit; 8: defer the enqueue acknowledgment; 9: polled SG |
| `dxrt_driver.fast_bound` | `1` | Bound operation when bit 7 is set (needs a matching `SCHEDULE`) |
| `dxrt_driver.fast_keepalive_us`, `fast_keepalive_cpu` | `0`, `-1` | Poll period and CPU after a call (`0` disables) |
| `dxrt_driver.fast_qos_us` | `-1` | CPU wake-up latency limit while the fast window is mapped |
| `dxrt_driver.fast_trace` | `0` | Write timestamps into the results page, layout in [`dx_fast_trace.h`](https://github.com/XylolabsInc/dx-open-driver/blob/main/driver/modules/include/dx_fast_trace.h) |
| `dx_dma.fast_sg_max_blocks` | `32` | Largest polled SG transfer in blocks (up to 1,024; `0` disables) |
| `dx_dma.dx_reg_max_pinned_mb` | `1024` | Pinned memory of all clients in MiB; `RLIMIT_MEMLOCK` applies as well |
| `dxrt_driver.fast_fault`, `dx_dma.fast_dma_fault` | `0` | Provoke one fault, for tests |

## DMA and memory

Offsets in a plan are relative to the DRAM base from `IDENTIFY`. Call `IDENTIFY` first. The window needs the card for itself: `mmap` returns `EBUSY` while another file has the device open, and other programs can't open it until the file is closed. `mmap` at file offset 0 allocates the DMA window; page 0 holds results and trace records. A host address of 0 selects the window after page 0, any other address must be a registered buffer of the same file and the same length.

### Choosing storage

| Storage | Use and limits |
| --- | --- |
| Coherent window | Shared, read/write `mmap`. Size it for results, input and returned output. 1 MiB with ABI 3, up to 4 MiB with ABI 4. On `ENOMEM` use a smaller window or registered buffers |
| Registered user buffers | Register before `mmap`. Pinned for one direction; owner and length must match. A window for results alone is enough if all plans use them. Counts against `RLIMIT_MEMLOCK` |
| Unregistered buffers | Only with `DXRT_IOCTL_MESSAGE`, mapped for each transfer |

In a batch the input is copied once. Reserve the full output area of every graph on the card, also if the host reads less.

### Transfer modes

Transfers from the window are polled on DMA channel 0; registered buffers go through the kernel's dmaengine. `fast_opt` bit 9 polls registered buffers too, in blocks of up to 1 MiB and up to 32 MiB per direction. If a channel is busy or there are too many blocks, the driver uses dmaengine instead.

If a transfer can't be stopped, its memory stays pinned after the file is closed until the engine is safe ([held memory](troubleshooting.md#held-memory)).

## DX-M1 driver setup notes

### Secure Boot

With Secure Boot on (`mokutil --sb-state`), the kernel loads the `dxm1-open` modules only if the key that DKMS signs them with is enrolled. If you have not enrolled it yet, do so in the `dx-open-driver` clone before running `sudo ./install.sh` (in a clone of `dx-open-suite`, work in its `driver/` folder). Otherwise the installer unloads the old driver and the new one can't load. On Debian, run `sudo apt install openssl mokutil` first if either is missing.

1. If the certificate in the table already exists, go to step 2. Otherwise create the key. The command for Debian 12 builds the modules, which creates the key, and installs nothing.

   | System | Command | Certificate |
   | --- | --- | --- |
   | Ubuntu, Linux Mint | `sudo update-secureboot-policy --new-key` | `/var/lib/shim-signed/mok/MOK.der` |
   | Debian 13 or newer | `sudo dkms generate_mok` | `/var/lib/dkms/mok.pub` |
   | Debian 12 | `sudo bash driver/prepare.sh /usr/src/dxm1-open-3.3.3 && sudo dkms build dxm1-open/3.3.3` | `/var/lib/dkms/mok.pub` |

2. Run `sudo mokutil --import CERTIFICATE` with the path from the table. It asks for a one-time password.
3. Reboot, choose `Enroll MOK` in the blue screen and enter the password. The DKMS README has [pictures](https://github.com/dkms-project/dkms#secure-boot).

If you ran the installer before enrolling the key, run it again afterwards.

### Device permissions

The DX-M1 device nodes are created with mode `0660` and owner `root`, so other users need a udev rule. Give only users you trust access to `/dev/dxrt*`: a program that can open the device can harm the whole PC. `ls -l /dev/dxrt*` should show `crw-rw----`; if it shows `crw-rw-rw-`, remove the udev rule that opens it to everyone and use this one, which gives the `dxnpu` group access:

```sh
sudo groupadd -f --system dxnpu
sudo usermod -aG dxnpu "$USER"
sudo tee /etc/udev/rules.d/99-dxm1.rules >/dev/null <<'EOF'
SUBSYSTEM=="dxrt", KERNEL=="dxrt[0-9]*", GROUP:="dxnpu", MODE:="0660"
SUBSYSTEM=="dx_dma", KERNEL=="dx_dma[0-9]*", GROUP:="dxnpu", MODE:="0660"
EOF
sudo udevadm control --reload-rules
sudo udevadm trigger --action=change --subsystem-match=dxrt
sudo udevadm trigger --action=change --subsystem-match=dx_dma
```

Log in again for the new group to apply.

### Boot loading and DKMS rollback

DKMS rebuilds `dxm1-open` after each kernel update if the headers for the new kernel are installed. On Debian, `sudo apt install linux-headers-amd64` keeps them up to date (on Debian 12 with `-t bookworm-backports`, like its 6.12 kernel). DEEPX's own `dxrt-driver-dkms` is taken out of DKMS because it would replace these modules at the next boot.

The sources of other `dxm1-open` versions and of DEEPX's package are kept by default. Run `./install.sh --dry-run` to list them before installing, or `sudo ./install.sh --remove-old` to delete them.

At boot, Linux loads `dx_dma` for the card but not `dxrt_driver`. The installer adds `softdep dx_dma post: dxrt_driver` in `/etc/modprobe.d/dx_dma.conf`, as DEEPX's own package does. If that file already has other content, it is left alone and the installer prints the line for you to add. `sudo ./install.sh --uninstall` removes every `dxm1-open` version after listing them, and deletes `/etc/modprobe.d/dx_dma.conf` if it holds only that boot line and DEEPX's package is not installed.

To go back to an older `dxm1-open` version that `dkms status` still lists, run as root:

```sh
old=3.2.3  # the version to go back to
rmmod dxrt_driver dx_dma
dkms uninstall dxm1-open/3.3.3 -k "$(uname -r)"
dkms install "dxm1-open/$old" -k "$(uname -r)"
dkms remove dxm1-open/3.3.3 --all
modprobe dxrt_driver
```

DKMS installs the newest version it knows at every boot. If `dkms status` lists other versions newer than `$old`, take them out with `dkms remove` as well. Their sources stay in `/usr/src`.

## Thunderbolt and USB4

Setup for a DX-M1 (`1ff4:0000` or `1ff4:0100`) in a PCIe-tunneling Thunderbolt 3/4 or USB4 M.2 enclosure, using the scripts in [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver). It installs `dxm1-open` 3.3.3, a udev rule that gives the `dxnpu` group access (mode `0660`) and keeps the link out of runtime power saving, and optionally authorizes the enclosure with `boltctl`.

### Thunderbolt install

Boot with the IOMMU enabled and these kernel options. The setup script warns about any that are missing:

```text
pcie_aspm.policy=performance pcie_port_pm=off pci=realloc,hpmmiosize=64M,hpmmioprefsize=512M,hpbussize=0x20
```

If Secure Boot is on (`mokutil --sb-state`), [enroll the DKMS key](#secure-boot) first. Otherwise the installer unloads the old driver and the new one can't load.

Find the enclosure UUID with `boltctl list`, stop all DX-M1 clients, and run one of these from the `dx-open-driver` repository root:

```sh
sudo ./install.sh --thunderbolt --enroll UUID     # trust the enclosure permanently
sudo ./install.sh --thunderbolt --authorize UUID  # authorize it once
sudo ./install.sh --thunderbolt                   # the tunnel is already authorized
```

The `--enroll` and `--authorize` forms need `bolt` installed. Add each user of the card to `dxnpu` and log in again.

The rule sets the group of `/dev/dxrt*` and `/dev/dx_dma*` to `dxnpu` for every card and overrides earlier site rules. Add your users to `dxnpu`, or set your own group with `:=` in a rule file that sorts before `99-`.

### Verify Thunderbolt hotplug

```sh
./thunderbolt-linux/verify-thunderbolt-hotplug.sh
./thunderbolt-linux/verify-thunderbolt-hotplug.sh --watch 90
```

The script needs no root. It prints the PCI binding, BAR0, MSI, power policy and device permissions. With `--watch SECONDS` it then waits up to SECONDS for you to unplug and replug the idle enclosure, and checks that the device binds again and reports `ready`. Pass a PCI address such as `0000:05:00.0` when more than one DX-M1 is attached. Stop all clients before unplugging the enclosure; after it comes back, clients must open the device again.

## Changes from upstream (DX-M1 driver)

`driver/modules` in [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) started as a copy of [DEEPX v2.7.1](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/tree/v2.7.1) without `pci_deepx/README.md`; all other files were unchanged. Each change is a commit of its own. Up to v0.1.3 they were patches with the same numbers on DEEPX v2.7.0 ([patches in v0.1.3](https://github.com/XylolabsInc/dx-open-driver/tree/v0.1.3/driver/patches)). The message ioctl is unchanged.

| Change | Date | What and why |
| ---: | --- | --- |
| 1 | 2026-12-13 | Survive unplugging: open files keep a reference to the device but not to its registers and DMA memory; removal wakes waiting calls and stops DMA first. Restore the PCI settings after a link loss and keep the card powered. |
| 2 | 2026-12-14 | Add a shared DMA window, plans, `EXEC_SYNC` and `EXEC_BATCH` (ABI 3). |
| 3 | 2026-12-14 | Poll small DMA transfers and replies, overlap the input copy with the queue lock and read fewer registers, for less time per call. |
| 4 | 2026-12-14 | Add a window of up to 4 MiB, polled SG, `EXEC_SUBMIT`/`EXEC_WAIT` and `EXEC_CHAIN` (ABI 4). |
| 5 | 2026-12-15 | Keep reporting 1 MiB to ABI 3 callers. Add a limit for polled SG blocks. |
| 6 | 2026-12-15 | Polled SG only on request, with blocks of up to 1 MiB. Large window requests fail quickly when memory is fragmented. |
| 7 | 2026-12-15 | An error reply ends only its own session. Each reply has its own time limit of 3 s; the card is fenced only if a request may still be running. |
| 8 | 2026-12-15 | Free the memory of an abandoned transfer after a later reset or when the card is removed. |
| 9 | 2026-12-15 | Keep that memory if the channel state can't be read. Clear open acknowledgments after a link recovery. Return `ENODEV` if a doorbell fails. |
| 10 | 2026-12-22 | Replace `strncpy`, which Linux 7.2 and later no longer have, with `strscpy`. Set the address of the high-priority queue. Without it, `--recover` wrote to a wrong address on the card. |
| 11 | 2026-12-30 | Drop replies left over from before `dxrt_driver` was reloaded, so that a new request can't receive an old reply. |
| 12 | 2026-12-30 | End a wait for the card's acknowledgment with `ENODEV` when the card is removed, instead of holding the removal until the time limit. |
| 13 | 2026-12-30 | A signal that ends an event wait now returns an error to the caller instead of an empty event. |
| 14 | 2026-12-30 | Serialize recovery with link changes and resets. A readiness check or manual recovery that a newer link-down or reset had overtaken could still report the card ready, hung or recovered, clear newer events or send it a command. A link-up now also ends open fast sessions. |
| 15 | 2026-12-31 | Bound caller and card lengths: a firmware upload or update is refused unless it fits its 1 MiB buffer or download area, mailbox payloads must fit the data area, and memory transfer ranges are checked without a sum that can wrap, a DMA of length 0 is refused, the device memory window comes from the card's own reply instead of the caller's buffer, and replies no longer carry unset kernel stack bytes. The transfer profiler ignores devices past its 16 slots. DEEPX v2.7.1 lacks these checks. |

Adapted to v2.7.1 on 2026-12-23:

- The driver uses DEEPX's old request queue protocol by default. DEEPX's own default picks the protocol by firmware capability and decides again after a recovery; here the automatic choice is made once per module load. The execution ioctls and the fast mapping refuse the new protocol.
- The late readiness watch and the `fw_v1_host` attribute hold a live PCI binding. Unloading stops both readiness workers and keeps them from being queued again.
- The two firmware waits in `--recover` end when the card is unplugged or another recovery starts, and leave the newer state alone.
- The readiness workers pause while the system is suspended.
- A link loss is also handled after a permanent failure; the card stays marked as failed.
- `dmaengine.h` declares two functions that Linux 7.4 moved to a private header.

Removed on 2026-12-23, because the DX-M1 build never used them: the `DEVICE=v3` build with its source files and register headers, build options for files that DEEPX doesn't publish, and DEEPX's own build and install scripts.

## DX-M1 driver testing

### 3.3.0

Both modules build without compiler warnings from the driver code on Ubuntu `7.0.0-48-generic` (GCC 15.2.0) and on mainline Linux 6.12.0 and 6.17.0 (GCC 14.3.0) and 7.4.0 (GCC 16.0.1 snapshot).

With DKMS 3.2.2 on Ubuntu 26.04.1, these steps left the expected modules in place: install 3.2.3, upgrade to 3.3.0, go back, install 3.3.0 again, uninstall. `modprobe` and `rmmod` were stubs in that run.

On a DX-M1 with firmware 2.8.1 and Linux `7.0.0-48-generic`:

- `sudo ./install.sh` over 3.2.3 built, installed and loaded 3.3.0 and kept the older versions. The [DKMS rollback](#boot-loading-and-dkms-rollback) commands brought 3.2.3 back.
- A known graph gave byte-identical output before the update, after it, after one `--recover` of a healthy card and after going back. `--dma-test` was bit-exact.
- Qwen3-1.7B with a 128-token prompt and 64 new tokens gave the same tokens as with 3.2.3 in 5 runs each: 41.80 ms per token (3.2.3: 41.82 ms) and 643.4 ms to the first token (644.1 ms). These are medians over the 5 runs, using each run's median time per token. All runs with 3.2.3 came first.
- DEEPX's `dxcli` with `libdxrt` 3.5.1 read the status of the card's three NPU cores. We ran no inference with DEEPX's runtime.
- The driver used the old queue protocol (`queue_proto=1`, the default), and the kernel log had no errors from it.

The PC was not restarted with this build. We have not tried recovery from a real hang, unplugging, link loss, `queue_proto` 0 and 2, or long runs, nor `--thunderbolt`, `--remove-old` and `--uninstall` on a PC with a card.

Secure Boot is off on our PCs with a DX-M1, so nobody has enrolled a key or loaded the modules with it on. The commands in [Secure Boot](#secure-boot) that create the key ran in containers of Ubuntu 24.04 and 26.04 and Debian 12 and 13.

### Earlier versions

On a DX-M1 with firmware 2.8.1 and Linux `7.0.0-48-generic`, 3.2.3 gave byte-identical output of a known graph after two module loads and after one `--recover`. `--dma-test` was bit-exact, and Qwen3-1.7B gave the same tokens as 3.2.2 in 5 runs each. `strscpy` runs only if the card gets a single interrupt vector, which our PC doesn't do.

With 3.1.0 we killed twenty clients, forced error replies and abandoned transfers; the next session worked every time. The fault handling of polled SG and of chains has only run without a card. Freeing held memory after repeated faults has been reviewed but not run.

Time per token with the fast path of 3.1.0, 128-token prompt, 128 greedy tokens, AMD Ryzen 5 9600X, firmware 2.7.6:

| Setting | LFM3-1.7B | Qwen3-0.6B |
| --- | ---: | ---: |
| `fast_opt=0` | 55.72 ms | 29.86 ms |
| default | 52.16 ms | 25.80 ms |

### Reproduce the checks

`make test` and `make test-driver` in `dx-open-driver` need no card. The probes below need an idle DX-M1 and the [runtime's tools](../tools/README.md).

| Probe | Pass |
| --- | --- |
| `dx_open_rt --info`, `--caps`, `--dma-test` | Card and limits as expected, transfer without errors |
| `map_probe 20` | Twenty mappings of the ABI 3 size; `ENOMEM` is allowed for the ABI 4 size |
| `dispatch_bench --async --batch 5 graph.dxnn` | Output equals the synchronous run |
| `dispatch_bench --async --teardown long-graph.dxnn` | New sessions work after a closed file and a killed client |
| `dispatch_bench --window-4m --async medium.dxnn` | Both directions report polled blocks |
| `dispatch_bench --sg --async large.dxnn` | The same for a transfer above 4 MiB (`--huge` if memory is fragmented) |
| `chain_test first.dxnn next.dxnn` | Output equals separate calls; invalid chains are refused |
| `chain_test --expect-fault first.dxnn next.dxnn` | With `fast_fault=1`: `EPROTO`, then `EIO` on the same file; a new session works |

After a change to recovery: `--recover`, `--info`, then a graph with known output. Enclosures: [hotplug check](#verify-thunderbolt-hotplug).

## npu40 PCIe driver interface

Interface exposed by [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver) (`npu40_open`, `GPL-2.0-only OR Apache-2.0`, 64-bit little-endian Linux 5.15 through 7.0) for `npu40-r2` (hardware rev2, PCIe device ID `0x0002`, driver v2.0.0). Rev1 hardware (`0x0000`) and rev1 artifacts (target ID `3`) are unsupported.

### Device nodes

Each bound device exposes `/dev/npu40_<N>` (`N = 0..255`) in class `npu40`, with permissions `0660` and group `render` via `99-npu40-open.rules`. Add users to the `render` group to access devices without root privileges.

- Active session: open with `O_RDWR` for execution, memory management, DMA, and `mmap`.
- Monitor session: open with `O_RDONLY | O_SYNC` for read-only status, telemetry, and process snapshots.

### Public UAPI header

User-space applications include `uapi/npu40_open_uapi.h` for `ioctl` command numbers (`'A'` magic), capability flags, and request/response structures.

### Module parameters (npu40 PCIe)

Parameters are exposed under `/sys/module/npu40_open/parameters/`:

- `max_dma_bytes` (`0644`, `ulong`): maximum single DMA buffer or transfer size.
- `poll_dma_threshold` (`0644`, `uint`): byte threshold below which DMA uses polled completion (`0` disables polling).
- `msi_vectors` (`0444`, `uint`): requested MSI/MSI-X vector count at load time.

### Sysfs and hwmon

- Class device attributes under `/sys/class/npu40/npu40_<N>/`: `device_type`, `product_type`, `board_type`, `dram_capacity`, `power_total`, `power_npu`, `clock_npu`, `clock_bus`, `temperature`, `version`, `crc`, `fast_abi_version`, and per-unit state and inference counters under `npus/`.
- Standard Linux `hwmon` sensor interface registered with chip name `npu40_open` (temperature, power, voltage, current, and fan PWM attributes).

## npu40 USB driver interface

Interface exposed by [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver) (`npu40_usb_open`, `GPL-2.0-only`, 64-bit little-endian Linux 5.15 through 7.0).

### USB device nodes

When a supported device is attached, the driver creates a character device node:

- Device node: `/dev/npu40_usb<N>` (`N = 0..7`)
- Permissions: mode `0660`, group `render` (via `99-npu40-usb-open.rules`)
- Sysfs class: `/sys/class/npu40_usb_open`

Add users who need device access to the `render` group:

```sh
sudo usermod -aG render "$USER"
```

### Module parameters (npu40 USB)

- `check_ranges` (`bool`, default `Y`, read-only at `/sys/module/npu40_usb_open/parameters/check_ranges`): enables per-session address range validation on device memory transfers and releases.

### User-space interface

The user-space ABI is declared in `uapi/npu40_usb_open.h`. Only `open`, `close`, and `ioctl` are supported on `/dev/npu40_usb<N>`.

Available ioctls:

- `NPU40_USB_IOC_HOST_INFO`: query host driver version and device model identifier (available even after device disconnect)
- `NPU40_USB_IOC_DRIVER_INFO`: query device driver and firmware metadata
- `NPU40_USB_IOC_ALLOC_CMA` / `NPU40_USB_IOC_FREE_CMA`: allocate and release session-scoped device buffers
- `NPU40_USB_IOC_WRITE_CMA` / `NPU40_USB_IOC_READ_CMA`: transfer data to and from session-scoped device buffers
- `NPU40_USB_IOC_WRITE_MEM`: write core-local buffers
- `NPU40_USB_IOC_LOCK_CORE` / `NPU40_USB_IOC_UNLOCK_CORE`: acquire and release the exclusive core lock (honors `O_NONBLOCK` set via `fcntl`)
- `NPU40_USB_IOC_POST_INFER` / `NPU40_USB_IOC_WAIT_DONE`: submit execution and wait for completion

All ioctls return `0` on success or `-1` with `errno` set on error.
