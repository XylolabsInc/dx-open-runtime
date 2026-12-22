<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `dx-open-runtime`.

## Repository map

- `runtime/Cargo.toml`: Rust workspace (`dx-uapi`, `dxnn`, `dx-rt`, `dx-pack`, `dx-profiler`, `dx-llm`, `dx-cli`, `dx-capi`, `dx-python`).
- `runtime/crates/dx-cli/src/bin/`: `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_tts`, `dx_open_ctc`, `dx_open_rnnt`, `dx_open_pack`, `dx_open_prof`.
- `scripts/install.sh`, `scripts/run-llm.sh`: one-command build/install to `~/.local/bin` and HF download/tokenize/run/decode wrapper.
- `examples/`, `tools/`: Python helpers (`generate.py`, `vision.py`, `openpilot.py`, `dx_profile_report.py`).
- `docs/`: [README.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/README.md), [performance.md](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/performance.md), [troubleshooting.md](docs/troubleshooting.md).

## Standard commands

```sh
./scripts/install.sh
cargo test --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
bash tests/install-capi.sh   # --with-capi install layout, stub cargo (no build)
cargo clippy --workspace --all-targets --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
dx_open_rt --info && dx_open_rt --caps && dx_open_rt --dma-test
```

## Operational rules

- Keep `unsafe` confined to `dx-uapi`, `dx-capi`, and `dx-python`; workspace crates deny `unsafe_code`.
- Use `/tmp/dx-build` as `--target-dir` to keep source trees and network filesystems clean.
- Always check `fuser /dev/dxrt0` before launching a hardware run; one client per DX-M1 card.
- Verify memory fit off-device (`dx_open_llm --plan`, `dx_open_pack plan`) against the 3.92 GiB LPDDR5 limit before loading a model.
- On fenced-device `EIO`, close all clients and run `sudo dx_open_rt --recover` (never reload `dxrt_driver`).
- Keep commits signed (`git commit -S`) and update the `runtime` submodule pointer in `dx-open-suite` right after pushing `main`.
