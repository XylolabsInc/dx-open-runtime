# Run a XyloQ model on both host simulators

The smoke test generates one 256 × 256 linear ONNX model, eight calibration
samples and four held-out inputs. Each compiler quantizes its weights to INT8
using the same calibration set and writes a XyloQ 1.0 bundle for its target.
Both bundles use the same container format. Each contains the program and
execution metadata for its own backend in bundle rows. The generic XyloQ
reader verifies those rows. The backend readers use them to execute the model.

## Build and run

Use Rust 1.101 or later, a C compiler and Python 3.10 or later on Linux or
macOS. Run these commands from the runtime checkout with an adjacent
`xylo-npu-compiler` checkout. The runtime CI workflow pins the compiler
revision it uses.

```sh
build_dir="$(mktemp -d "${TMPDIR:-/tmp}/xyloq-e2e.XXXXXX")"
compiler=../xylo-npu-compiler
cargo build --locked --target-dir "$build_dir/compiler" --manifest-path "$compiler/Cargo.toml" -p dxcc -p n40c
cargo build --locked --target-dir "$build_dir/runtime" --manifest-path runtime/Cargo.toml -p npu40-cli
cargo build --locked --target-dir "$build_dir/sim" --manifest-path sim/Cargo.toml --bin dx_open_pack_sim
cargo build --locked --target-dir "$build_dir/xyloq" --manifest-path xyloq/rust/Cargo.toml --bin xyloq
export PATH="$build_dir/compiler/debug:$build_dir/runtime/debug:$build_dir/sim/debug:$build_dir/xyloq/debug:$PATH"
python3 xyloq/spec/conformance/check.py -- xyloq
python3 tests/xyloq_e2e.py --work-dir "$build_dir/proof"
```

The script prints every command, input and bundle hashes, and the comparisons
of the saved runtime outputs against the FP32 ONNX model.

| Target | Compile and wrap | Execute |
| --- | --- | --- |
| DX-M1 | `dxcc compile` and `dxcc bundle --hybrid-dag` | `dx_open_pack_sim run dx.xyloq` uses the runtime's bundle loader, hybrid DAG and simulated DX-M1 session |
| npu40 | `n40c compile-onnx-pack --bits 8 --mode single --out-headroom 2.5` | `npu40-rt pack-onnx n40.xyloq --cpu-sim` runs one compiled subgraph with zero host graph operations |

The test verifies both bundles with `xyloq verify` and with each backend's
reader. It requires a cosine similarity of at least 0.998 to FP32 on all four
frames for each runtime. It also compares the 1,024 DX-M1 output values with
the compiler simulator and requires a maximum absolute difference of
`5e-5`. The npu40 calibration uses 2.5× output headroom to account for
held-out activations beyond the calibration range.

The smoke test runs on the host. It verifies format admission and numerical
execution of the synthetic model through both runtime paths.

The DX-M1 bundle generated with compiler v0.13.0 also ran on one DX-M1 card
with runtime v0.18.0. The card and runtime simulator produced identical
4,096-byte outputs across four frames. The minimum cosine similarity to FP32
was 0.999961. The npu40 test remains a simulation check.
