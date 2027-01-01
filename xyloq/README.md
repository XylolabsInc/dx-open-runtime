# XyloQ 1.0

XyloQ 1.0 stores inference graphs, tensors, state declarations and optional
device programs. See the [format specification](spec/SPEC.md) for the file layout.

## Quickstart with agents

Give your coding agent this prompt.

```text
Use XyloQ 1.0 from this checkout. Read spec/SPEC.md.
Build the Rust workspace with Cargo.lock and run spec/conformance/check.py
against the xyloq binary. Use Reader and Writer at the container boundary
and check the caller's trust and target policy before dispatch.
```

## Slowstart for humans

Use Rust 1.101 or later and Python 3.10 or later on Linux or macOS. Run these
commands from the `xyloq/` directory to build the CLI and inspect the portable
example.

```sh
build_dir="$(mktemp -d "${TMPDIR:-/tmp}/xyloq.XXXXXX")"
cargo build --manifest-path rust/Cargo.toml --workspace --release --locked --target-dir "$build_dir"
"$build_dir/release/xyloq" info spec/examples/tiny.xyloq
"$build_dir/release/xyloq" verify spec/examples/exact.xyloq
"$build_dir/release/xyloq" pack spec/examples/exact.json "$build_dir/example.xyloq"
"$build_dir/release/xyloq" diff spec/examples/exact.xyloq "$build_dir/example.xyloq"
python3 spec/conformance/check.py -- "$build_dir/release/xyloq"
```

Run Python file operations from this checkout with `PYTHONPATH=python python3 -m xyloq`. Use `from-safetensors INPUT OUTPUT` and `to-safetensors INPUT OUTPUT` to convert plain tensors. Install the `graph` extra for the NumPy reference evaluator and the `signatures` extra for Ed25519 verification. [Rust API](rust/README.md) · [C ABI](rust/c/README.md) · [Conformance](spec/conformance/README.md)

After checking row digests, a runtime can borrow row bytes from a read-only
mapping, walk typed schedules and entry state bindings, and relocate instruction
images into its own buffers. [Runtime interfaces](rust/README.md)

The [XyloQ smoke test](../docs/xyloq-e2e.md) runs bundles from both compilers
through the runtime simulators.

## File contents

| Contents | Representation |
| --- | --- |
| File identity | Version, root digest and optional signature |
| Graph | Functions, typed ports, state and resource declarations |
| Row index | Sorted names, types, shapes, byte extents and block digests |
| Payload | Dense tensors and opaque assets, inline or in sibling parts |
| Device programs | Target, subject, numerical promise, compact schedule and instruction images |

## Size and opening time

The files contain the same 105 tensors and 267,942,120 tensor bytes from a pinned DistilBERT checkpoint. The GGUF and XyloQ files were generated from the safetensors checkpoint with the original names, dtypes, shapes and bytes. The comparison covers tensor storage and metadata opening. [Public checkpoint](https://huggingface.co/distilbert/distilbert-base-uncased/blob/12040accade4e8a0f71eabdb258fecc2e7e948be/model.safetensors)

| Reader | File bytes | Median open |
| --- | ---: | ---: |
| safetensors 0.8.0 | 267,954,768 | 0.283 ms |
| GGUF 0.19.0 | 267,951,040 | 6.386 ms |
| XyloQ 1.0 Rust | 268,029,952 | 0.150 ms |
| XyloQ 1.0 Python | 268,029,952 | 1.147 ms |

These are seven warm-cache measurements per reader after one warm-up, on one logical CPU on x86-64 Linux. Each measurement starts after imports. The timer covers metadata opening. Full payload verification is a separate operation. [Benchmark script](tests/benchmark.py)

## License

Apache-2.0. Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. [LICENSE](LICENSE) · [NOTICE](NOTICE)
