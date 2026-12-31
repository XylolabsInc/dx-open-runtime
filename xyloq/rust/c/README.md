# XyloQ 1.0 C and C++ interface

Link the `xyloq_c` static or shared library from the Rust workspace. ABI version 1 provides open, verify, row lookup, checked range reads, indexed program enumeration, mappings, relocation and entry state bindings. A handle owns its open file. Program and state strings borrow the handle and carry explicit lengths. [C header](include/xyloq.h)

Use `xyloq_map_range` with sealed Linux backing files and `xyloq_map_immutable_range` with backing inodes the caller keeps immutable. A mapping may outlive the file handle. Use `xyloq_unmap` after all byte borrows are finished. `xyloq_relocate_into` takes an initialized output buffer and a slot-sorted placement array. Discard the output on an error. The header defines the pointer and buffer contracts for these operations. [Rust mapping and relocation contracts](../README.md#runtime-access)

From the repository root, build the library and smoke test in a temporary directory.

```sh
build_dir="$(mktemp -d "${TMPDIR:-/tmp}/xyloq-c.XXXXXX")"
cargo build --manifest-path rust/Cargo.toml -p xyloq-c --release --locked --target-dir "$build_dir"
cc -std=c11 -O2 -I rust/c/include rust/c/tests/smoke.c \
  -L "$build_dir/release" -Wl,-rpath,"$build_dir/release" -lxyloq_c \
  -o "$build_dir/c-smoke"
"$build_dir/c-smoke" spec/examples/exact.xyloq spec/examples/stateful.xyloq \
  spec/conformance/vectors/valid/group.xyloq
```

The smoke program reports the cost of repeated row lookups and verified three-byte range reads through the C ABI.
