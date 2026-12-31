# XyloQ 1.0 Rust crate

`Reader::open` validates the manifest, index and inline schedules. `Reader::verify` checks every payload block and relocation template. `Reader::read_range` and `Reader::copy_range` check each intersecting block and use byte offsets into an unpadded row.

```rust
use xyloq::Reader;

fn main() -> xyloq::Result<()> {
    let model = Reader::open("spec/examples/exact.xyloq")?;
    model.verify()?;
    let mut prefix = [0; 4];
    model.read_range("weight", 0, &mut prefix)?;
    println!("{} rows", model.rows().len());
    Ok(())
}
```

The reader keeps an open primary descriptor and pins its directory. Positional reads compare payload blocks against the opened metadata and use at most one 1 MiB block of working space. The metadata budget covers encoded metadata and limits JSON tokens and implicit schedule references.

## Runtime access

- `map_range(row, start..end)` returns a read-only `MappedBytes` from Linux files with permanent write, grow and shrink seals. Offsets are relative to the unpadded row. The reader verifies every intersecting block in the mapping before exposing the requested bytes. The mapping may outlive the `Reader`. [Linux file seals](https://man7.org/linux/man-pages/man2/F_GET_SEALS.2const.html)
- `unsafe map_immutable_range(row, start..end)` also accepts ordinary files on Linux and macOS. The caller keeps the selected inode and its contents immutable for the entire mapping lifetime. This includes detached part files. The crate uses a read-only OS mapping and a borrowed slice to expose file-backed bytes without a payload copy. Use `read_range` for a backing file whose immutability cannot be guaranteed. [Memory mapping](https://man7.org/linux/man-pages/man2/mmap.2.html) · [Runtime benchmark](examples/runtime_bench.rs)
- `program.plan().variants()`, `variant.steps()`, `program.plan().patches()` and `program.plan().tables()` iterate the typed data validated during Open. `Reader::schedule(name)` borrows that same schedule.
- `entry(name)` exposes ordered state reads and writes. `bind_entry(entry, program, variant)` resolves them to slot IDs and checks capacity. Each binding gives its signature position, dtype, fixed or bounded extents, initializer and maximum byte size.
- `relocate_into(program, variant, slot, placement, output)` verifies and patches a variant's image in an exact-length caller buffer. The placement callback supplies the placed address for each requested slot. Discard the buffer on any error. `relocate` remains available for a budgeted collection of allocated patched images.

The reader, mapped bytes and borrowed plan and entry data implement `Send` and `Sync`. Use an independent writable buffer for each concurrent relocation.

On one logical CPU on the Linux benchmark host, a verified 16 MiB checkpoint range took a median 14.402 ms to map and 15.899 ms to copy. Relocating the same 16-byte fixture image took 7.711 µs in a reused caller buffer and 7.653 µs with a fresh allocation per image. Both measurements checked byte equality and used seven samples after one warm-up. [Runtime benchmark](examples/runtime_bench.rs)

Use `OpenOptions::trust` to pass trusted raw Ed25519 public keys, pin a root or require signing. Use `dispatch::PromisePolicy` to filter programs by numerical eligibility. The caller checks the target ABI, capabilities, placement and execution authority before running a program.

`Writer::new` spools rows in ASCII name order. Pass an exact length and an EOF-terminated byte stream to `add_row`. Write an encoded `dispatch::Schedule` as an inline blob, then use `program_subject(graph, function)` when binding programs to their function closures and captured tensors. `finish` validates the staged result, publishes parts and atomically replaces the primary. Existing open readers keep the earlier primary. Retain its external parts while those readers use it.

The [C ABI](c/README.md) builds from the same Cargo workspace.
