use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use xyloq::{DEFAULT_BUDGET, Error, OpenOptions, Reader, RowSpec, SigningKey, TrustPolicy, Writer};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("xyloq-test-{}-{now}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn manifest() -> xyloq::Value {
    json!({
        "requires": {}, "optional": {}, "assets": {}, "programs": {}, "extra": {},
        "graph": {
            "sets": {}, "resources": {}, "states": {},
            "functions": {"f":{"in":[["x","u8"]],"body":[],"out":["x"]}},
            "entries": {"entry": {"fn":"f", "in":[["x","u8",[],"1"]], "out":[["y","u8",[],"1"]],
                                  "bounds":{}, "read":[], "write":[]}},
        }
    })
}

#[test]
fn signed_atomic_writer_and_pinned_parallel_reads() {
    fn write(path: &Path, value: u8, signer: Option<&SigningKey>) -> Reader {
        let mut writer = Writer::new(path, DEFAULT_BUDGET).unwrap();
        let data = vec![value; (1 << 20) + 8];
        writer
            .add_row(
                RowSpec {
                    name: "bytes",
                    dtype: "blob",
                    shape: &[],
                    part: 1,
                    length: data.len() as u64,
                },
                data.as_slice(),
            )
            .unwrap();
        writer.finish(manifest(), signer).unwrap()
    }

    let dir = Scratch::new();
    let path = dir.0.join("model.xyloq");
    let signer = SigningKey::from_bytes(&[0x27; 32]);
    let first = write(&path, 7, Some(&signer));
    assert!(matches!(Reader::open(&path), Err(Error::Policy(_))));
    let options = OpenOptions {
        trust: TrustPolicy {
            require_signature: true,
            expected_root: Some(first.root()),
            public_keys: vec![signer.verifying_key().to_bytes()],
        },
        ..Default::default()
    };
    let pinned = Reader::open_with(&path, &options).unwrap();
    assert_eq!(pinned.root(), first.root());
    let next = write(&path, 8, None);
    let mut buf = [0; 8];
    next.read_range("bytes", (1 << 20) - 4, &mut buf).unwrap();
    assert_eq!(buf, [8; 8]);
    assert!(matches!(
        Reader::open_with(&path, &options),
        Err(Error::Policy(_))
    ));

    for original in [&first, &pinned] {
        original.verify().unwrap();
        std::thread::scope(|group| {
            for _ in 0..4 {
                group.spawn(|| {
                    for _ in 0..4 {
                        let mut bytes = [0; 8];
                        original
                            .read_range("bytes", (1 << 20) - 4, &mut bytes)
                            .unwrap();
                        assert_eq!(bytes, [7; 8]);
                    }
                });
            }
        });
    }
}

#[test]
fn typed_dispatch_and_relocation() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let reader = Reader::open(root.join("spec/conformance/vectors/valid/group.xyloq")).unwrap();
    reader.verify().unwrap();
    let program = reader.program("p").unwrap();
    let schedule = reader.schedule("p").unwrap();
    let serialized = schedule.encode().unwrap();
    let mut on_disk = vec![0; serialized.len()];
    reader
        .read_range(program.schedule, 0, &mut on_disk)
        .unwrap();
    assert_eq!(serialized, on_disk);
    let variant = schedule.variants.first().unwrap().key;
    let placed = BTreeMap::from([(6, 0), (7, 0), (8, 0x30000000C), (10, 0x30000001C)]);
    let images = reader.relocate("p", variant, &placed, 4096).unwrap();
    assert!(!images.is_empty());
    for (&id, expected) in &images {
        let mut output = vec![0; expected.len()];
        reader
            .relocate_into(
                "p",
                variant,
                id,
                |slot| placed.get(&slot).copied(),
                &mut output,
            )
            .unwrap();
        assert_eq!(&output, expected);
        assert!(
            reader
                .relocate_into("p", variant, id, |_| None, &mut output)
                .is_err()
        );
        assert!(
            reader
                .relocate_into(
                    "p",
                    variant,
                    id,
                    |slot| placed.get(&slot).copied(),
                    &mut output[1..]
                )
                .is_err()
        );
    }
    if let Some(first) = images.get(&6) {
        assert_eq!(
            u64::from_le_bytes(first[..8].try_into().unwrap()),
            0x301234567890120c
        );
    }
    assert!(matches!(
        reader.relocate("p", variant, &placed, 0),
        Err(Error::Limit(_))
    ));
    let mut original = vec![0; serialized.len()];
    reader
        .read_range(program.schedule, 0, &mut original)
        .unwrap();
    assert_eq!(serialized, original);
}

#[test]
fn text_rejects_duplicate_escaped_keys_and_out_of_width_patch_values() {
    assert!(xyloq::parse_text(br#"{"x":0,"\u0078":1}"#).is_err());
    assert!(xyloq::parse_text(br#"{"x":{"y":0,"y":1}}"#).is_err());
    let schedule = json!({"slots":[],"tables":[],"variants":[],
        "patches":[[0,0,0,64,0,0,1,i64::MIN,u64::MAX,8,0]]});
    let p = xyloq::dispatch::Schedule::from_text(&schedule).unwrap();
    assert_eq!(p.patches[0].delta, i64::MIN);
    assert_eq!(p.patches[0].expected, u64::MAX);
    let mut schedule = schedule;
    schedule["patches"][0][7] = json!(u64::MAX);
    assert!(xyloq::dispatch::Schedule::from_text(&schedule).is_err());
}

#[test]
#[allow(unsafe_code)]
fn verified_mapping_checks_only_intersecting_blocks_and_pins_the_part() {
    use std::os::unix::fs::FileExt;

    const BLOCK: u64 = 1 << 20;
    let dir = Scratch::new();
    let path = dir.0.join("mapped.xyloq");
    let mut writer = Writer::new(&path, DEFAULT_BUDGET).unwrap();
    writer
        .add_row(
            RowSpec {
                name: "a",
                dtype: "blob",
                shape: &[],
                part: 1,
                length: 1,
            },
            &[0][..],
        )
        .unwrap();
    let mut contents = vec![0x5a; BLOCK as usize + 17];
    contents[BLOCK as usize..].fill(0xc3);
    writer
        .add_row(
            RowSpec {
                name: "b",
                dtype: "blob",
                shape: &[],
                part: 1,
                length: contents.len() as u64,
            },
            contents.as_slice(),
        )
        .unwrap();
    let file = writer.finish(manifest(), None).unwrap();
    let part = fs::read_dir(&dir.0)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|p| p.extension().is_some_and(|ext| ext == "xqp"))
        .unwrap();

    // SAFETY: This test owns the part. Until the view is dropped, it only
    // renames the part and reads the already mapped inode.
    let region = unsafe { file.map_immutable_range("b", BLOCK - 3..BLOCK + 5) }.unwrap();
    assert_eq!(&*region, &[0x5a, 0x5a, 0x5a, 0xc3, 0xc3, 0xc3, 0xc3, 0xc3]);
    let moved = dir.0.join("immutable-part");
    fs::rename(&part, &moved).unwrap();
    drop(file);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| assert_eq!(region[3..], [0xc3; 5]));
        }
    });
    drop(region);

    fs::OpenOptions::new()
        .write(true)
        .open(&moved)
        .unwrap()
        .write_all_at(&[0], 4096 + BLOCK + 6)
        .unwrap();
    fs::rename(moved, &part).unwrap();
    let file = Reader::open(path).unwrap();
    // SAFETY: The mutation has completed and no descriptor will modify this inode during mapping.
    let first = unsafe { file.map_immutable_range("b", 1..3) }.unwrap();
    assert_eq!(first.as_slice(), &[0x5a; 2]);
    // SAFETY: The same immutable part is used. The corrupted second block must be refused.
    let bad = unsafe { file.map_immutable_range("b", BLOCK - 1..BLOCK + 1) };
    assert!(matches!(bad, Err(Error::Invalid("block digest"))));
    assert!(file.verify().is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn safe_mapping_requires_permanent_kernel_seals() {
    use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, memfd_create};
    use std::os::fd::AsRawFd;

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../spec/examples/exact.xyloq");
    let mut memfd = fs::File::from(memfd_create("xyloq-test", MemfdFlags::ALLOW_SEALING).unwrap());
    std::io::copy(&mut fs::File::open(path).unwrap(), &mut memfd).unwrap();
    let reader = Reader::open(format!("/proc/self/fd/{}", memfd.as_raw_fd())).unwrap();
    assert!(matches!(
        reader.map_range("weight", 1..4),
        Err(Error::Policy(_))
    ));
    fcntl_add_seals(
        &memfd,
        SealFlags::WRITE | SealFlags::SHRINK | SealFlags::GROW,
    )
    .unwrap();
    let mapped = reader.map_range("weight", 1..4).unwrap();
    assert_eq!(&*mapped, &[0x77, 0x88, 0x88]);
    assert!(memfd.set_len(0).is_err());
    drop(reader);
    drop(memfd);
    std::thread::spawn(move || assert_eq!(&*mapped, &[0x77, 0x88, 0x88]))
        .join()
        .unwrap();
}

#[test]
fn state_bindings_and_schedule_views_share_validated_data() {
    fn assert_shared<T: Send + Sync>(_: &T) {}
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../spec/examples/stateful.xyloq");
    let reader = Reader::open(path).unwrap();
    assert_shared(&reader);
    let program = reader.program("model").unwrap();
    assert_shared(&program);
    assert!(std::ptr::eq(
        program.plan(),
        reader.schedule("model").unwrap()
    ));
    assert_shared(&program.plan().variants());
    assert_shared(&program.plan().patches());
    assert_shared(&program.plan().tables());
    let variant = program.plan().variants().next().unwrap();
    assert_shared(&variant.steps());
    assert_eq!(variant.steps().len(), 3);

    let portable = reader.entry("model").unwrap();
    assert_eq!(portable.state_reads().next().unwrap().slot, None);
    let bound = {
        let name = String::from("model");
        reader.bind_entry(&name, &name, 1).unwrap()
    };
    assert_shared(&bound);
    assert_shared(&bound.state_reads());
    assert_eq!(bound.variant_key(), Some(1));
    let reads: Vec<_> = bound.state_reads().collect();
    let writes: Vec<_> = bound.state_writes().collect();
    for (i, (input, output)) in reads.iter().zip(&writes).enumerate() {
        assert_shared(input);
        assert_eq!(input.position, i + 1);
        assert_eq!(input.slot, Some(i as u32 + 1));
        assert_eq!(input.slot, output.slot);
        assert_eq!(input.dtype, "f32");
        assert_eq!(input.maximum_bytes(), 128);
        assert_eq!(input.initializer, None);
        assert!(input.shape().eq([
            xyloq::StateAxis::Bounded {
                initial: 0,
                maximum: 8
            },
            xyloq::StateAxis::Fixed(4),
        ]));
    }
    assert_eq!(reads[0].name, "model.K");
    assert_eq!(reads[1].name, "model.V");
    assert!(reader.bind_entry("draft", "model", 1).is_err());
    assert!(reader.bind_entry("model", "model", 0).is_err());
}

#[test]
fn short_future_preludes_report_unsupported_fields() {
    let dir = Scratch::new();
    let path = dir.0.join("future.xyloq");
    for header in [
        b"XYLOQ\r\n\x1a\x02\x00".as_slice(),
        b"XYLOQ\r\n\x1a\x01\x00\x00\x00\x02".as_slice(),
        b"XYLOQ\r\n\x1a\x01\x00\x00\x00\x01\x02".as_slice(),
    ] {
        fs::write(&path, header).unwrap();
        assert!(matches!(Reader::open(&path), Err(Error::Unsupported(_))));
    }
    fs::write(&path, b"XYLOQ\r\n\x1a\x01\x00\x00\x00\x01").unwrap();
    assert!(matches!(Reader::open(&path), Err(Error::Invalid(_))));
}
