use serde_json::json;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;
use xyloq::Reader;

fn sample_ns(repeats: u128, mut run: impl FnMut()) -> [u128; 7] {
    let measure = |run: &mut dyn FnMut()| {
        let start = Instant::now();
        for _ in 0..repeats {
            run();
        }
        start.elapsed().as_nanos() / repeats
    };
    measure(&mut run);
    std::array::from_fn(|_| measure(&mut run))
}

fn median(samples: [u128; 7]) -> u128 {
    let mut sorted = samples;
    sorted.sort_unstable();
    assert!(sorted[3] < 1_000_000_000, "operation exceeded 1 s median");
    sorted[3]
}

#[allow(unsafe_code)]
fn main() -> xyloq::Result<()> {
    let mut arguments = std::env::args_os().skip(1);
    let checkpoint = arguments.next().expect("provide a benchmark checkpoint");
    let program_file = arguments
        .next()
        .expect("provide the group conformance file");
    assert!(arguments.next().is_none());

    let model = Reader::open(checkpoint)?;
    let length = 16 << 20;
    let range = 7..7 + length as u64;
    let row = model
        .rows()
        .find(|row| row.len >= range.end)
        .expect("16 MiB row");
    // SAFETY: The benchmark owns the generated checkpoint. Its inode is kept
    // immutable from the end of conversion until all views are dropped here.
    let map = || unsafe { model.map_immutable_range(row.name, range.clone()) };
    let mut copied = vec![0; length];
    model.read_range(row.name, range.start, &mut copied)?;
    assert_eq!(map()?.as_slice(), copied);
    let copy_ns = sample_ns(1, || {
        model
            .read_range(row.name, range.start, &mut copied)
            .unwrap();
        black_box(&copied);
    });
    let mapped_ns = sample_ns(1, || {
        black_box(map().unwrap().as_slice());
    });

    let program = Reader::open(program_file)?;
    let schedule = program.schedule("p")?;
    let variant = schedule
        .variants()
        .next()
        .expect("group fixture variant")
        .key;
    let placements = BTreeMap::from([(6, 0), (7, 0), (8, 0x30000000c), (10, 0x30000001c)]);
    let images = program.relocate("p", variant, &placements, 4096)?;
    let mut output = vec![0; images[&6].len()];
    let relocate = |buf: &mut [u8]| {
        program.relocate_into("p", variant, 6, |slot| placements.get(&slot).copied(), buf)
    };
    relocate(&mut output)?;
    assert_eq!(output, images[&6]);
    assert_eq!(&output[..8], &0x301234567890120cu64.to_le_bytes());
    let reuse_ns = sample_ns(1000, || {
        relocate(&mut output).unwrap();
        black_box(&output);
    });
    let allocate_ns = sample_ns(1000, || {
        let mut temporary = vec![0; output.len()];
        relocate(&mut temporary).unwrap();
        black_box(&temporary);
    });
    let results = json!({
        "range_bytes": length,
        "copy_samples_ns": copy_ns,
        "copy_median_ns": median(copy_ns),
        "mmap_samples_ns": mapped_ns,
        "mmap_median_ns": median(mapped_ns),
        "relocation_bytes": output.len(),
        "relocations_per_sample": 1000,
        "relocate_reuse_samples_ns": reuse_ns,
        "relocate_reuse_median_ns": median(reuse_ns),
        "relocate_allocate_samples_ns": allocate_ns,
        "relocate_allocate_median_ns": median(allocate_ns),
    });
    println!("{results:#}");
    Ok(())
}
