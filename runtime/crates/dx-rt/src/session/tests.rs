// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;
use std::fs;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const MEM_SIZE: u64 = 256 * PAGE;

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dx-rt-weights-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn graphs(&self, weights: &[(&[u8], u32)]) -> (Vec<Container>, Vec<Model>) {
        weights
            .iter()
            .enumerate()
            .map(|(i, &(bytes, rows))| {
                let path = self.0.join(format!("graph{i}"));
                let mut file = fs::File::create(&path).unwrap();
                // Give every graph a different file offset and the same command bytes.
                file.write_all(&vec![0; i]).unwrap();
                file.write_all(b"rmap").unwrap();
                file.write_all(bytes).unwrap();
                let model = Model {
                    rmap: Blob { offset: i as u64, size: 4 },
                    weight: Blob { offset: i as u64 + 4, size: bytes.len() as u32 },
                    commands: 1,
                    input_bytes: rows * 64,
                    output_bytes: rows * 128,
                    output_arena: rows * 128,
                    ..Model::default()
                };
                (Container::open(&path).unwrap(), model)
            })
            .unzip()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[derive(Default)]
struct MockDevice {
    uploads: Vec<(u32, Vec<u8>)>,
}

impl MockDevice {
    fn load(
        &mut self,
        files: &mut [Container],
        models: Vec<Model>,
        weights: &WeightLayout,
        mem_size: u64,
    ) -> Result<(Vec<ResidentGraph>, u64)> {
        let mut graphs: Vec<_> = models.into_iter().map(ResidentGraph::new).collect();
        let top = place_graphs(&mut graphs, weights, mem_size)?;
        upload_graphs(&mut graphs, files, weights, |file, blob, offset| {
            let mut bytes = vec![0; blob.size as usize];
            file.read(blob, &mut bytes)?;
            self.uploads.push((offset, bytes));
            Ok(())
        })?;
        Ok((graphs, top))
    }
}

#[test]
fn same_weights_upload_once_with_separate_commands() {
    let f = Fixture::new();
    let bytes = b"identical weights";
    let (mut files, models) = f.graphs(&[(bytes, 1), (bytes, 16)]);
    let weights = WeightLayout::new(&mut files, &models, true).unwrap();
    let mut device = MockDevice::default();
    let (graphs, _) = device.load(&mut files, models, &weights, MEM_SIZE).unwrap();
    let (decode, prompt) = (graphs[0].request, graphs[1].request);
    assert_eq!(decode.weight_offset, prompt.weight_offset);
    assert_eq!((decode.weight_offset2, prompt.weight_offset2), (0, 0));
    assert_ne!(decode.cmd_offset, prompt.cmd_offset);
    assert_eq!(
        device.uploads,
        [
            (decode.cmd_offset, b"rmap".to_vec()),
            (decode.weight_offset, bytes.to_vec()),
            (prompt.cmd_offset, b"rmap".to_vec())
        ]
    );
}

#[test]
fn same_sample_with_different_weights_stays_separate() {
    let f = Fixture::new();
    let bytes = vec![5; (256 << 10) + 128];
    let mut other = bytes.clone();
    let different = other.len() - 48;
    other[different] ^= 1;
    let (mut files, models) = f.graphs(&[(&bytes, 1), (&other, 1), (&bytes, 16), (&other, 16)]);
    let weights = WeightLayout::new(&mut files, &models, true).unwrap();
    let mut device = MockDevice::default();
    let (graphs, _) = device.load(&mut files, models, &weights, MEM_SIZE).unwrap();
    let offsets: Vec<_> = graphs.iter().map(|g| g.request.weight_offset).collect();
    assert_ne!(offsets[0], offsets[1]);
    assert_eq!(&offsets[..2], &offsets[2..]);
    assert_eq!(device.uploads.len(), 6);
    assert_eq!(device.uploads[1], (offsets[0], bytes));
    assert_eq!(device.uploads[3], (offsets[1], other));
}

#[test]
fn three_graphs_share_one_resident_weight_blob() {
    let f = Fixture::new();
    let bytes = vec![7; PAGE as usize + 1];
    let (mut files, models) = f.graphs(&[(&bytes, 1), (&bytes, 16), (&bytes, 128)]);
    let weights = WeightLayout::new(&mut files, &models, true).unwrap();
    let memory = weights.memory;
    assert_eq!(memory.shared_weight_bytes, 4 * PAGE);
    assert_eq!(memory.graph_bytes, 5 * PAGE);
    assert_eq!(memory.io_bytes, 6 * PAGE);
    assert_eq!(memory.device_bytes(), 12 * PAGE);
    let mut device = MockDevice::default();
    assert!(device.load(&mut files, models.clone(), &weights, 11 * PAGE).is_err());
    assert!(device.uploads.is_empty());
    let (graphs, top) = device.load(&mut files, models, &weights, 12 * PAGE).unwrap();
    assert_eq!(top - PAGE, memory.io_bytes);
    assert!(graphs.iter().all(|g| g.request.weight_offset == graphs[0].request.weight_offset));
    assert_eq!(device.uploads.len(), 4);
}

#[test]
fn opt_out_restores_original_memory_map() {
    if std::env::var("DX_NO_WEIGHT_SHARE").as_deref() != Ok("1") {
        let name = concat!(module_path!(), "::opt_out_restores_original_memory_map").split_once("::").unwrap().1;
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env("DX_NO_WEIGHT_SHARE", "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        return;
    }
    let f = Fixture::new();
    let bytes = vec![3; PAGE as usize + 1];
    let (files, models) = f.graphs(&[(&bytes, 1), (&bytes, 16), (&bytes, 128)]);
    let SessionPlan { mut files, models, weights } = SessionPlan::prepare(files, models).unwrap();
    assert_eq!(weights.memory.shared_weight_bytes, 0);
    assert_eq!(weights.memory.device_bytes(), 16 * PAGE);
    let mut device = MockDevice::default();
    let (graphs, top) = device.load(&mut files, models, &weights, MEM_SIZE).unwrap();
    assert_eq!(top, MEM_SIZE - 9 * PAGE);
    for (i, graph) in graphs.iter().enumerate() {
        let weight = MEM_SIZE - (3 * i as u64 + 2) * PAGE;
        assert_eq!(u64::from(graph.request.weight_offset), weight);
        assert_eq!(u64::from(graph.request.cmd_offset), weight - PAGE);
    }
    assert_eq!(device.uploads.len(), 6);
}
