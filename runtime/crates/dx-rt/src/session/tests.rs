// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;
use std::fs;
use std::io::Write as _;
use std::os::unix::fs::FileExt as _;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const MEM_SIZE: u64 = 256 * PAGE;
const RMAP: [u8; 960] = [3; 960];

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

    fn graphs(&self, weights: &[(&[u8], u32)]) -> Vec<PathBuf> {
        weights
            .iter()
            .enumerate()
            .map(|(i, &(bytes, rows))| {
                let path = self.0.join(format!("graph{i}.dxnn"));
                write_graph(&path, bytes, rows);
                path
            })
            .collect()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn write_graph(path: &Path, weights: &[u8], rows: u32) {
    let memory = |name: &str, bytes| format!(r#"{{"name":"{name}","type":"DRAM","offset":0,"size":{bytes}}}"#);
    let tensor = |name: &str, channels, region: &str| {
        format!(
            r#"{{"name":"{name}","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":16,"scale":null,"bias":null,"transpose":"CHANNEL_FIRST_TO_LAST","memory":{region},"shape":[1,{channels},1,{rows}],"shape_encoded":[1,1,{rows},{channels}]}}"#
        )
    };
    let input = memory("INPUT", rows as usize * 64);
    let output = memory("OUTPUT", rows as usize * 128);
    let weight = memory("WEIGHT", weights.len());
    let rmap = memory("RMAP", RMAP.len());
    let temp = memory("TEMP", 0);
    let graph =
        r#"{"graphs":[{"name":"linear","device":"NPU"}],"toposort_order":["linear"],"inputs":["x"],"outputs":["y"]}"#;
    let info = format!(
        r#"{{"name":"linear","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":1}},"memory":[{rmap},{weight},{input},{output},{temp}],"inputs":[{}],"outputs":[{}]}}"#,
        tensor("x", 16, &input),
        tensor("y", 32, &output)
    );
    let mut size = 0;
    let mut section = |kind: &str, len| {
        let offset = size;
        size += len;
        format!(r#"{{"type":"{kind}","offset":{offset},"size":{len}}}"#)
    };
    let graph_meta = section("str", graph.len());
    let info_meta = section("str", info.len());
    let weight_blob = section("bytes", weights.len());
    let rmap_blob = section("bytes", RMAP.len());
    let mut offset = 32;
    let header = loop {
        let text = format!(
            r#"{{"version":9,"schema_version":1,"payload_offset":{offset},"payload_size":{size},"hw_config":{{"chip_version":"M1A","mac":4}},"data":{{"graph_info":{graph_meta},"compiled_data":{{"M1A_4K":{{"linear":{{"rmap_info":{info_meta},"rmap":{rmap_blob},"weight":{weight_blob}}}}}}}}}}}"#
        );
        if offset == 32 + text.len() {
            break text;
        }
        offset = 32 + text.len();
    };
    let mut file = fs::File::create(path).unwrap();
    for word in [u32::from_le_bytes(*b"DXNN"), 9, header.len() as u32, 0, dxnn::crc32(header.as_bytes()), 0, 0, 0] {
        file.write_all(&word.to_le_bytes()).unwrap();
    }
    for bytes in [header.as_bytes(), graph.as_bytes(), info.as_bytes(), weights, &RMAP] {
        file.write_all(bytes).unwrap();
    }
}

#[derive(Default)]
struct MockDevice {
    uploads: Vec<(u32, Vec<u8>)>,
}

impl MockDevice {
    fn load(&mut self, plan: &SessionPlan, mem_size: u64) -> Result<(Vec<ResidentGraph>, u64)> {
        let mut graphs: Vec<_> = plan.models.iter().cloned().map(ResidentGraph::new).collect();
        let top = place_graphs(&mut graphs, &plan.weights, mem_size)?;
        upload_graphs(&mut graphs, &plan.paths, &plan.weights, |bytes, offset| {
            self.uploads.push((offset, bytes.to_vec()));
            Ok(())
        })?;
        Ok((graphs, top))
    }
}

#[test]
fn same_weights_upload_once_with_separate_commands() {
    let f = Fixture::new();
    let bytes = b"identical weights";
    let files = f.graphs(&[(bytes, 1), (bytes, 16)]);
    let plan = SessionPlan::open_with_sharing(&files, true).unwrap();
    let mut device = MockDevice::default();
    let (graphs, _) = device.load(&plan, MEM_SIZE).unwrap();
    let (decode, prompt) = (graphs[0].request, graphs[1].request);
    assert_eq!(decode.weight_offset, prompt.weight_offset);
    assert_eq!((decode.weight_offset2, prompt.weight_offset2), (0, 0));
    assert_ne!(decode.cmd_offset, prompt.cmd_offset);
    assert_eq!(
        device.uploads,
        [
            (decode.cmd_offset, RMAP.to_vec()),
            (decode.weight_offset, bytes.to_vec()),
            (prompt.cmd_offset, RMAP.to_vec())
        ]
    );
}

#[test]
fn different_weights_stay_separate() {
    let f = Fixture::new();
    let bytes = vec![5; CHUNK_BYTES + 128];
    let mut other = bytes.clone();
    let different = other.len() - 48;
    other[different] ^= 1;
    let files = f.graphs(&[(&bytes, 1), (&other, 1), (&bytes, 16), (&other, 16)]);
    let plan = SessionPlan::open_with_sharing(&files, true).unwrap();
    let mut device = MockDevice::default();
    let (graphs, _) = device.load(&plan, MEM_SIZE).unwrap();
    let offsets: Vec<_> = graphs.iter().map(|g| g.request.weight_offset).collect();
    assert_ne!(offsets[0], offsets[1]);
    assert_eq!(&offsets[..2], &offsets[2..]);
    assert_eq!(device.uploads.len(), 8);
    for (uploads, offset, expected) in
        [(&device.uploads[1..3], offsets[0], bytes), (&device.uploads[4..6], offsets[1], other)]
    {
        let got: Vec<_> = uploads.iter().flat_map(|(_, bytes)| bytes.iter().copied()).collect();
        assert_eq!(uploads[0].0, offset);
        assert_eq!(uploads[1].0, offset + CHUNK_BYTES as u32);
        assert_eq!(got, expected);
    }
}

#[test]
fn weight_edit_after_planning_cannot_change_shared_upload() {
    let f = Fixture::new();
    let bytes = vec![7; CHUNK_BYTES + 9];
    let files = f.graphs(&[(&bytes, 1), (&bytes, 16)]);
    let plan = SessionPlan::open_with_sharing(&files, true).unwrap();
    let weight = plan.models()[0].weight;
    fs::OpenOptions::new().write(true).open(&files[0]).unwrap().write_all_at(b"edited", weight.offset).unwrap();

    let mut device = MockDevice::default();
    let (graphs, _) = device.load(&plan, MEM_SIZE).unwrap();
    let offset = graphs[0].request.weight_offset;
    assert_eq!(offset, graphs[1].request.weight_offset);
    assert_eq!(
        device.uploads,
        [
            (graphs[0].request.cmd_offset, RMAP.to_vec()),
            (offset, bytes[..CHUNK_BYTES].to_vec()),
            (offset + CHUNK_BYTES as u32, bytes[CHUNK_BYTES..].to_vec()),
            (graphs[1].request.cmd_offset, RMAP.to_vec())
        ]
    );
}

#[test]
fn shared_weight_readback_reports_corruption() {
    let f = Fixture::new();
    let a = vec![7; CHUNK_BYTES + 9];
    let b = vec![8; 5];
    let private = [9];
    let files = f.graphs(&[(&a, 1), (&b, 1), (&a, 16), (&b, 16), (&a, 128), (&private, 1)]);
    let plan = SessionPlan::open_with_sharing(&files, true).unwrap();
    let mut device = MockDevice::default();
    let (graphs, _) = device.load(&plan, MEM_SIZE).unwrap();
    let weights = SharedWeights::new(&graphs, &plan.weights).unwrap();
    let verify = |device: &MockDevice| {
        weights
            .verify(|at, dst| {
                let (_, bytes) = device.uploads.iter().find(|(offset, _)| *offset == at).expect("resident chunk");
                dst.copy_from_slice(bytes);
                Ok(())
            })
            .unwrap()
    };
    let bytes = (a.len() + b.len()) as u64;
    assert_eq!(verify(&device), SharedWeightReport { regions: 2, bytes, matches: 2, mismatches: 0 });
    let payload = graphs[0].request.weight_offset + CHUNK_BYTES as u32;
    device.uploads.iter_mut().find(|(at, _)| *at == payload).unwrap().1[0] ^= 1;
    let report = verify(&device);
    assert_eq!(report, SharedWeightReport { regions: 2, bytes, matches: 1, mismatches: 1 });
    assert!(report.check("post_run").is_err());
}

#[test]
fn three_graphs_share_one_resident_weight_blob() {
    let f = Fixture::new();
    let bytes = vec![7; PAGE as usize + 1];
    let files = f.graphs(&[(&bytes, 1), (&bytes, 16), (&bytes, 128)]);
    let plan = SessionPlan::open_with_sharing(&files, true).unwrap();
    let memory = plan.memory();
    assert_eq!(memory.shared_weight_bytes, 4 * PAGE);
    assert_eq!(memory.graph_bytes, 5 * PAGE);
    assert_eq!(memory.io_bytes, 6 * PAGE);
    assert_eq!(memory.device_bytes(), 12 * PAGE);
    let mut device = MockDevice::default();
    assert!(device.load(&plan, 11 * PAGE).is_err());
    assert!(device.uploads.is_empty());
    let (graphs, top) = device.load(&plan, 12 * PAGE).unwrap();
    assert_eq!(top - PAGE, memory.io_bytes);
    assert!(graphs.iter().all(|g| g.request.weight_offset == graphs[0].request.weight_offset));
    assert_eq!(device.uploads.len(), 4);
}

#[test]
fn arena_budget_includes_the_batch_window_and_registered_groups() {
    let f = Fixture::new();
    let rows = 3000;
    let paths = f.graphs(&[(b"a", rows), (b"b", rows), (b"c", rows)]);
    let plan = SessionPlan::open(&paths).unwrap();
    let single = align_page(u64::from(rows) * (64 + 128));
    let group = align_page(u64::from(rows) * (64 + 3 * 128));
    let batch = u64::from(dx_uapi::FAST_MAX_MAPPING) - PAGE;
    assert!(single < batch && group > batch);
    for submission in [Submission::Combined, Submission::Split] {
        assert_eq!(plan.memory_for(submission, &[], None).unwrap().io_bytes, single);
    }
    for submission in [Submission::Automatic, Submission::Fast] {
        assert_eq!(plan.memory_for(submission, &[], None).unwrap().io_bytes, batch);
        assert_eq!(plan.memory_for(submission, &[], Some(&(0..3))).unwrap().io_bytes, single);
        assert_eq!(plan.memory_for(submission, &[(0, 3)], None).unwrap().io_bytes, group);
    }
    let singleton = SessionPlan::open(&paths[..1]).unwrap();
    assert_eq!(singleton.memory_for(Submission::Fast, &[], None).unwrap().io_bytes, single);
}

#[test]
fn opt_out_restores_original_memory_map() {
    if std::env::var("DX_NO_WEIGHT_SHARE").as_deref() != Ok("1") {
        let name = concat!(module_path!(), "::opt_out_restores_original_memory_map").split_once("::").unwrap().1;
        let output = Command::new(std::env::current_exe().unwrap())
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
    let files = f.graphs(&[(&bytes, 1), (&bytes, 16), (&bytes, 128)]);
    let plan = SessionPlan::open(&files).unwrap();
    assert_eq!(plan.memory().shared_weight_bytes, 0);
    assert_eq!(plan.memory().device_bytes(), 16 * PAGE);
    let mut device = MockDevice::default();
    let (graphs, top) = device.load(&plan, MEM_SIZE).unwrap();
    assert_eq!(top, MEM_SIZE - 9 * PAGE);
    for (i, graph) in graphs.iter().enumerate() {
        let weight = MEM_SIZE - (3 * i as u64 + 2) * PAGE;
        assert_eq!(u64::from(graph.request.weight_offset), weight);
        assert_eq!(u64::from(graph.request.cmd_offset), weight - PAGE);
    }
    assert_eq!(device.uploads.len(), 6);
}

#[test]
fn planning_and_upload_open_one_graph_at_a_time() {
    let marker = "DX_TEST_LOW_NOFILE";
    if std::env::var_os(marker).is_none() {
        let name =
            concat!(module_path!(), "::planning_and_upload_open_one_graph_at_a_time").split_once("::").unwrap().1;
        for disabled in ["0", "1"] {
            let output = Command::new("sh")
                .args(["-c", "ulimit -n 64 && exec \"$@\"", "sh"])
                .arg(std::env::current_exe().unwrap())
                .args(["--exact", name])
                .env(marker, "1")
                .env("DX_NO_WEIGHT_SHARE", disabled)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        return;
    }
    let f = Fixture::new();
    let payloads: Vec<_> = (0..114).map(|i| [i; 128]).collect();
    let files = f.graphs(&payloads.iter().map(|p| (p.as_slice(), 1)).collect::<Vec<_>>());
    let plan = SessionPlan::open(&files).unwrap();
    let mut device = MockDevice::default();
    let (graphs, _) = device.load(&plan, MEM_SIZE).unwrap();
    assert_eq!(graphs.len(), 114);
    assert_eq!(plan.memory().shared_weight_bytes, 0);
    assert_eq!(device.uploads.len(), 228);
}
