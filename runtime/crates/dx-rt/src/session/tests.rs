// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;
use crate::mock::{Call, DropEvent, MEM_SIZE, MockCard};
use std::fs;
use std::io::Write as _;
use std::os::unix::fs::{FileExt as _, PermissionsExt as _};
use std::process::Command as ProcessCommand;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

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

fn upload_to_mock(plan: &SessionPlan, mem_size: u64) -> Result<(Vec<ResidentGraph>, u64)> {
    let mut graphs: Vec<_> = plan.models.iter().cloned().map(ResidentGraph::new).collect();
    let top = place_graphs(&mut graphs, &plan.weights, mem_size)?;
    let mut device = Device::open()?;
    upload_graphs(&mut graphs, &plan.paths, &plan.weights, |bytes, offset| device.upload(bytes, offset))?;
    Ok((graphs, top))
}

#[test]
fn same_weights_upload_once_with_separate_commands() {
    let f = Fixture::new();
    let bytes = b"identical weights";
    let files = f.graphs(&[(bytes, 1), (bytes, 16)]);
    let plan = SessionPlan::open_with_sharing(&files, true).unwrap();
    let card = MockCard::fresh();
    let (graphs, _) = upload_to_mock(&plan, MEM_SIZE).unwrap();
    let (decode, prompt) = (graphs[0].request, graphs[1].request);
    assert_eq!(decode.weight_offset, prompt.weight_offset);
    assert_eq!((decode.weight_offset2, prompt.weight_offset2), (0, 0));
    assert_ne!(decode.cmd_offset, prompt.cmd_offset);
    assert_eq!(
        card.lock().unwrap().uploads,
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
    let card = MockCard::fresh();
    let (graphs, _) = upload_to_mock(&plan, MEM_SIZE).unwrap();
    let offsets: Vec<_> = graphs.iter().map(|g| g.request.weight_offset).collect();
    assert_ne!(offsets[0], offsets[1]);
    assert_eq!(&offsets[..2], &offsets[2..]);
    let card = card.lock().unwrap();
    assert_eq!(card.uploads.len(), 8);
    for (uploads, offset, expected) in
        [(&card.uploads[1..3], offsets[0], bytes), (&card.uploads[4..6], offsets[1], other)]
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

    let card = MockCard::fresh();
    let (graphs, _) = upload_to_mock(&plan, MEM_SIZE).unwrap();
    let offset = graphs[0].request.weight_offset;
    assert_eq!(offset, graphs[1].request.weight_offset);
    assert_eq!(
        card.lock().unwrap().uploads,
        [
            (graphs[0].request.cmd_offset, RMAP.to_vec()),
            (offset, bytes[..CHUNK_BYTES].to_vec()),
            (offset + CHUNK_BYTES as u32, bytes[CHUNK_BYTES..].to_vec()),
            (graphs[1].request.cmd_offset, RMAP.to_vec())
        ]
    );
}

#[test]
fn unavailable_snapshot_storage_keeps_the_unshared_layout() {
    const FIXTURE: &str = "DX_TEST_SNAPSHOT_FIXTURE";
    if let Some(dir) = std::env::var_os(FIXTURE) {
        let mut paths: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "dxnn"))
            .collect();
        paths.sort();
        let plan = SessionPlan::open(&paths).unwrap();
        let unshared = SessionPlan::open_with_sharing(&paths, false).unwrap();
        assert_eq!(plan.memory(), unshared.memory());
        let uploads = |plan: SessionPlan| {
            let card = MockCard::fresh();
            let _session = plan.load(Submission::Combined, DEFAULT_SPIN_US).unwrap();
            card.lock().unwrap().uploads.clone()
        };
        assert_eq!(uploads(plan), uploads(unshared));
        return;
    }

    let f = Fixture::new();
    let read_only = f.0.join("read-only");
    fs::create_dir(&read_only).unwrap();
    fs::set_permissions(&read_only, fs::Permissions::from_mode(0o500)).unwrap();
    let probe = read_only.join("probe");
    let tmpdir = if fs::File::create(&probe).is_ok() {
        // A privileged test process can bypass directory mode bits.
        fs::remove_file(&probe).unwrap();
        f.0.join("missing")
    } else {
        read_only.clone()
    };
    let exe = std::env::current_exe().unwrap();
    let name =
        concat!(module_path!(), "::unavailable_snapshot_storage_keeps_the_unshared_layout").split_once("::").unwrap().1;
    let run = |mut command: ProcessCommand, tmpdir: &Path| {
        let output = command
            .args(["--exact", name, "--nocapture"])
            .env(FIXTURE, &f.0)
            .env("TMPDIR", tmpdir)
            .env_remove("DX_NO_WEIGHT_SHARE")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}{stderr}");
        stderr
    };
    let check_note = |stderr: String| {
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
        assert!(stderr.starts_with("weight sharing is off (weight snapshot: "), "{stderr}");
    };
    f.graphs(&[(b"same", 1), (b"diff", 16)]);
    assert_eq!(run(ProcessCommand::new(&exe), &tmpdir), "");
    f.graphs(&[(b"same", 1), (b"same", 16)]);
    check_note(run(ProcessCommand::new(&exe), &tmpdir));
    assert_eq!(fs::read_dir(&read_only).unwrap().count(), 0);

    // Let the first shared blob fit, then hit the file size limit on the second one.
    let larger = [7; 4096];
    f.graphs(&[(b"same", 1), (b"same", 16), (&larger, 1), (&larger, 16)]);
    let mut limited = ProcessCommand::new("sh");
    limited.args(["-c", "trap '' XFSZ && ulimit -f 1 && exec \"$@\"", "sh"]).arg(&exe);
    check_note(run(limited, &f.0));
}

const READ_MEM: Call = Call::Message(Command::ReadMem, 0);
const MATCHING_WEIGHTS: SharedWeightReport =
    SharedWeightReport { regions: 2, bytes: (CHUNK_BYTES + 14) as u64, matches: 2, mismatches: 0 };

fn verification_plan(f: &Fixture) -> SessionPlan {
    let a = vec![7; CHUNK_BYTES + 9];
    let b = vec![8; 5];
    let private = [9];
    let files = f.graphs(&[(&a, 1), (&b, 1), (&a, 16), (&b, 16), (&a, 128), (&private, 1)]);
    SessionPlan::open_with_sharing(&files, true).unwrap().with_weight_verification(true)
}

#[test]
fn fast_load_reads_shared_weights_after_scheduling_and_before_mapping() {
    let f = Fixture::new();
    let card = MockCard::fresh();
    let session =
        verification_plan(&f).load_with_pinned_io(Submission::Fast, DEFAULT_SPIN_US, 2..5, MEM_SIZE as usize).unwrap();
    assert_ne!(session.residency().mapped_bytes, 0);
    assert_eq!(session.post_load_weight_report().unwrap(), MATCHING_WEIGHTS);
    let calls = &card.lock().unwrap().calls;
    let add = calls.iter().position(|&call| call == Call::Message(Command::Schedule, dx_uapi::SCHEDULE_ADD)).unwrap();
    let map = calls.iter().position(|&call| call == Call::Map).unwrap();
    assert_eq!(calls[add - 1], Call::Message(Command::WriteMem, 0));
    assert_eq!(calls[add + 1..add + 4], [READ_MEM, READ_MEM, READ_MEM]);
    assert!(add + 4 <= map);
    assert_eq!(calls.iter().filter(|&&call| call == READ_MEM).count(), 3);
}

#[test]
fn fast_mid_run_verification_refuses_without_a_device_call() {
    let f = Fixture::new();
    let card = MockCard::fresh();
    let mut session = verification_plan(&f).load(Submission::Fast, DEFAULT_SPIN_US).unwrap();
    let calls = card.lock().unwrap().calls.len();
    let error = session.verify_shared_weights().unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Runtime);
    assert!(error.message.contains("while the execution window is mapped"));
    assert_eq!(card.lock().unwrap().calls.len(), calls);
}

#[test]
fn fast_exit_reads_through_a_fresh_file_before_loading_another_bank() {
    let f = Fixture::new();
    let card = MockCard::fresh();
    let session = verification_plan(&f).load(Submission::Fast, DEFAULT_SPIN_US).unwrap();
    let calls = card.lock().unwrap().calls.len();
    assert_eq!(session.close_and_verify_shared_weights().unwrap(), MATCHING_WEIGHTS);
    assert_eq!(
        card.lock().unwrap().calls[calls..],
        [
            Call::Message(Command::Schedule, dx_uapi::SCHEDULE_REMOVE),
            Call::Close,
            Call::Open,
            Call::Message(Command::Identify, 0),
            READ_MEM,
            READ_MEM,
            READ_MEM,
            Call::Close,
        ]
    );

    let next = Fixture::new();
    let files = next.graphs(&[(b"replacement", 1), (b"replacement", 16)]);
    let session = SessionPlan::open_with_sharing(&files, true)
        .unwrap()
        .with_weight_verification(true)
        .load(Submission::Fast, DEFAULT_SPIN_US)
        .unwrap();
    assert_eq!(
        session.post_load_weight_report().unwrap(),
        SharedWeightReport { regions: 1, bytes: 11, matches: 1, mismatches: 0 }
    );
}

#[test]
fn fast_exit_reports_shared_weight_corruption() {
    let f = Fixture::new();
    let card = MockCard::fresh();
    let session = verification_plan(&f).load(Submission::Fast, DEFAULT_SPIN_US).unwrap();
    let payload = session.graphs[0].request.weight_offset as usize + CHUNK_BYTES;
    card.lock().unwrap().memory[payload] ^= 1;
    let report = session.close_and_verify_shared_weights().unwrap();
    assert_eq!(report, SharedWeightReport { matches: 1, mismatches: 1, ..MATCHING_WEIGHTS });
    assert!(report.check("exit").is_err());
}

#[test]
fn legacy_session_allows_in_place_verification() {
    let f = Fixture::new();
    let card = MockCard::fresh();
    let mut session =
        verification_plan(&f).with_weight_verification(false).load(Submission::Combined, DEFAULT_SPIN_US).unwrap();
    assert_eq!(session.residency().mapped_bytes, 0);
    assert!(session.post_load_weight_report().is_err());
    assert!(!card.lock().unwrap().calls.contains(&READ_MEM));
    let before = card.lock().unwrap().calls.len();
    assert_eq!(session.verify_shared_weights().unwrap(), MATCHING_WEIGHTS);
    assert_eq!(card.lock().unwrap().calls[before..], [READ_MEM; 3]);
}

#[test]
fn mock_window_excludes_other_files_and_legacy_messages_except_schedule_delete() {
    let _card = MockCard::fresh();
    let mut device = Device::open().unwrap();
    let second = Device::open().unwrap();
    assert_eq!(device.map(PAGE as usize).unwrap_err().errno(), Some(libc::EBUSY));
    drop(second);
    device.schedule().unwrap();
    assert_eq!(device.map(PAGE as usize).unwrap(), MapOutcome::Mapped);
    assert_eq!(Device::open().unwrap_err().errno(), Some(libc::EBUSY));
    let id = device.os.alloc(PAGE as usize).unwrap();
    let host = Host::Buffer(id, 0);
    assert_eq!(device.read_mem(host, 0, 1).unwrap_err().errno(), Some(libc::EBUSY));
    assert_eq!(device.write_mem(host, 0, 1).unwrap_err().errno(), Some(libc::EBUSY));
    assert_eq!(device.upload(b"x", 0).unwrap_err().errno(), Some(libc::EBUSY));
    assert_eq!(device.schedule().unwrap_err().errno(), Some(libc::EBUSY));
    assert_eq!(device.os.identify().unwrap_err().raw_os_error(), Some(libc::EBUSY));
    assert_eq!(device.os.recovery().unwrap_err().raw_os_error(), Some(libc::EBUSY));
    assert_eq!(device.os.register(id, 1, Direction::CardToHost).unwrap_err().raw_os_error(), Some(libc::EBUSY));
    assert!(device.os.schedule(dx_uapi::SCHEDULE_REMOVE, 0).is_ok());
    assert_eq!(Device::open().unwrap_err().errno(), Some(libc::EBUSY));
    drop(device);
    assert!(Device::open().is_ok());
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
    let card = MockCard::fresh();
    assert!(upload_to_mock(&plan, 11 * PAGE).is_err());
    assert!(card.lock().unwrap().uploads.is_empty());
    let (graphs, top) = upload_to_mock(&plan, 12 * PAGE).unwrap();
    assert_eq!(top - PAGE, memory.io_bytes);
    assert!(graphs.iter().all(|g| g.request.weight_offset == graphs[0].request.weight_offset));
    assert_eq!(card.lock().unwrap().uploads.len(), 4);
}

#[test]
fn arena_budget_includes_the_batch_window_and_registered_groups() {
    let f = Fixture::new();
    let rows = 10_000;
    let paths = f.graphs(&[(b"a", rows), (b"b", rows), (b"c", rows)]);
    let plan = SessionPlan::open(&paths).unwrap();
    let single = align_page(u64::from(rows) * (64 + 128));
    let batch = align_page(u64::from(rows) * (64 + 2 * 128));
    let group = align_page(u64::from(rows) * (64 + 3 * 128));
    let abi4_io = u64::from(dx_uapi::FAST_V2_MAX_MAPPING) - PAGE;
    assert!(single < batch && batch <= abi4_io && group > abi4_io);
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
fn abi4_batch_window_matches_planned_and_loaded_residency() {
    let f = Fixture::new();
    let paths = f.graphs(&[(b"a", 4096), (b"b", 4096)]);
    for share in [true, false] {
        let plan = SessionPlan::open_with_sharing(&paths, share).unwrap();
        for (submission, expected_total, expected_mapped) in [
            (Submission::Combined, 806_912, 0),
            (Submission::Automatic, 1_331_200, 1_314_816),
            (Submission::Fast, 1_331_200, 1_314_816),
        ] {
            let planned = plan.memory_for(submission, &[], None).unwrap().device_bytes();
            assert_eq!(planned, expected_total);
            let _card = MockCard::fresh_with_mem(8 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
            let session =
                SessionPlan::open_with_sharing(&paths, share).unwrap().load(submission, DEFAULT_SPIN_US).unwrap();
            let live = session.residency();
            assert_eq!(live.device_bytes, planned);
            assert_eq!(live.mapped_bytes, expected_mapped);
        }
        // On an ABI 3 card (1 MiB window), the ABI 4 offline plan stays a sound upper bound.
        for submission in [Submission::Automatic, Submission::Fast] {
            let planned = plan.memory_for(submission, &[], None).unwrap().device_bytes();
            let _card = MockCard::fresh_with_mem(8 << 20, 0);
            let session =
                SessionPlan::open_with_sharing(&paths, share).unwrap().load(submission, DEFAULT_SPIN_US).unwrap();
            assert!(session.residency().device_bytes <= planned);
            assert_eq!(session.residency().device_bytes, 806_912);
        }
    }
}

#[test]
fn opt_out_restores_original_memory_map() {
    if std::env::var("DX_NO_WEIGHT_SHARE").as_deref() != Ok("1") {
        let name = concat!(module_path!(), "::opt_out_restores_original_memory_map").split_once("::").unwrap().1;
        let output = ProcessCommand::new(std::env::current_exe().unwrap())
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
    let card = MockCard::fresh();
    let (graphs, top) = upload_to_mock(&plan, MEM_SIZE).unwrap();
    assert_eq!(top, MEM_SIZE - 9 * PAGE);
    for (i, graph) in graphs.iter().enumerate() {
        let weight = MEM_SIZE - (3 * i as u64 + 2) * PAGE;
        assert_eq!(u64::from(graph.request.weight_offset), weight);
        assert_eq!(u64::from(graph.request.cmd_offset), weight - PAGE);
    }
    assert_eq!(card.lock().unwrap().uploads.len(), 6);
    let session = plan.with_weight_verification(true).load(Submission::Fast, DEFAULT_SPIN_US).unwrap();
    assert_eq!(session.post_load_weight_report().unwrap(), SharedWeightReport::default());
    assert_eq!(session.close_and_verify_shared_weights().unwrap(), SharedWeightReport::default());
    assert!(!card.lock().unwrap().calls.contains(&READ_MEM));
}

#[test]
fn planning_and_upload_open_one_graph_at_a_time() {
    let marker = "DX_TEST_LOW_NOFILE";
    if std::env::var_os(marker).is_none() {
        let name =
            concat!(module_path!(), "::planning_and_upload_open_one_graph_at_a_time").split_once("::").unwrap().1;
        for disabled in ["0", "1"] {
            let output = ProcessCommand::new("sh")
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
    let card = MockCard::fresh();
    let (graphs, _) = upload_to_mock(&plan, MEM_SIZE).unwrap();
    assert_eq!(graphs.len(), 114);
    assert_eq!(plan.memory().shared_weight_bytes, 0);
    assert_eq!(card.lock().unwrap().uploads.len(), 228);
}

#[test]
fn fast_session_async_reap_completes_and_failed_wait_retains_in_flight_guard() {
    let fixture = Fixture::new();
    let paths = fixture.graphs(&[(&[7u8; 64], 1)]);
    let card = MockCard::fresh_with_mem(MEM_SIZE, 1 << 20);
    {
        let mut c = card.lock().unwrap();
        c.async_features = dx_uapi::FEATURE_ASYNC;
        c.exec_inf_us = Some(2000);
    }

    let mut session = SessionPlan::open(&paths).unwrap().load(Submission::Fast, 1000).unwrap();
    assert_eq!(session.fast_count(), 1);
    assert!(session.async_supported());
    session.set_async_reap(true);

    // Call 1 warms the firmware estimate on EXEC_SYNC (prev == 0).
    session.direct_input_f32_mut(0).unwrap().fill(1.0);
    let r1 = session.submit_direct(0).unwrap();
    assert_eq!(r1.inf_time, 2000);
    assert!(!session.is_in_flight());

    // Call 2 takes EXEC_SUBMIT + EXEC_WAIT and completes cleanly.
    session.direct_input_f32_mut(0).unwrap().fill(2.0);
    let r2 = session.submit_direct(0).unwrap();
    assert_eq!(r2.inf_time, 2000);
    assert!(!session.is_in_flight());
    assert!(card.lock().unwrap().calls.contains(&Call::ExecSubmit));
    assert!(card.lock().unwrap().calls.contains(&Call::ExecWait));

    // Call 3 fails EXEC_WAIT: error propagates, session stays in-flight, and reuse is rejected.
    card.lock().unwrap().fail_next_wait = true;
    session.direct_input_f32_mut(0).unwrap().fill(3.0);
    let err = session.submit_direct(0).unwrap_err();
    assert_eq!(err.kind, crate::ErrorKind::System(libc::ETIMEDOUT));
    assert!(err.message.contains("EXEC_WAIT"), "unexpected error: {err}");
    assert!(session.is_in_flight());
    assert!(session.direct_input_f32_mut(0).is_none());
    let reuse_err = session.submit_direct(0).unwrap_err();
    assert_eq!(reuse_err.kind, crate::ErrorKind::Runtime);
    assert!(reuse_err.message.contains("previous request incomplete"), "unexpected reuse error: {reuse_err}");
    let calls_before_drop = card.lock().unwrap().calls.len();
    drop(session);
    let c = card.lock().unwrap();
    assert_eq!(
        c.calls[calls_before_drop..],
        [Call::Message(Command::Schedule, dx_uapi::SCHEDULE_REMOVE), Call::ExecWait, Call::Close]
    );
    assert_eq!(
        c.drop_events,
        [
            DropEvent::RetryWait {
                slot: 0,
                window_owned: true,
                buffers_owned: false,
                file_open: true,
                succeeded: true,
            },
            DropEvent::UnmapWindow { buffers_owned: false, file_open: true },
            DropEvent::Close { buffers_owned: false },
        ]
    );
}

#[test]
fn load_checked_fast_rejects_abi3_before_upload_and_accepts_abi4_sync() {
    let fixture = Fixture::new();
    let paths = fixture.graphs(&[(&[9u8; 64], 1)]);

    // ABI 3 (3.1.0, no FAST_CAPS_V2): rejected before upload and schedule.
    let card_v3 = MockCard::fresh();
    let err = SessionPlan::open(&paths).unwrap().load_checked_fast(DEFAULT_SPIN_US).unwrap_err();
    assert_eq!(err.kind, crate::ErrorKind::Runtime);
    assert!(err.message.contains("ABI 4"), "unexpected error: {err}");
    assert!(card_v3.lock().unwrap().uploads.is_empty());
    assert!(!card_v3.lock().unwrap().calls.contains(&Call::Message(Command::Schedule, dx_uapi::SCHEDULE_ADD)));

    // ABI 4 without FEATURE_ASYNC: also rejected before upload.
    let card_no_async = MockCard::fresh_with_mem(MEM_SIZE, dx_uapi::FAST_V2_MAX_MAPPING);
    let err2 = SessionPlan::open(&paths).unwrap().load_checked_fast(DEFAULT_SPIN_US).unwrap_err();
    assert_eq!(err2.kind, crate::ErrorKind::Runtime);
    assert!(err2.message.contains("ABI 4"), "unexpected error: {err2}");
    assert!(card_no_async.lock().unwrap().uploads.is_empty());

    // ABI 4 with FEATURE_ASYNC: accepted, synchronous default (async_reap == false).
    let card_v4 = MockCard::fresh_with_mem(MEM_SIZE, dx_uapi::FAST_V2_MAX_MAPPING);
    card_v4.lock().unwrap().async_features = dx_uapi::FEATURE_ASYNC;
    let session = SessionPlan::open(&paths).unwrap().load_checked_fast(DEFAULT_SPIN_US).unwrap();
    assert_eq!(session.fast_count(), 1);
    assert!(session.async_supported());
    assert!(!session.async_reap());
    {
        let c = card_v4.lock().unwrap();
        assert!(!c.uploads.is_empty());
        assert_eq!(c.ext_probes_before_upload, 1);
        assert_eq!(c.ext_probes_after_upload, 0);
    }
    drop(session);

    // Non-checked fast load keeps the original post-upload FAST_CAPS_V2 probe order.
    let (card_plain, _guard) = MockCard::install(MEM_SIZE, dx_uapi::FAST_V2_MAX_MAPPING);
    card_plain.lock().unwrap().async_features = dx_uapi::FEATURE_ASYNC;
    let _plain = SessionPlan::open(&paths).unwrap().load(Submission::Fast, DEFAULT_SPIN_US).unwrap();
    let cp = card_plain.lock().unwrap();
    assert_eq!(cp.ext_probes_before_upload, 0);
    assert_eq!(cp.ext_probes_after_upload, 1);
}

#[test]
fn resident_session_checks_uploads_and_aborts_on_failed_execution() {
    let fixture = Fixture::new();
    let paths = fixture.graphs(&[(&[0; 64], 1)]);
    let card = MockCard::fresh();
    let plan = || SessionPlan::open(&paths).unwrap();
    assert!(plan().load_resident(4096, 0, |send| send(4096, &[0; 64])).is_err());
    let mut session = plan().load_resident(4096, 0, |send| send(512, &[9; 64])).unwrap();
    {
        let mut state = card.lock().unwrap();
        assert_eq!(&state.memory[PAGE as usize + 512..PAGE as usize + 576], &[9; 64]);
        state.exec_inf_us = Some(12);
        state.eval = Some(Box::new(|_, _, out| out.copy_from_slice(&42u32.to_le_bytes())));
    }
    let call = ResidentCall { graph: 0, input: 0, row: Some(512), return_word: true };
    assert_eq!(session.execute(call).unwrap(), (12, Some(42)));
    // A call that completes without writing its word returns the poison, not the earlier 42.
    let eval = card.lock().unwrap().eval.take();
    assert_eq!(session.execute(call).unwrap(), (12, Some(u32::MAX)));
    card.lock().unwrap().eval = eval;
    card.lock().unwrap().exec_inf_us = None;
    assert!(session.execute(call).is_err());
    card.lock().unwrap().exec_inf_us = Some(12);
    assert!(session.execute(call).is_err());
    assert_eq!(card.lock().unwrap().executed_slots, [0, 0]);
}

#[test]
fn arena_tables_are_read_back_after_the_upload() {
    let f = Fixture::new();
    let files = f.graphs(&[(b"weights", 1)]);
    // Two and a bit DMA chunks from a file, next to a small table from memory.
    let table: Vec<u8> = (0..2 * CHUNK_BYTES + 100).map(|i| (i / 7 % 251) as u8).collect();
    let file = f.0.join("table.bin");
    std::fs::write(&file, &table).unwrap();
    let bytes = PAGE + (table.len() as u64).next_multiple_of(PAGE);
    let arena = Arena { bytes, tables: vec![(64, vec![5; 200])], files: vec![(PAGE, file)] };
    let card = MockCard::fresh();
    let plan = SessionPlan::open(&files).unwrap().with_arena(arena).with_weight_verification(true);
    let s = plan.load(Submission::Fast, 0).unwrap();
    let base = s.arena.as_ref().unwrap().base;
    let at = (base + PAGE) as usize;
    assert_eq!(&card.lock().unwrap().memory[at..at + table.len()], &table[..]);
    let good = SharedWeightReport { regions: 2, bytes: 200 + table.len() as u64, matches: 2, mismatches: 0 };
    assert_eq!(s.post_load_weight_report().unwrap(), good);
    // A byte that changed on the card after the write, in the file table's last chunk.
    drop(s);
    let mut sent = ArenaTables::default();
    for (at, data) in [(base + 64, &[5; 200][..]), (base + PAGE, &table[..])] {
        let mut hash = sent.hasher();
        for part in data.chunks(CHUNK_BYTES) {
            hash.write(part);
        }
        sent.push(at as u32, data.len() as u32, hash.finish());
    }
    assert_eq!(sent.verify(&mut Device::open().unwrap(), &mut None).unwrap(), good);
    card.lock().unwrap().memory[at + 2 * CHUNK_BYTES + 50] ^= 1;
    let report = sent.verify(&mut Device::open().unwrap(), &mut None).unwrap();
    assert_eq!((report.matches, report.mismatches), (1, 1));
    assert!(report.check("test").is_err());
}

#[test]
fn arena_sits_below_graphs_and_runs_on_a_reserved_slot() {
    let f = Fixture::new();
    let card = MockCard::fresh();
    card.lock().unwrap().exec_inf_us = Some(5);
    let files = f.graphs(&[(b"first weights", 1), (b"second weights", 1)]);
    let file = f.0.join("table.bin");
    std::fs::write(&file, [7; 100]).unwrap();
    let arena = Arena { bytes: 2 * PAGE, tables: vec![(64, vec![1, 2, 3, 4])], files: vec![(PAGE, file)] };
    assert!(SessionPlan::open(&files).unwrap().with_arena(arena.clone()).load(Submission::Combined, 0).is_err());
    let card = MockCard::fresh();
    card.lock().unwrap().exec_inf_us = Some(5);
    let mut s = SessionPlan::open(&files).unwrap().with_arena(arena).load(Submission::Fast, 0).unwrap();
    let state = s.arena.as_ref().unwrap();
    let (base, slot) = (state.base, state.slot);
    let lowest = s.graphs.iter().map(|g| g.request.cmd_offset.min(g.request.weight_offset)).min().unwrap();
    assert!(base >= PAGE + s.arena_end - PAGE && base + 2 * PAGE <= u64::from(lowest));
    assert_eq!(s.arena_bytes(), 2 * PAGE);
    assert!((s.fast_count..s.max_plans).contains(&(slot as usize)));
    {
        let c = card.lock().unwrap();
        assert_eq!(&c.memory[base as usize + 64..base as usize + 68], &[1, 2, 3, 4]);
        assert_eq!(&c.memory[base as usize + PAGE as usize..][..100], &[7; 100]);
        assert!(c.memory[base as usize..base as usize + 64].iter().all(|&b| b == 0));
        let map = c.calls.iter().position(|&x| x == Call::Map).unwrap();
        let last_write = c.calls.iter().rposition(|&x| x == Call::Message(Command::WriteMem, 0)).unwrap();
        assert!(last_write < map);
    }
    let call = ArenaCall { graph: 0, input: 256, row: Some(1024) };
    let mut out = [0u8; 128];
    assert_eq!(s.arena_call(call, Some(&[9; 64]), Some(&mut out)).unwrap(), 5);
    // The mock card writes no output, so the read returns the poisoned window bytes, not stale data.
    assert!(out.iter().all(|&b| b == 0xFF));
    assert_eq!(*card.lock().unwrap().executed_slots.last().unwrap(), slot);
    assert_eq!(s.arena_call(call, None, None).unwrap(), 5);
    // Size or range errors leave the arena usable; nothing reaches the device.
    let execs = card.lock().unwrap().executed_slots.len();
    assert!(s.arena_call(call, Some(&[9; 32]), None).is_err());
    assert!(s.arena_call(ArenaCall { row: Some(300), ..call }, None, None).is_err());
    assert!(s.arena_call(ArenaCall { input: 2 * PAGE - 64, ..call }, None, None).is_err());
    assert_eq!(card.lock().unwrap().executed_slots.len(), execs);
    assert!(s.arena_call(call, None, None).is_ok());
    // A call carrying 64 bytes past the graph's input uploads all 128; its output, poisoned
    // here, follows them in the window and leaves the carried bytes alone.
    let carry = ArenaBinding { input_bytes: Some(128), ..ArenaBinding::default() };
    let carried: Vec<u8> = (0..128).collect();
    let mut out = [0u8; 128];
    assert_eq!(s.arena_call_bound(call, carry, Some(&carried), Some(&mut out)).unwrap(), 5);
    assert!(out.iter().all(|&b| b == 0xFF));
    assert_eq!(host(&s.device.os, Host::Window(PAGE as usize), 128), &carried[..]);
    // The upload must fill all of the input bytes, and those must be a multiple of 64.
    let execs = card.lock().unwrap().executed_slots.len();
    assert!(s.arena_call_bound(call, carry, Some(&[9; 64]), None).is_err());
    assert!(s.arena_call_bound(call, ArenaBinding { input_bytes: Some(96), ..carry }, Some(&[9; 96]), None).is_err());
    assert_eq!(card.lock().unwrap().executed_slots.len(), execs);
    // Three members on one input: one execute, every output behind the input in member order.
    let members = [(0, Some(1024)), (1, None), (0, Some(1088))];
    let mut seen = Vec::new();
    let us = s
        .arena_batch(256, &members, &[9; 64], |i, y| {
            assert!(y.iter().all(|&b| b == 0xFF));
            seen.push((i, y.len()));
            Ok(())
        })
        .unwrap();
    assert_eq!((us, seen), (15, vec![(0, 128), (1, 128), (2, 128)]));
    assert_eq!(card.lock().unwrap().executed_slots.len(), execs + 1);
    let mut drop = |_: usize, _: &[u8]| Ok(());
    // One member, a wrong input size, a row under the third output, and too little arena are refused.
    assert!(s.arena_batch(256, &members[..1], &[9; 64], &mut drop).is_err());
    assert!(s.arena_batch(256, &members, &[9; 32], &mut drop).is_err());
    assert!(s.arena_batch(256, &[members[0], (0, Some(576)), members[1]], &[9; 64], &mut drop).is_err());
    assert!(s.arena_batch(2 * PAGE - 320, &members, &[9; 64], &mut drop).is_err());
    assert_eq!(card.lock().unwrap().executed_slots.len(), execs + 1);
    // One failed member: no output is handed out, not even of the members before it, and later calls are refused.
    card.lock().unwrap().bad_member = Some(2);
    let mut reads = 0;
    let failed = s.arena_batch(256, &members, &[9; 64], |_, _| {
        reads += 1;
        Ok(())
    });
    assert!(failed.is_err() && reads == 0);
    card.lock().unwrap().bad_member = None;
    let execs = card.lock().unwrap().executed_slots.len();
    assert!(s.arena_batch(256, &members, &[9; 64], &mut drop).is_err());
    assert!(s.arena_call(call, None, None).is_err());
    assert_eq!(card.lock().unwrap().executed_slots.len(), execs);
}

#[test]
fn an_arena_batch_output_the_caller_refuses_ends_the_session() {
    let f = Fixture::new();
    let card = MockCard::fresh();
    card.lock().unwrap().exec_inf_us = Some(5);
    let files = f.graphs(&[(b"first weights", 1), (b"second weights", 1)]);
    let arena = Arena { bytes: 2 * PAGE, ..Default::default() };
    let mut s = SessionPlan::open(&files).unwrap().with_arena(arena).load(Submission::Fast, 0).unwrap();
    let members = [(0, None), (1, None)];
    assert!(s.arena_batch(256, &members, &[9; 64], |_, _| Err(Error::runtime("bad output"))).is_err());
    assert!(s.arena_batch(256, &members, &[9; 64], |_, _| Ok(())).is_err());
}

#[test]
fn a_packed_group_puts_outputs_together_and_scratch_last() {
    let f = Fixture::new();
    let card = MockCard::fresh();
    card.lock().unwrap().exec_inf_us = Some(5);
    let files = f.graphs(&[(b"first weights", 1), (b"second weights", 1)]);
    let arena = Arena { bytes: 4 * PAGE, ..Default::default() };
    let mut s = SessionPlan::open(&files).unwrap().with_arena(arena).load(Submission::Fast, 0).unwrap();
    let base = s.arena.as_ref().unwrap().base;
    // 64 of its 128 OUTPUT bytes are scratch in the first graph, none in the second.
    s.graphs[0].model.output_bytes = 64;
    let lists = 2 * PAGE;
    let members = [
        PackedMember { graph: 0, row: Some(1024), cmds: lists },
        PackedMember { graph: 1, row: None, cmds: lists + 960 },
        PackedMember { graph: 0, row: None, cmds: lists + 1920 },
    ];
    let mut seen = Vec::new();
    let read = |i: usize, y: &[u8]| {
        assert!(y.iter().all(|&b| b == 0xFF));
        seen.push((i, y.len()));
        Ok(())
    };
    // Inputs of 64 bytes each, two of them in one upload.
    assert_eq!(s.arena_packed(256, &members, &[9; 128], read).unwrap(), 15);
    assert_eq!(seen, [(0, 64), (1, 128), (2, 64)]);
    {
        let slot = *card.lock().unwrap().executed_slots.last().unwrap();
        let (at, sent, g) = s.device.os.installed_plan(slot);
        assert_eq!((g.len(), at, sent), (3, base as usize + 256, 128));
        assert_eq!(g.iter().map(|g| g.output_bytes).collect::<Vec<_>>(), [64, 128, 64]);
        // Next outputs follow at once; the last region covers the scratch of all: 64 + 0 + 64.
        assert_eq!(g.iter().map(|g| g.output_arena).collect::<Vec<_>>(), [64, 128, 64 + 128]);
        assert_eq!(g.iter().map(|g| u64::from(g.cmd_offset) - base - lists).collect::<Vec<_>>(), [0, 960, 1920]);
        assert_eq!(u64::from(g[0].weight_offset), base + 1024);
    }
    let execs = card.lock().unwrap().executed_slots.len();
    let mut run =
        |input: u64, members: &[PackedMember], n: usize| s.arena_packed(input, members, &[9; 128][..n], |_, _| Ok(()));
    let with = |i: usize, f: fn(&mut PackedMember)| {
        let mut m = members;
        f(&mut m[i]);
        m
    };
    assert!(run(256, &members[..1], 128).is_err());
    assert!(run(256, &members, 32).is_err());
    assert!(run(4 * PAGE - 256, &members, 128).is_err());
    // I/O from 256 to 768: a list or a row under the last member's scratch is refused for every member.
    assert!(run(256, &with(0, |m| m.cmds = 704), 128).is_err());
    assert!(run(256, &with(2, |m| m.cmds = 704), 128).is_err());
    assert!(run(256, &with(0, |m| m.row = Some(704)), 128).is_err());
    assert_eq!(card.lock().unwrap().executed_slots.len(), execs);
    run(256, &with(0, |m| m.row = Some(768)), 128).unwrap();
}

/// Three graphs with inputs and outputs of different sizes, on a card whose device memory keeps every byte.
fn checked_session(f: &Fixture) -> (Arc<Mutex<MockCard>>, Session) {
    let card = MockCard::fresh();
    {
        let mut c = card.lock().unwrap();
        c.exec_inf_us = Some(5);
        c.device_memory = true;
    }
    let files = f.graphs(&[(b"first weights", 1), (b"second weights", 3), (b"third weights", 2)]);
    (card, SessionPlan::open(&files).unwrap().load(Submission::Fast, 0).unwrap())
}

/// `n` calls in order, each on a new input; the output of every call.
fn walk(s: &mut Session, n: usize) -> Result<Vec<Vec<f32>>> {
    (0..n)
        .map(|i| {
            let g = i % 3;
            let m = &s.model(g).unwrap();
            let (x, y) = (m.inputs[0].elements(), m.outputs[0].elements());
            let mut out = vec![0.0; y];
            s.run_f32(g, &vec![i as f32 + 0.5; x], &mut out)?;
            Ok(out)
        })
        .collect()
}

#[test]
fn the_output_check_changes_no_output_and_covers_every_graph() {
    let f = Fixture::new();
    let (_, mut plain) = checked_session(&f);
    let want = walk(&mut plain, 600).unwrap();
    assert_eq!(plain.outputs_checked(), None);
    drop(plain);
    let (card, mut s) = checked_session(&f);
    s.check_outputs(true).unwrap();
    assert_eq!(walk(&mut s, 600).unwrap(), want);
    let (checked, calls) = s.outputs_checked().unwrap();
    assert_eq!(calls, 600);
    assert!((290..=300).contains(&checked), "{checked}");
    s.check_outputs(false).unwrap();
    assert_eq!(s.outputs_checked(), None);
    // The plan slot is taken once, however often the check is turned on.
    let top = s.top_slot;
    s.check_outputs(true).unwrap();
    assert_eq!(s.top_slot, top);
    drop(s);
    drop(card);
}

#[test]
fn an_output_left_unwritten_is_found() {
    let f = Fixture::new();
    for (graph, written) in [(0, 0), (1, 0), (2, 0), (1, 128)] {
        let (card, mut s) = checked_session(&f);
        s.check_outputs(true).unwrap();
        walk(&mut s, 12).unwrap();
        let at = s.graphs[graph].request.weight_offset;
        assert!(written < s.model(graph).unwrap().output_bytes as usize);
        card.lock().unwrap().short_write = Some((at, written));
        let err = walk(&mut s, 12).unwrap_err();
        assert!(err.message.contains(&format!("graph {graph} reported success but did not write")), "{err}");
        // Nothing runs after that.
        assert!(walk(&mut s, 1).is_err());
    }
    // Without the check the same fault goes unnoticed.
    let (card, mut s) = checked_session(&f);
    walk(&mut s, 12).unwrap();
    card.lock().unwrap().short_write = Some((s.graphs[1].request.weight_offset, 0));
    assert!(walk(&mut s, 12).is_ok());
}

#[test]
fn the_output_check_judges_only_fp32_tensors() {
    let f = Fixture::new();
    let (card, mut s) = checked_session(&f);
    s.check_outputs(true).unwrap();
    walk(&mut s, 12).unwrap();
    // As if graph 1's output were INT8: 64 bytes of 0xFF are then a valid run of -1.
    s.graphs[1].model.outputs[0].dtype = DType::I8;
    card.lock().unwrap().short_write = Some((s.graphs[1].request.weight_offset, 0));
    let before = s.outputs_checked().unwrap().0;
    for _ in 0..8 {
        s.submit(1).unwrap();
    }
    assert_eq!(s.outputs_checked().unwrap().0, before);
}

/// Like [`checked_session`] with three graphs of one input size, the last two as an installed group.
fn grouped_session(f: &Fixture) -> (Arc<Mutex<MockCard>>, Session) {
    let card = MockCard::fresh();
    {
        let mut c = card.lock().unwrap();
        c.exec_inf_us = Some(5);
        c.device_memory = true;
    }
    let files = f.graphs(&[(b"first weights", 2), (b"second weights", 2), (b"third weights", 2)]);
    let s = SessionPlan::open(&files).unwrap().load_with_groups(Submission::Fast, 0, &[(1, 2)]).unwrap();
    (card, s)
}

/// Rounds of a single graph, the installed group and a batch of all three graphs on one input.
fn walk_groups(s: &mut Session, rounds: usize) -> Result<Vec<Vec<f32>>> {
    let m = s.model(0).unwrap();
    let (x, y) = (m.inputs[0].elements(), m.outputs[0].elements());
    let mut all = Vec::new();
    for i in 0..rounds {
        let input = |k: usize| vec![(3 * i + k) as f32 + 0.5; x];
        let mut out = vec![0.0; y];
        s.run_f32(0, &input(0), &mut out)?;
        all.push(out);
        let mut out = vec![0.0; 2 * y];
        s.run_group_f32_rows(0, &input(1), &mut out)?;
        all.push(out);
        let mut out = vec![0.0; 3 * y];
        s.run_shared_f32(0, 3, &input(2), &mut out)?;
        all.push(out);
    }
    Ok(all)
}

#[test]
fn the_output_check_covers_groups_and_shared_batches() {
    let f = Fixture::new();
    let (_card, mut plain) = grouped_session(&f);
    let want = walk_groups(&mut plain, 200).unwrap();
    drop(plain);
    let (_card, mut s) = grouped_session(&f);
    s.check_outputs(true).unwrap();
    assert_eq!(walk_groups(&mut s, 200).unwrap(), want);
    let (checked, calls) = s.outputs_checked().unwrap();
    assert_eq!(calls, 600);
    assert!((290..=300).contains(&checked), "{checked}");
    assert!(s.outputs_never_checked().is_empty());
    drop(s);
    // With little room the pattern is cut short: it still covers the start of every group's first output.
    let (card, mut s) = grouped_session(&f);
    s.available = {
        let (_, _, arena) = s.outputs((0, 3));
        arena - PAGE + 128
    };
    s.check_outputs(true).unwrap();
    walk_groups(&mut s, 20).unwrap();
    // The last member of the batch of three stays out of reach, so the batch does not count as checked.
    assert!(s.outputs_checked().unwrap().0 > 0);
    assert_eq!(s.outputs_never_checked(), [(0, 3)]);
    // Its first member is still compared: one that writes nothing is found in the batch itself.
    let m = s.model(0).unwrap();
    let (x, y) = (m.inputs[0].elements(), m.outputs[0].elements());
    let first = s.graphs[0].request.weight_offset;
    let found = (0..4).any(|i| {
        let input = |k: usize| vec![(3 * i + k) as f32 + 0.25; x];
        s.run_f32(0, &input(0), &mut vec![0.0; y]).unwrap();
        s.run_group_f32_rows(0, &input(1), &mut vec![0.0; 2 * y]).unwrap();
        card.lock().unwrap().short_write = Some((first, 0));
        let r = s.run_shared_f32(0, 3, &input(2), &mut vec![0.0; 3 * y]);
        card.lock().unwrap().short_write = None;
        r.is_err_and(|e| e.message.contains("graph 0 reported success but did not write"))
    });
    assert!(found);
    // Without any room nothing is checked, and the report says what was missed. The batch of three then runs as single
    // graphs, so every round has five calls.
    let (_card, mut s) = grouped_session(&f);
    s.check_outputs(true).unwrap();
    s.available = 0;
    walk_groups(&mut s, 4).unwrap();
    assert_eq!(s.outputs_never_checked(), [(0, 1), (1, 1), (1, 2), (2, 1)]);
    let report = s.output_check_report().unwrap();
    let want =
        "of 0 of 20 calls for bytes left unwritten; never checked in full: 4 kinds of call (graphs 0, 1, 1-2, 2)";
    assert!(report.ends_with(want), "{report}");
    // Any member that writes nothing is found and named; the single graph runs first, so graph 0 is found too.
    for graph in 0..3 {
        let (card, mut s) = grouped_session(&f);
        s.check_outputs(true).unwrap();
        walk_groups(&mut s, 4).unwrap();
        let at = s.graphs[graph].request.weight_offset;
        card.lock().unwrap().short_write = Some((at, 0));
        let err = walk_groups(&mut s, 4).unwrap_err();
        assert!(err.message.contains(&format!("graph {graph} reported success but did not write")), "{err}");
        assert!(walk_groups(&mut s, 1).is_err());
    }
}
