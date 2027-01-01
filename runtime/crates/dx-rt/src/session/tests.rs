// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;
use crate::mock::{Call, DropEvent, MEM_SIZE, MockCard, MockGuard};
use std::fs;
use std::os::unix::fs::{FileExt as _, PermissionsExt as _};
use std::process::Command as ProcessCommand;
use std::sync::{Arc, Mutex};

#[path = "test_graph.rs"]
mod test_graph;
use test_graph::{Fixture, write_graph_with_commands};

const RMAP: [u8; 960] = [3; 960];

impl Fixture {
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

fn write_graph(path: &Path, weights: &[u8], rows: u32) {
    write_graph_with_commands(path, weights, rows, [16, 32], &RMAP, 0);
}

fn upload_to_mock(plan: &SessionPlan, mem_size: u64) -> Result<(Vec<ResidentGraph>, u64)> {
    let mut graphs: Vec<_> = plan.models.iter().cloned().map(ResidentGraph::new).collect();
    let top = place_graphs(&mut graphs, &plan.weights, mem_size)?;
    let mut device = Device::open()?;
    upload_graphs(&mut graphs, &plan.paths, &plan.weights, &mut device)?;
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
    let mut spans: Vec<_> = card
        .lock()
        .unwrap()
        .uploads
        .iter()
        .map(|(addr, data)| (u64::from(*addr), data.len() as u64))
        .filter(|&(addr, _)| (base..base + bytes).contains(&addr))
        .collect();
    spans.sort_unstable();
    let mut next = base;
    for (addr, len) in spans {
        assert_eq!(addr, next);
        next += len;
    }
    assert_eq!(next, base + bytes);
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
fn large_arena_call_uses_registered_dma_only_for_active_transfers() {
    let f = Fixture::new();
    let files = f.graphs(&[(b"weights", 64), (b"small", 1)]);
    let card = MockCard::fresh();
    {
        let mut state = card.lock().unwrap();
        state.max_v1_mapping = (2 * PAGE) as u32;
        state.exec_inf_us = Some(5);
    }
    let arena = Arena { bytes: 4 * PAGE, tables: vec![], files: vec![] };
    let mut session = SessionPlan::open(&files).unwrap().with_arena(arena).load(Submission::Fast, 0).unwrap();
    let slot = session.arena.as_ref().unwrap().slot;
    let call = ArenaCall { graph: 0, input: 0, row: None };
    let input = [9; PAGE as usize];
    let mut output = [0; 2 * PAGE as usize];
    assert_eq!(session.device.os.window_len(), 2 * PAGE as usize);
    for (upload, read) in [(false, false), (true, false), (false, true), (true, true)] {
        output.fill(0);
        let elapsed = session.arena_call(call, upload.then_some(&input[..]), read.then_some(&mut output[..])).unwrap();
        assert_eq!(elapsed, 5);
        let (in_host, out_host, out_len) = session.device.os.installed_io(slot);
        assert_eq!(out_len, output.len());
        assert_eq!(matches!(in_host, Host::Buffer(_, 0)), upload);
        assert_eq!(matches!(out_host, Host::Buffer(_, 0)), read);
        if !upload {
            assert_eq!(in_host, Host::Window(0));
        }
        if !read {
            assert_eq!(out_host, Host::Window(0));
        }
        assert!(output.iter().all(|&byte| byte == if read { 0xff } else { 0 }));
    }
    assert_eq!(card.lock().unwrap().executed_slots, [slot; 4]);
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

#[test]
fn a_packed_group_must_fit_the_execution_window() {
    let f = Fixture::new();
    let card = MockCard::fresh();
    card.lock().unwrap().exec_inf_us = Some(5);
    let files = f.graphs(&[(b"first weights", 1), (b"second weights", 1)]);
    let arena = Arena { bytes: 64 * PAGE, ..Default::default() };
    let mut s = SessionPlan::open(&files).unwrap().with_arena(arena).load(Submission::Fast, 0).unwrap();
    // Two outputs of 128 bytes follow the upload, all of it behind the page of results.
    let window = s.device.os.window_len();
    let most = window - PAGE as usize - 2 * 128;
    let lists = 48 * PAGE;
    assert!((window as u64) < lists, "the arena must have room for more than the window");
    let members = [0, 1].map(|graph| PackedMember { graph, row: None, cmds: lists + 960 * graph as u64 });
    let execs = card.lock().unwrap().executed_slots.len();
    let e = s.arena_packed(0, &members, &vec![9; most + 64], |_, _| Ok(())).unwrap_err();
    assert!(e.message.contains("exceeds the execution window"), "{}", e.message);
    // Refused before anything ran, so the session goes on.
    assert_eq!(card.lock().unwrap().executed_slots.len(), execs);
    assert_eq!(s.arena_packed(0, &members, &vec![9; most], |_, _| Ok(())).unwrap(), 10);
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

#[test]
fn grouped_prefill_copies_only_outputs_and_preserves_rows() {
    let f = Fixture::new();
    let mut records = [[0u32; 240]; 2];
    // Read a shared input, then write 128 bytes of output and 512 bytes of scratch.
    records[0][134] = 0x4001_0002;
    records[0][139] = 0x4001_0002;
    records[1][139] = 0x4001_0008;
    records[1][141] = 2;
    for rec in &mut records {
        rec[237] = rec[..237].iter().fold(0, |a, b| a ^ b);
    }
    let list: Vec<u8> = records.into_iter().flatten().flat_map(u32::to_le_bytes).collect();
    let files = [11, 23, 45].map(|weight| {
        let path = f.0.join(format!("prefill-{weight}.dxnn"));
        write_graph_with_commands(&path, &[weight, 0], 2, [16, 16], &list, 512);
        path
    });
    let card = MockCard::fresh();
    {
        let mut state = card.lock().unwrap();
        state.exec_inf_us = Some(5);
        state.device_memory = true;
        state.follow_lists = true;
    }
    let mut plan = SessionPlan::open(&files).unwrap().with_compact_prefill_outputs(false);
    let groups = [(0, 3)];
    let plain = plan.memory_for(Submission::Fast, &groups, None).unwrap();
    plan.compact_prefill_outputs = true;
    assert_eq!(plan.memory_for(Submission::Fast, &groups, None).unwrap().graph_bytes, plain.graph_bytes + 3 * PAGE);
    let mut s = plan.load_with_groups(Submission::Fast, 0, &[(0, 3)]).unwrap();
    for step in 0..4 {
        let x = step as f32 - 2.0;
        let (_, (readback, values)) = s
            .run_group_with(
                0,
                |_, input| {
                    input.fill(0);
                    input[..4].copy_from_slice(&x.to_le_bytes());
                    Ok(())
                },
                |_, data, offsets| {
                    let values = offsets
                        .iter()
                        .flat_map(|&at| data[at..at + 128].as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes))
                        .collect::<Vec<_>>();
                    Ok((data.len(), values))
                },
            )
            .unwrap();
        let expected = [11.0, 23.0, 45.0].into_iter().flat_map(|w| (0..32).map(move |i| x + w + i as f32));
        assert!(values.into_iter().eq(expected));
        assert_eq!(readback, 3 * 128, "only useful output bytes should return");
    }
    assert_eq!(card.lock().unwrap().executed_slots.len(), 4);
    card.lock().unwrap().bad_member = Some(1);
    assert!(s.run_group_with::<()>(0, |_, _| Ok(()), |_, _, _| panic!("failed batch supplied output")).is_err());
    card.lock().unwrap().bad_member = None;
    assert!(s.run_group_with::<()>(0, |_, _| Ok(()), |_, _, _| unreachable!()).is_err());
    assert_eq!(card.lock().unwrap().executed_slots.len(), 5);
}

fn command_record(set: &[(usize, u32)]) -> Vec<u8> {
    let mut w = [0u32; 240];
    w[0] = 0x2008;
    for &(i, v) in set {
        w[i] = v;
    }
    w[237] = w[..237].iter().fold(0, |a, b| a ^ b);
    w.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// Three-record list exercising INPUT loads, strided and slot-2 scratch stores, SRAM copies (`0xD001`),
/// slot-1/slot-2 primary (`0xC0xx`) and second-operand (`0x03xx`) scratch read-back, and slot-1/slot-2 output stores.
/// Requires `out_units >= 2` and at least `8` scratch units (`512` bytes) behind the output.
fn full_scratch_list(in_units: u32, out_units: u32) -> Vec<u8> {
    assert!(out_units >= 2 && in_units <= 0xFFFF && out_units <= 0xFFFF);
    [
        command_record(&[
            (134, 0x4001_0000 | in_units),
            (136, 0),
            (139, 0x4002_0001),
            (140, 2),
            (141, out_units),
            (224, 0x4001_0002),
            (226, out_units + 4),
        ]),
        command_record(&[
            (134, 0xD001_0004),
            (136, 77),
            (219, 0xD001_0002),
            (221, 91),
            (126, 0x0301_0001),
            (128, out_units + 4),
            (211, 0x0301_0001),
            (213, out_units + 2),
            (139, 0x4001_0001),
            (141, out_units + 6),
        ]),
        command_record(&[
            (134, 0xC002_0001),
            (135, 2),
            (136, out_units),
            (219, 0xC001_0002),
            (221, out_units + 4),
            (126, 0x0301_0001),
            (128, out_units + 6),
            (211, 0x0301_0001),
            (213, out_units + 5),
            (139, 0x4001_0001),
            (141, 0),
            (224, 0x4001_0000 | (out_units - 1)),
            (226, 1),
        ]),
    ]
    .concat()
}

fn read_card_word(mem: &[u8], cmd_offset: u32, record: usize, word_idx: usize) -> u32 {
    let at = cmd_offset as usize + 960 * record + 4 * word_idx;
    u32::from_le_bytes(mem[at..at + 4].try_into().unwrap())
}

fn patch_card_word(mem: &mut [u8], cmd_offset: u32, record: usize, word_idx: usize, value: u32, fix_checksum: bool) {
    let rec = cmd_offset as usize + 960 * record;
    mem[rec + 4 * word_idx..rec + 4 * word_idx + 4].copy_from_slice(&value.to_le_bytes());
    if fix_checksum {
        let mut xor = 0u32;
        for i in 0..237 {
            xor ^= u32::from_le_bytes(mem[rec + 4 * i..rec + 4 * i + 4].try_into().unwrap());
        }
        mem[rec + 4 * 237..rec + 4 * 238].copy_from_slice(&xor.to_le_bytes());
    }
}

fn run_group_sample(s: &mut Session, x: f32, out_bytes: usize) -> Result<(usize, Vec<f32>)> {
    let (_, res) = s.run_group_with(
        0,
        |_, input| {
            input.fill(0);
            input[..4].copy_from_slice(&x.to_le_bytes());
            Ok(())
        },
        |_, data, offsets| {
            let values = offsets
                .iter()
                .flat_map(|&at| data[at..at + out_bytes].as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes))
                .collect::<Vec<_>>();
            Ok((data.len(), values))
        },
    )?;
    Ok(res)
}

#[test]
fn compact_grouped_prefill_exercises_scratch_readback_slot2_strided_and_checksum() {
    let f = Fixture::new();
    let list = full_scratch_list(2, 2);
    let files = [11u8, 23, 45].map(|weight| {
        let path = f.0.join(format!("full-{weight}.dxnn"));
        write_graph_with_commands(&path, &[weight, 0], 2, [16, 16], &list, 512);
        path
    });

    let run_mode = |compact: bool| {
        let card = MockCard::fresh();
        {
            let mut st = card.lock().unwrap();
            st.exec_inf_us = Some(5);
            st.device_memory = true;
            st.follow_lists = true;
        }
        let mut plan = SessionPlan::open(&files).unwrap();
        plan.compact_prefill_outputs = compact;
        let mut s = plan.load_with_groups(Submission::Fast, 0, &[(0, 3)]).unwrap();
        assert_eq!(s.groups[0].compact, compact);
        let mut samples = Vec::new();
        let mut readback = 0;
        for x in [-1.5f32, 0.25, 3.0] {
            let (len, vals) = run_group_sample(&mut s, x, 128).unwrap();
            readback = len;
            samples.push(vals);
        }
        let in_rows = vec![1.5f32; 32];
        let mut out_rows = vec![0.0f32; 96];
        s.run_group_f32_rows(0, &in_rows, &mut out_rows).unwrap();
        let weights: Vec<u32> = s.graphs.iter().map(|g| g.request.weight_offset).collect();
        let execs = card.lock().unwrap().executed_slots.len();
        (readback, samples, out_rows, weights, execs, card, s)
    };

    let (plain_len, plain_samples, plain_rows, plain_weights, plain_execs, _plain_card, plain_s) = run_mode(false);
    drop(plain_s);
    let (compact_len, compact_samples, compact_rows, compact_weights, compact_execs, card, mut s) = run_mode(true);

    assert_eq!(plain_len, 2 * 640 + 128);
    assert_eq!(compact_len, 3 * 128);
    assert_eq!(compact_samples, plain_samples);
    assert_eq!(compact_rows, plain_rows);
    assert_eq!(compact_weights, plain_weights);
    assert_eq!(compact_execs, plain_execs);
    assert!(s.check_outputs(true).unwrap_err().message.contains("original group layout"));

    let (_, _, installed) = s.device.os.installed_plan(s.groups[0].slot);
    assert_eq!(installed.iter().map(|g| g.output_arena).collect::<Vec<_>>(), [128, 128, 3 * 640 - 256]);
    {
        let mem = &card.lock().unwrap().memory;
        for g in &installed {
            assert_eq!(read_card_word(mem, g.cmd_offset, 1, 136), 77, "slot-1 SRAM address must stay untouched");
            assert_eq!(read_card_word(mem, g.cmd_offset, 1, 221), 91, "slot-2 SRAM address must stay untouched");
        }
    }
    drop(s);

    // Every single broken relocation or damaged checksum must fail execution under follow_lists.
    let faults: [(&str, usize, usize, u32, bool); 7] = [
        ("bad checksum", 0, 237, 0xDEAD_BEEF, false),
        ("unrelocated slot-1 strided scratch load (134)", 2, 136, 2, true),
        ("unrelocated slot-2 primary scratch load (219)", 2, 221, 6, true),
        ("unrelocated slot-1 2nd-op scratch load (126)", 2, 128, 8, true),
        ("unrelocated slot-2 2nd-op scratch load (211)", 2, 213, 7, true),
        ("overlapping slot-1 strided scratch store (139)", 0, 141, 4, true),
        ("overlapping slot-2 scratch store (224)", 0, 226, 6, true),
    ];
    for (label, rec, word_idx, bad_val, fix_sum) in faults {
        let card = MockCard::fresh();
        {
            let mut st = card.lock().unwrap();
            st.exec_inf_us = Some(5);
            st.device_memory = true;
            st.follow_lists = true;
        }
        let mut plan = SessionPlan::open(&files).unwrap();
        plan.compact_prefill_outputs = true;
        let mut s = plan.load_with_groups(Submission::Fast, 0, &[(0, 3)]).unwrap();
        let (_, _, installed) = s.device.os.installed_plan(s.groups[0].slot);
        patch_card_word(&mut card.lock().unwrap().memory, installed[1].cmd_offset, rec, word_idx, bad_val, fix_sum);
        assert!(run_group_sample(&mut s, 0.5, 128).is_err(), "fault must fail execution: {label}");
    }
}

#[test]
fn compact_group_window_smaller_than_arena_and_registered_buffers() {
    // Subtest A: PAGE + input + compact.extent <= window < PAGE + input + arena.
    // Compact group fits the coherent window directly; plain group must use registered buffers.
    let f = Fixture::new();
    let list_a = full_scratch_list(16, 16);
    let mut files_a: Vec<PathBuf> = [11u8, 23, 45]
        .into_iter()
        .map(|w| {
            let p = f.0.join(format!("win-{w}.dxnn"));
            write_graph_with_commands(&p, &[w, 0], 16, [16, 16], &list_a, 65536);
            p
        })
        .collect();
    // Fourth graph sets single-graph window size to align_page(4096 + 4096 + 4096) = 12288.
    let sizer = f.0.join("sizer.dxnn");
    write_graph_with_commands(&sizer, &[99, 0], 64, [16, 16], &RMAP, 0);
    files_a.push(sizer);

    let run_case = |files: &[PathBuf], max_v1: u32, compact: bool, out_bytes: usize| {
        let card = MockCard::fresh_with_mem(2 << 20, 0);
        {
            let mut st = card.lock().unwrap();
            st.max_v1_mapping = max_v1;
            st.exec_inf_us = Some(5);
            st.device_memory = true;
            st.follow_lists = true;
        }
        let mut plan = SessionPlan::open(files).unwrap();
        plan.compact_prefill_outputs = compact;
        let mut s = plan.load_with_groups(Submission::Fast, 0, &[(0, 3)]).unwrap();
        let (in_h, out_h, out_len) = s.device.os.installed_io(s.groups[0].slot);
        let (readback, vals) = run_group_sample(&mut s, 2.25, out_bytes).unwrap();
        let in_rows = vec![2.25f32; out_bytes / 4];
        let mut out_rows = vec![0.0f32; 3 * (out_bytes / 4)];
        s.run_group_f32_rows(0, &in_rows, &mut out_rows).unwrap();
        let res = s.residency();
        let is_compact = s.groups[0].compact;
        (is_compact, in_h, out_h, out_len, readback, vals, out_rows, res)
    };

    let (p_cmp, p_in, p_out, p_len, p_rb, p_vals, p_rows, _p_res) = run_case(&files_a, 16 * 1024, false, 1024);
    let (c_cmp, c_in, c_out, c_len, c_rb, c_vals, c_rows, c_res) = run_case(&files_a, 16 * 1024, true, 1024);
    assert!(!p_cmp && c_cmp);
    assert!(matches!(p_in, Host::Buffer(..)) && matches!(p_out, Host::Buffer(..)));
    assert!(matches!(c_in, Host::Window(_)) && matches!(c_out, Host::Window(_)));
    assert_eq!(c_res.mapped_bytes, 12288);
    assert_eq!(c_res.dma_buffers, 0);
    assert_eq!((p_len, c_len, p_rb, c_rb), (2 * 66560 + 1024, 3072, 2 * 66560 + 1024, 3072));
    assert_eq!(c_vals, p_vals);
    assert_eq!(c_rows, p_rows);

    // Subtest B: PAGE + input + compact.extent > window -> compact group uses registered buffers of compact.extent.
    let list_b = full_scratch_list(32, 32);
    let files_b: Vec<PathBuf> = [11u8, 23, 45]
        .into_iter()
        .map(|w| {
            let p = f.0.join(format!("buf-{w}.dxnn"));
            write_graph_with_commands(&p, &[w, 0], 32, [16, 16], &list_b, 65536);
            p
        })
        .collect();
    let (p_cmp, p_in, p_out, p_len, p_rb, p_vals, p_rows, _p_res) = run_case(&files_b, 8192, false, 2048);
    let (c_cmp, c_in, c_out, c_len, c_rb, c_vals, c_rows, c_res) = run_case(&files_b, 8192, true, 2048);
    assert!(!p_cmp && c_cmp);
    assert!(matches!(p_in, Host::Buffer(..)) && matches!(p_out, Host::Buffer(..)));
    assert!(matches!(c_in, Host::Buffer(..)) && matches!(c_out, Host::Buffer(..)));
    assert_eq!(c_res.mapped_bytes, 8192);
    assert!(c_res.dma_buffers >= 2);
    assert_eq!((p_len, c_len, p_rb, c_rb), (2 * 67584 + 2048, 6144, 2 * 67584 + 2048, 6144));
    assert_eq!(c_vals, p_vals);
    assert_eq!(c_rows, p_rows);
}

#[test]
fn compact_group_fallback_paths_and_non_aligned_packed_output() {
    let f = Fixture::new();
    let good = full_scratch_list(2, 2);
    let files = [11u8, 23, 45].map(|w| {
        let p = f.0.join(format!("fb-{w}.dxnn"));
        write_graph_with_commands(&p, &[w, 0], 2, [16, 16], &good, 512);
        p
    });

    // 1. Unsupported command in one member (zero-length store / SRAM store / INPUT 2nd-op) keeps the whole group plain.
    for (tag, bad_rec) in [
        ("zero_len", command_record(&[(134, 0x4001_0002), (139, 0x4001_0000), (141, 2)])),
        ("sram_store", command_record(&[(134, 0x4001_0002), (139, 0xD001_0002), (141, 2)])),
        ("input_2nd", command_record(&[(134, 0x4001_0002), (126, 0x0101_0001), (139, 0x4001_0002)])),
    ] {
        let bad_path = f.0.join(format!("bad-{tag}.dxnn"));
        write_graph_with_commands(&bad_path, &[99, 0], 2, [16, 16], &bad_rec, 512);
        let mixed = [files[0].clone(), bad_path, files[2].clone()];
        let card = MockCard::fresh();
        card.lock().unwrap().exec_inf_us = Some(5);
        let mut plan = SessionPlan::open(&mixed).unwrap();
        let graphs: Vec<_> = plan.models.iter().cloned().map(ResidentGraph::new).collect();
        let io = group_extent(&graphs, 0, 3, |g| &g.model).unwrap();
        let refs: Vec<_> = graphs.iter().map(|g| &g.model).collect();
        assert!(packed::CompactGroup::prepare_existing(&mixed, &refs, io, (true, false)).unwrap().is_none(), "{tag}");
        plan.compact_prefill_outputs = true;
        let s = plan.load_with_groups(Submission::Fast, 0, &[(0, 3)]).unwrap();
        assert!(!s.groups[0].compact, "{tag} must fall back to plain group");
        assert_eq!(s.groups[0].extent, 2 * 640 + 128);
    }

    // 2. Device memory fits the plain group but not minimum + reserved -> prepare_groups clears compaction.
    let mut plain_plan = SessionPlan::open(&files).unwrap();
    plain_plan.compact_prefill_outputs = false;
    let plain_mem = plain_plan.memory_for(Submission::Fast, &[(0, 3)], None).unwrap().device_bytes();
    let card_tight = MockCard::fresh_with_mem(plain_mem, 0);
    {
        let mut st = card_tight.lock().unwrap();
        st.exec_inf_us = Some(5);
        st.device_memory = true;
        st.follow_lists = true;
    }
    let mut plan_tight = SessionPlan::open(&files).unwrap();
    plan_tight.compact_prefill_outputs = true;
    let mut s_tight = plan_tight.load_with_groups(Submission::Fast, 0, &[(0, 3)]).unwrap();
    assert!(!s_tight.groups[0].compact);
    assert_eq!(run_group_sample(&mut s_tight, 1.0, 128).unwrap().0, 2 * 640 + 128);
    drop(s_tight);

    let card_room = MockCard::fresh_with_mem(plain_mem + 3 * PAGE, 0);
    {
        let mut st = card_room.lock().unwrap();
        st.exec_inf_us = Some(5);
        st.device_memory = true;
        st.follow_lists = true;
    }
    let mut plan_room = SessionPlan::open(&files).unwrap();
    plan_room.compact_prefill_outputs = true;
    let mut s_room = plan_room.load_with_groups(Submission::Fast, 0, &[(0, 3)]).unwrap();
    assert!(s_room.groups[0].compact);
    assert_eq!(run_group_sample(&mut s_room, 1.0, 128).unwrap().0, 3 * 128);
    drop(s_room);

    // 3. Persistent arena disables grouped-prefill compaction in both memory_for and load_with_groups.
    let card_arena = MockCard::fresh();
    card_arena.lock().unwrap().exec_inf_us = Some(5);
    let arena = Arena { bytes: 4 * PAGE, ..Default::default() };
    let mut plan_arena = SessionPlan::open(&files).unwrap().with_arena(arena);
    plan_arena.compact_prefill_outputs = false;
    let plain_arena_mem = plan_arena.memory_for(Submission::Fast, &[(0, 3)], None).unwrap();
    plan_arena.compact_prefill_outputs = true;
    assert_eq!(plan_arena.memory_for(Submission::Fast, &[(0, 3)], None).unwrap(), plain_arena_mem);
    let mut s_arena = plan_arena.load_with_groups(Submission::Fast, 0, &[(0, 3)]).unwrap();
    assert!(!s_arena.groups[0].compact);

    // 4. Non-64-aligned output_bytes (100 B -> output_len 128 B) through arena_packed.
    s_arena.graphs[0].model.output_bytes = 100;
    s_arena.graphs[1].model.output_bytes = 100;
    let lists = 2 * PAGE;
    let members = [
        PackedMember { graph: 0, row: None, cmds: lists },
        PackedMember { graph: 1, row: None, cmds: lists + 3 * 960 },
    ];
    let mut seen = Vec::new();
    s_arena
        .arena_packed(256, &members, &[9; 128], |i, y| {
            seen.push((i, y.len()));
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, [(0, 100), (1, 100)]);
    let slot = *card_arena.lock().unwrap().executed_slots.last().unwrap();
    let (_, _, g) = s_arena.device.os.installed_plan(slot);
    let (_, _, out_len) = s_arena.device.os.installed_io(slot);
    assert_eq!((g[0].output_bytes, g[0].output_arena, g[1].output_bytes), (100, 128, 100));
    assert_eq!(out_len, 128 + 100);
}

#[test]
fn compact_prefill_env_switch_parsing_and_off_invariance() {
    const MARKER: &str = "DX_TEST_COMPACT_SWITCH";
    const FIXTURE_DIR: &str = "DX_TEST_COMPACT_DIR";
    if let Some(mode) = std::env::var_os(MARKER) {
        let dir = PathBuf::from(std::env::var_os(FIXTURE_DIR).unwrap());
        let files: Vec<PathBuf> = [11u8, 23, 45].into_iter().map(|w| dir.join(format!("sw-{w}.dxnn"))).collect();
        let card = MockCard::fresh();
        {
            let mut st = card.lock().unwrap();
            st.exec_inf_us = Some(5);
            st.device_memory = true;
            st.follow_lists = true;
        }
        let plan = SessionPlan::open(&files).unwrap();
        let mem = plan.memory_for(Submission::Fast, &[(0, 3)], None).unwrap();
        let mut s = plan.load_with_groups(Submission::Fast, 0, &[(0, 3)]).unwrap();
        let mode = mode.to_string_lossy();
        let want_compact = matches!(mode.as_ref(), "on" | "on_check0");
        assert_eq!(s.groups[0].compact, want_compact, "mode={mode}");
        if mode == "checked" {
            assert!(s.outputs_checked().is_some());
        }
        let (readback, vals) = run_group_sample(&mut s, 0.75, 128).unwrap();
        let res = s.residency();
        let (at, sent, installed) = s.device.os.installed_plan(s.groups[0].slot);
        let uploads_digest = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for (off, bytes) in &card.lock().unwrap().uploads {
                h.write_u32(*off);
                h.write(bytes);
            }
            (card.lock().unwrap().uploads.len(), h.finish())
        };
        let vals_bits: Vec<u32> = vals.into_iter().map(f32::to_bits).collect();
        println!("FINGERPRINT={mem:?}|{res:?}|{at}|{sent}|{installed:?}|{uploads_digest:?}|{readback}|{vals_bits:?}");
        return;
    }

    let f = Fixture::new();
    let list = full_scratch_list(2, 2);
    for w in [11u8, 23, 45] {
        write_graph_with_commands(&f.0.join(format!("sw-{w}.dxnn")), &[w, 0], 2, [16, 16], &list, 512);
    }
    let exe = std::env::current_exe().unwrap();
    let name =
        concat!(module_path!(), "::compact_prefill_env_switch_parsing_and_off_invariance").split_once("::").unwrap().1;
    let run = |mode: &str, compact_env: Option<&str>, check_env: Option<&str>| {
        let mut cmd = ProcessCommand::new(&exe);
        cmd.args(["--exact", name, "--nocapture"])
            .env(MARKER, mode)
            .env(FIXTURE_DIR, &f.0)
            .env_remove("DX_COMPACT_PREFILL_GROUPS")
            .env_remove("DX_COMPACT_DECODE_GROUPS")
            .env_remove("DX_CHECK_OUTPUTS");
        if let Some(v) = compact_env {
            cmd.env("DX_COMPACT_PREFILL_GROUPS", v);
        }
        if let Some(v) = check_env {
            cmd.env("DX_CHECK_OUTPUTS", v);
        }
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success() && stdout.contains("1 passed"), "mode={mode}\n{stdout}\n{stderr}");
        let fp = stdout.lines().find_map(|l| l.strip_prefix("FINGERPRINT=")).unwrap().to_owned();
        (fp, stderr)
    };

    let (fp_unset, err_unset) = run("unset", None, None);
    let (fp_zero, err_zero) = run("zero", Some("0"), None);
    let (fp_word, err_word) = run("non_one", Some("true"), None);
    let (fp_empty, err_empty) = run("empty", Some(""), None);
    let (_fp_checked, err_checked) = run("checked", Some("1"), Some("1"));
    let (fp_on, err_on) = run("on", Some("1"), None);
    let (fp_on_check0, err_on_check0) = run("on_check0", Some("1"), Some("0"));

    // Switch off means nothing changes: unset, "0", "true", and "" are bit-for-bit identical.
    assert_eq!(fp_unset, fp_zero);
    assert_eq!(fp_unset, fp_word);
    assert_eq!(fp_unset, fp_empty);
    for (mode, err) in [("unset", &err_unset), ("zero", &err_zero), ("non_one", &err_word), ("empty", &err_empty)] {
        assert_eq!(err, "", "switch-off mode {mode} must emit no stderr");
    }
    assert!(
        !err_checked.contains("compact_prefill_groups="),
        "DX_CHECK_OUTPUTS=1 must disable compaction: {err_checked}"
    );
    assert_eq!(fp_on, fp_on_check0);
    assert_ne!(fp_on, fp_unset);
    let want_log = "compact_prefill_groups=1 readback_bytes_saved_per_pass=1024 extra_command_bytes=12288";
    assert!(err_on.contains(want_log), "unexpected stderr: {err_on}");
    assert!(err_on_check0.contains(want_log), "unexpected stderr: {err_on_check0}");
}

#[test]
fn grouped_decode_compacts_single_row_outputs_and_preserves_values() {
    let f = Fixture::new();
    let mut records = [[0u32; 240]; 2];
    // Single-row decode graph: read 64 B input, write 64 B output and 512 B scratch behind it.
    records[0][134] = 0x4001_0001;
    records[0][139] = 0x4001_0001;
    records[1][139] = 0x4001_0008;
    records[1][141] = 1;
    for rec in &mut records {
        rec[237] = rec[..237].iter().fold(0, |a, b| a ^ b);
    }
    let list: Vec<u8> = records.into_iter().flatten().flat_map(u32::to_le_bytes).collect();
    let files = [11, 23, 45].map(|weight| {
        let path = f.0.join(format!("decode-{weight}.dxnn"));
        write_graph_with_commands(&path, &[weight, 0], 1, [16, 16], &list, 512);
        path
    });
    let card = MockCard::fresh();
    {
        let mut state = card.lock().unwrap();
        state.exec_inf_us = Some(5);
        state.device_memory = true;
        state.follow_lists = true;
    }
    let groups = [(0, 3)];
    let plan = SessionPlan::open(&files).unwrap().with_compact_decode_groups(false);
    let plain = plan.memory_for(Submission::Fast, &groups, None).unwrap();
    let plan = plan.with_compact_decode_groups(true);
    assert!(plan.compact_decode_groups());
    let planned = plan.memory_for(Submission::Fast, &groups, None).unwrap();
    assert_eq!(planned.graph_bytes, plain.graph_bytes + 3 * PAGE);
    let mut s = plan.load_with_groups(Submission::Fast, 0, &groups).unwrap();
    let live = s.residency();
    assert_eq!(live.graph_bytes, planned.graph_bytes);
    assert_eq!(PAGE + live.graph_bytes + live.io_bytes, live.device_bytes);
    for step in 0..4 {
        let x = step as f32 - 1.5;
        let (_, (readback, values)) = s
            .run_group_with(
                0,
                |_, input| {
                    input.fill(0);
                    input[..4].copy_from_slice(&x.to_le_bytes());
                    Ok(())
                },
                |_, data, offsets| {
                    let values = offsets
                        .iter()
                        .flat_map(|&at| data[at..at + 64].as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes))
                        .collect::<Vec<_>>();
                    Ok((data.len(), values))
                },
            )
            .unwrap();
        let expected = [11.0, 23.0, 45.0].into_iter().flat_map(|w| (0..16).map(move |i| x + w + i as f32));
        assert!(values.into_iter().eq(expected));
        assert_eq!(readback, 3 * 64, "only useful decode output bytes should return");
    }
}

#[test]
fn packed_groups_keep_unsupported_and_over_budget_groups_plain() {
    let fixture = Fixture::new();
    let mut records = [[0u32; 240]; 2];
    records[0][134] = 0x4001_0001;
    records[0][139] = 0x4001_0001;
    records[1][139] = 0x4001_0008;
    records[1][141] = 1;
    let paths: Vec<_> = (0..9)
        .map(|index| {
            let mut code = records;
            // A reserved trailer is accepted by the original compact policy, but declines default packing.
            if index == 3 {
                code[0][238] = 1;
            }
            for record in &mut code {
                record[237] = record[..237].iter().fold(0, |sum, word| sum ^ word);
            }
            let list: Vec<u8> = code.into_iter().flatten().flat_map(u32::to_le_bytes).collect();
            let path = fixture.0.join(format!("packed-{index}.dxnn"));
            write_graph_with_commands(&path, &[index + 1, 0], 1, [16, 16], &list, 512);
            path
        })
        .collect();
    let groups = [(3, 3), (0, 3), (6, 3)];
    let plain =
        SessionPlan::open(&paths).unwrap().with_compact_prefill_outputs(false).with_compact_decode_groups(false);
    let plain_memory = plain.memory_for(Submission::Fast, &groups, None).unwrap();
    let switch = crate::PathSwitch::read("DX_PACKED_GROUPS");
    if crate::PathSwitch::read("DX_CHECK_OUTPUTS") == crate::PathSwitch::On {
        // Output validation requires original group layouts.
        let plan = plain.with_packed_groups(&groups, 3 * PAGE).unwrap();
        assert_eq!(plan.memory_for(Submission::Fast, &groups, None).unwrap(), plain_memory);
        let _card = MockCard::fresh();
        let session = plan.load_with_groups(Submission::Fast, 0, &groups).unwrap();
        assert_eq!(session.packed_group_status(), crate::PackedGroupStatus::inactive(switch, "output_check"));
        return;
    }
    let mut plan = plain;
    plan.packed_groups =
        packed::PackedGroups::new(&paths, plan.models(), &groups, 3 * PAGE, crate::PathSwitch::On).unwrap();
    let planned = plan.memory_for(Submission::Fast, &groups, None).unwrap();
    assert_eq!(planned.graph_bytes - plain_memory.graph_bytes, 3 * PAGE);
    let _card = MockCard::fresh();
    let mut preview =
        SessionPlan::open(&paths).unwrap().with_compact_prefill_outputs(false).with_compact_decode_groups(false);
    preview.packed_groups =
        packed::PackedGroups::new(&paths, preview.models(), &groups, 3 * PAGE, crate::PathSwitch::On).unwrap();
    let session = plan.load_with_groups(Submission::Fast, 0, &groups).unwrap();
    let preview = session.preview_packed_groups(preview.packed_group_preview(), &groups).unwrap();
    assert_eq!(preview.groups, 1);
    assert_eq!(preview.reason, Some("layout_checks,command_budget"));
    assert_eq!(session.packed_group_status(), preview);
    let via_env = SessionPlan::open(&paths)
        .unwrap()
        .with_compact_prefill_outputs(false)
        .with_compact_decode_groups(false)
        .with_packed_groups(&groups, 3 * PAGE)
        .unwrap();
    let via_env = session.preview_packed_groups(via_env.packed_group_preview(), &groups).unwrap();
    assert_eq!(via_env.switch, switch);
    if !switch.enabled(true) {
        assert_eq!((via_env.groups, via_env.reason), (0, None));
    } else {
        assert_eq!((via_env.groups, via_env.reason), (preview.groups, preview.reason));
    }
    assert_eq!(session.residency().graph_bytes, planned.graph_bytes);
    for ((first, _), expected) in groups.into_iter().zip([1216, 192, 1216]) {
        assert_eq!(session.group_output_extent(session.group_of(first).unwrap()), Some(expected));
    }
}

#[test]
fn residency_tracks_actual_graph_and_io_bytes_when_compaction_clears() {
    let f = Fixture::new();
    let mut records = [[0u32; 240]; 2];
    // Unsupported second-operand INPUT load (0x0101_0001) forces CompactGroup::prepare to decline
    // compaction at load time even though SessionPlan::memory_for conservatively reserves 3 * PAGE.
    records[0][126] = 0x0101_0001;
    records[0][134] = 0x4001_0001;
    records[0][139] = 0x4001_0001;
    records[1][139] = 0x4001_0008;
    records[1][141] = 1;
    for rec in &mut records {
        rec[237] = rec[..237].iter().fold(0, |a, b| a ^ b);
    }
    let list: Vec<u8> = records.into_iter().flatten().flat_map(u32::to_le_bytes).collect();
    let files = [11, 23, 45].map(|weight| {
        let path = f.0.join(format!("decode-fallback-{weight}.dxnn"));
        write_graph_with_commands(&path, &[weight, 0], 1, [16, 16], &list, 512);
        path
    });
    let groups = [(0, 3)];
    let plan = SessionPlan::open(&files).unwrap().with_compact_decode_groups(false);
    let plain = plan.memory_for(Submission::Fast, &groups, None).unwrap();
    let plan = plan.with_compact_decode_groups(true);
    let planned = plan.memory_for(Submission::Fast, &groups, None).unwrap();
    assert_eq!(planned.graph_bytes, plain.graph_bytes + 3 * PAGE);

    let _card = MockCard::fresh();
    let session = plan.load_with_groups(Submission::Fast, 0, &groups).unwrap();
    let live = session.residency();
    assert_eq!(live.graph_bytes, plain.graph_bytes);
    assert_eq!(PAGE + live.graph_bytes + live.io_bytes, live.device_bytes);
    assert!(
        live.device_bytes < PAGE + planned.graph_bytes,
        "regression case: live device_bytes ({}) < PAGE + planned.graph_bytes ({})",
        live.device_bytes,
        PAGE + planned.graph_bytes
    );

    // Also test tight device memory where prepare_groups clears compact because minimum + reserved > top.
    let mut good_records = [[0u32; 240]; 2];
    good_records[0][134] = 0x4001_0001;
    good_records[0][139] = 0x4001_0001;
    good_records[1][139] = 0x4001_0008;
    good_records[1][141] = 1;
    for rec in &mut good_records {
        rec[237] = rec[..237].iter().fold(0, |a, b| a ^ b);
    }
    let good_list: Vec<u8> = good_records.into_iter().flatten().flat_map(u32::to_le_bytes).collect();
    let tight_files = [11, 23, 45].map(|weight| {
        let path = f.0.join(format!("decode-tight-{weight}.dxnn"));
        write_graph_with_commands(&path, &[weight, 0], 1, [16, 16], &good_list, 512);
        path
    });
    let tight_plan = SessionPlan::open(&tight_files).unwrap().with_compact_decode_groups(false);
    let tight_plain = tight_plan.memory_for(Submission::Fast, &groups, None).unwrap();
    let tight_plan = tight_plan.with_compact_decode_groups(true);
    let tight_planned = tight_plan.memory_for(Submission::Fast, &groups, None).unwrap();
    assert_eq!(tight_planned.graph_bytes, tight_plain.graph_bytes + 3 * PAGE);
    // Give the card enough room for the uncompacted session, but less than planned with +3 * PAGE.
    let _tight_card = MockCard::fresh_with_mem(tight_plain.device_bytes() + PAGE, 0);
    let tight_session = tight_plan.load_with_groups(Submission::Fast, 0, &groups).unwrap();
    let tight_live = tight_session.residency();
    assert_eq!(tight_live.graph_bytes, tight_plain.graph_bytes);
    assert_eq!(PAGE + tight_live.graph_bytes + tight_live.io_bytes, tight_live.device_bytes);
    assert!(tight_live.device_bytes < PAGE + tight_planned.graph_bytes);
}

const LANE_BYTES: usize = 4096;

fn prepare_pair(fixture: &Fixture) -> (SessionPlan, [PackedMember; 2]) {
    let path = fixture.0.join("projection.dxnn");
    let mut commands = [[0u32; 240]; 2];
    // Load input, store a scratch row, then use that scratch in the output.
    commands[0][134] = 0x4001_0040;
    commands[0][139] = 0x4001_0008;
    commands[0][141] = 64;
    commands[1][134] = 0xC001_0008;
    commands[1][136] = 64;
    commands[1][139] = 0x4001_0040;
    for command in &mut commands {
        command[237] = command[..237].iter().fold(0, |acc, word| acc ^ word);
    }
    let code: Vec<_> = commands.into_iter().flatten().flat_map(u32::to_le_bytes).collect();
    write_graph_with_commands(&path, &[17, 0], 16, [64, 64], &code, 512);
    let plan = SessionPlan::open(&[path]).unwrap();
    let lists = crate::packed_pair_commands(&code, &plan.models()[0]).unwrap();
    let mut arena = Arena { bytes: 8 * PAGE, ..Arena::default() };
    let mut offsets = [5 * PAGE, 6 * PAGE].into_iter();
    let members = lists.map(|list| {
        let cmds = offsets.next().unwrap();
        arena.tables.push((cmds, list));
        PackedMember { graph: 0, row: None, cmds }
    });
    let pair_bytes = 2 * LANE_BYTES as u32;
    (plan.with_arena(arena).with_arena_io(&[(pair_bytes, pair_bytes)]), members)
}

#[test]
fn optional_pair_checks_memory_before_upload_and_keeps_the_ordinary_commands() {
    let fixture = Fixture::new();
    let (plan, _) = prepare_pair(&fixture);
    let baseline = plan.memory().device_bytes();
    let pair_bytes = 2 * LANE_BYTES as u32;
    let needed = baseline + 8 * PAGE;
    for (memory, features, reason) in [
        (needed - PAGE, dx_uapi::FEATURE_ASYNC, Some("device_memory")),
        (needed, 0, Some("device_capabilities")),
        (needed, dx_uapi::FEATURE_ASYNC, None),
    ] {
        let (plain_card, guard) = MockCard::install(memory, 32 * 1024);
        plain_card.lock().unwrap().async_features = features;
        let common = fixture.0.join("projection.dxnn");
        let plain = SessionPlan::open(&[common]).unwrap().load(Submission::Fast, 0).unwrap();
        let used = plain.residency().device_bytes;
        let uploads = plain_card.lock().unwrap().uploads.clone();
        drop(plain);
        drop(guard);

        let (card, _guard) = MockCard::install(memory, 32 * 1024);
        card.lock().unwrap().async_features = features;
        let (paired, _) = prepare_pair(&fixture);
        let got = paired.with_optional_arena_io(&[(pair_bytes, pair_bytes)]).load(Submission::Fast, 0).unwrap();
        assert_eq!(got.optional_arena_fallback(), reason);
        if reason.is_some() {
            assert_eq!(got.residency().device_bytes, used);
            assert_eq!(got.arena_bytes(), 0);
            assert_eq!(card.lock().unwrap().uploads, uploads);
        } else {
            assert_eq!(got.arena_bytes(), 8 * PAGE);
            assert!(got.packed_arena_dma(pair_bytes, pair_bytes).is_some());
            assert!(got.residency().device_bytes <= memory);
        }
    }
}

#[test]
fn optional_coherent_arena_reserves_the_requested_window_or_keeps_the_ordinary_session() {
    let fixture = Fixture::new();
    let files = fixture.graphs(&[(b"first", 1), (b"second", 1), (b"third", 1)]);
    let arena = Arena { bytes: 4 * PAGE, tables: vec![(64, vec![9; 64])], ..Default::default() };
    let window = 4 * PAGE;
    let needed = 6 * PAGE + arena.bytes + window;
    for (memory, fast, max_window, reason) in [
        (needed, true, window, None),
        (needed - PAGE, true, window, Some("device_memory")),
        (needed, false, window, Some("device_capabilities")),
        (needed, true, window - PAGE, Some("dma_window")),
    ] {
        let load = |want_arena| {
            let (card, _guard) = MockCard::install(memory, 0);
            {
                let mut card = card.lock().unwrap();
                card.fast_caps_supported = fast;
                card.max_v1_mapping = max_window as u32;
            }
            let mut plan = SessionPlan::open(&files).unwrap();
            if want_arena {
                plan = plan.with_optional_arena(arena.clone(), window, 3);
            }
            let session = plan.load(Submission::Automatic, 0).unwrap();
            let uploads = card.lock().unwrap().uploads.clone();
            (session.residency(), session.arena_bytes(), session.optional_arena_fallback(), uploads)
        };
        let (ordinary, _, _, ordinary_uploads) = load(false);
        let (residency, bytes, got_reason, uploads) = load(true);
        assert_eq!(got_reason, reason);
        if reason.is_none() {
            assert_eq!(bytes, arena.bytes);
            assert_eq!(residency.mapped_bytes as u64, window);
            assert_eq!(residency.device_bytes, needed);
            assert!(residency.batch_capacity >= 3);
            assert_eq!(uploads[..ordinary_uploads.len()], ordinary_uploads);
            assert_eq!(
                uploads[ordinary_uploads.len()..],
                [
                    (window as u32 + 64, vec![9; 64]),
                    (window as u32, vec![0; 64]),
                    (window as u32 + 128, vec![0; arena.bytes as usize - 128])
                ]
            );
        } else {
            assert_eq!(bytes, 0);
            assert_eq!(residency, ordinary);
            assert_eq!(uploads, ordinary_uploads);
        }
    }
}

#[test]
fn optional_coherent_arena_releases_its_space_after_mapping_steps_down() {
    let fixture = Fixture::new();
    let files = fixture.graphs(&[(b"first", 1), (b"second", 1), (b"third", 1)]);
    let (card, _guard) = MockCard::install(16 * PAGE, 0);
    card.lock().unwrap().max_alloc_window = Some(2 * PAGE as usize);
    let session = SessionPlan::open(&files)
        .unwrap()
        .with_optional_arena(Arena { bytes: 4 * PAGE, ..Default::default() }, 4 * PAGE, 3)
        .load(Submission::Automatic, 0)
        .unwrap();
    assert_eq!(session.optional_arena_fallback(), Some("dma_window"));
    assert_eq!(session.arena_bytes(), 0);
    assert_eq!(session.residency().device_bytes, 8 * PAGE);
    assert_eq!(session.residency().mapped_bytes as u64, 2 * PAGE);
    assert_eq!(session.device_available, 9 * PAGE);
}

#[test]
fn ordinary_session_keeps_graph_upload_order_layout_and_capability_probe() {
    let fixture = Fixture::new();
    let files = fixture.graphs(&[(b"first", 1), (b"second", 1), (b"third", 1)]);
    let (card, _guard) = MockCard::install(16 * PAGE, 0);
    let session = SessionPlan::open(&files).unwrap().load(Submission::Fast, 0).unwrap();
    assert_eq!(session.optional_arena_fallback(), None);
    assert_eq!(session.arena_bytes(), 0);
    assert_eq!(session.residency().device_bytes, 8 * PAGE);
    assert_eq!(session.residency().mapped_bytes as u64, 2 * PAGE);
    assert_eq!(session.top_slot, dx_uapi::FAST_MAX_PLANS as usize);
    let page = PAGE as u32;
    let card = card.lock().unwrap();
    assert_eq!(card.ext_probes_before_upload, 0);
    assert_eq!(card.ext_probes_after_upload, 1);
    assert_eq!(
        card.uploads,
        [
            (14 * page, RMAP.to_vec()),
            (15 * page, b"first".to_vec()),
            (12 * page, RMAP.to_vec()),
            (13 * page, b"second".to_vec()),
            (10 * page, RMAP.to_vec()),
            (11 * page, b"third".to_vec()),
        ]
    );
}

#[test]
fn packed_pair_retries_smaller_window_and_refuses_partial_results() {
    for missing_write in [false, true] {
        let fixture = Fixture::new();
        let (plan, members) = prepare_pair(&fixture);
        let (card, _guard) = MockCard::install(1 << 20, 32 * 1024);
        {
            let mut card = card.lock().unwrap();
            card.max_v1_mapping = 32 * 1024;
            card.max_alloc_window = Some(16 * 1024);
            card.async_features = dx_uapi::FEATURE_ASYNC;
            card.exec_inf_us = Some(10);
            card.device_memory = true;
            card.follow_lists = true;
        }
        let mut session = plan.load_checked_fast(0).unwrap();
        assert!(session.residency().mapped_bytes <= 16 * 1024);
        assert_eq!(session.residency().pinned_buffers, 2);
        let input = |buf: &mut [u8], value: f32| {
            buf.fill(0);
            buf[..4].copy_from_slice(&value.to_le_bytes());
        };
        let values = [1.5, -2.25];
        let expected: Vec<_> = values
            .iter()
            .flat_map(|&value| {
                session
                    .run_raw_with(
                        0,
                        |_, buf| {
                            input(buf, value);
                            Ok(())
                        },
                        |_, out| Ok(out.to_vec()),
                    )
                    .unwrap()
                    .1
            })
            .collect();
        let fill = |buf: &mut [u8]| {
            for (chunk, value) in buf.as_chunks_mut::<LANE_BYTES>().0.iter_mut().zip(values) {
                input(chunk, value);
            }
            Ok(())
        };
        let (us, output) =
            session.arena_packed_with(0, &members, 2 * LANE_BYTES, fill, |out| Ok(out.to_vec())).unwrap();
        assert_eq!(us, 20);
        assert_eq!(output, expected);
        {
            let mut card = card.lock().unwrap();
            if missing_write {
                card.skip_result = Some(1);
            } else {
                card.bad_member = Some(1);
            }
        }
        let err = session
            .arena_packed_with(0, &members, 2 * LANE_BYTES, fill, |_| -> Result<()> {
                panic!("a failed pair must publish no outputs")
            })
            .unwrap_err();
        assert!(err.message.contains("invalid v3 completion"), "{err}");
        assert!(session.is_in_flight());
        let calls = card.lock().unwrap().calls.len();
        assert!(session.arena_packed_with(0, &members, 2 * LANE_BYTES, fill, |_| Ok(())).is_err());
        assert_eq!(card.lock().unwrap().calls.len(), calls);
    }
}

#[test]
fn packed_pair_allocation_failure_closes_before_freeing_and_can_retry() {
    let fixture = Fixture::new();
    let (plan, _) = prepare_pair(&fixture);
    let (card, _guard) = MockCard::install(1 << 20, 16 * 1024);
    {
        let mut card = card.lock().unwrap();
        card.max_v1_mapping = 16 * 1024;
        card.async_features = dx_uapi::FEATURE_ASYNC;
        card.fail_alloc_after = Some(1);
    }
    let err = plan.load_checked_fast(0).unwrap_err();
    assert!(err.message.contains("DMA allocation"), "{err}");
    {
        let mut card = card.lock().unwrap();
        assert!(!card.calls.contains(&Call::Map));
        assert!(!card.calls.contains(&Call::Exec));
        assert_eq!(card.drop_events, [DropEvent::Close { buffers_owned: true }, DropEvent::FreeBuffers { count: 1 }]);
        card.fail_alloc_after = None;
        card.drop_events.clear();
    }
    let (plan, _) = prepare_pair(&fixture);
    let session = plan.load_checked_fast(0).unwrap();
    assert_eq!(session.residency().pinned_buffers, 2);
    drop(session);
    assert_eq!(
        card.lock().unwrap().drop_events,
        [
            DropEvent::UnmapWindow { buffers_owned: true, file_open: true },
            DropEvent::Close { buffers_owned: true },
            DropEvent::FreeBuffers { count: 2 },
        ]
    );
}

#[test]
fn optional_packed_pair_leaves_single_dispatch_available_on_partial_allocation() {
    let fixture = Fixture::new();
    let (plan, _) = prepare_pair(&fixture);
    let (card, _guard) = MockCard::install(1 << 20, 16 * 1024);
    {
        let mut card = card.lock().unwrap();
        card.max_v1_mapping = 16 * 1024;
        card.async_features = dx_uapi::FEATURE_ASYNC;
        card.fail_alloc_after = Some(1);
        card.exec_inf_us = Some(10);
    }
    let pair = 2 * LANE_BYTES as u32;
    let mut session = plan.with_optional_arena_io(&[(pair, pair)]).load_checked_fast(0).unwrap();
    assert_eq!(session.packed_arena_dma(pair, pair), None);
    assert_eq!(session.optional_arena_fallback(), Some("pair_dma"));
    assert_eq!((session.residency().pinned_buffers, session.arena_bytes()), (0, 0));
    for _ in 0..2 {
        let (response, ()) = session
            .run_raw_with(
                0,
                |_, buf| {
                    buf.fill(0);
                    Ok(())
                },
                |_, _| Ok(()),
            )
            .unwrap();
        assert_eq!(response.inf_time, 10);
    }
    drop(session);
    assert_eq!(
        card.lock().unwrap().drop_events,
        [DropEvent::UnmapWindow { buffers_owned: false, file_open: true }, DropEvent::Close { buffers_owned: false }]
    );
}

#[test]
fn optional_packed_pair_falls_back_when_the_driver_refuses_one_registration() {
    for errno in [libc::EINVAL, libc::ENOSPC, libc::EIO] {
        let fixture = Fixture::new();
        let (plan, _) = prepare_pair(&fixture);
        let (card, _guard) = MockCard::install(1 << 20, 16 * 1024);
        {
            let mut card = card.lock().unwrap();
            card.max_v1_mapping = 16 * 1024;
            card.async_features = dx_uapi::FEATURE_ASYNC;
            card.fail_registration = Some((2, errno));
            card.exec_inf_us = Some(10);
        }
        let pair = 2 * LANE_BYTES as u32;
        let loaded = plan.with_optional_arena_io(&[(pair, pair)]).load_checked_fast(0);
        if errno == libc::EIO {
            assert_eq!(loaded.unwrap_err().errno(), Some(libc::EIO));
            continue;
        }
        let mut session = loaded.unwrap();
        assert_eq!(session.packed_arena_dma(pair, pair), None);
        assert_eq!(session.optional_arena_fallback(), Some("pair_dma"));
        assert_eq!((session.residency().pinned_buffers, session.arena_bytes()), (0, 0));
        for _ in 0..2 {
            let (response, ()) = session.run_raw_with(0, |_, _| Ok(()), |_, _| Ok(())).unwrap();
            assert_eq!(response.inf_time, 10);
        }
    }
}

/// A card whose window holds one lane but no pair, so that pairs need registered buffers.
fn lane_window_card(memlock_pages: Option<usize>, window: Option<usize>) -> (Arc<Mutex<MockCard>>, MockGuard) {
    let (card, guard) = MockCard::install(1 << 20, 16 * 1024);
    {
        let mut card = card.lock().unwrap();
        card.max_v1_mapping = 16 * 1024;
        card.max_alloc_window = window;
        card.memlock = memlock_pages.map(|pages| pages * PAGE as usize);
        card.async_features = dx_uapi::FEATURE_ASYNC;
        card.exec_inf_us = Some(10);
    }
    (card, guard)
}

fn run_lane(session: &mut Session) {
    for _ in 0..2 {
        assert_eq!(session.run_raw_with(0, |_, _| Ok(()), |_, _| Ok(())).unwrap().0.inf_time, 10);
    }
}

#[test]
fn optional_pairs_leave_the_locked_memory_limit_to_ordinary_graphs() {
    let pair = 2 * LANE_BYTES as u32;
    // The driver refuses every window but the first page. The lane then needs two registered pages
    // and the pair four more.
    for (pages, dma) in [(2, None), (3, None), (5, None), (6, Some("registered"))] {
        let fixture = Fixture::new();
        let (plan, _) = prepare_pair(&fixture);
        let (_card, guard) = lane_window_card(Some(pages), Some(PAGE as usize));
        let plain = SessionPlan::open(&[fixture.0.join("projection.dxnn")]).unwrap().load(Submission::Fast, 0).unwrap();
        let (ordinary, available) = (plain.residency(), plain.device_available);
        assert_eq!((ordinary.pinned_buffers, ordinary.mapped_bytes as u64), (2, PAGE));
        drop(plain);
        drop(guard);

        let (card, _guard) = lane_window_card(Some(pages), Some(PAGE as usize));
        let mut session = plan.with_optional_arena_io(&[(pair, pair)]).load_checked_fast(0).unwrap();
        assert_eq!(session.packed_arena_dma(pair, pair), dma, "{pages} pages");
        if dma.is_none() {
            assert_eq!(session.optional_arena_fallback(), Some("pair_dma"));
            assert_eq!((session.residency(), session.device_available), (ordinary, available));
            assert_eq!(session.device.os.live_buffers(), 2);
            assert_eq!(card.lock().unwrap().registered_bytes as u64, 2 * PAGE);
        } else {
            assert_eq!(session.optional_arena_fallback(), None);
            assert_eq!((session.residency().pinned_buffers, session.arena_bytes()), (4, 8 * PAGE));
        }
        run_lane(&mut session);
    }
}

#[test]
fn refused_optional_pairs_give_back_card_memory_and_host_buffers() {
    let pair = 2 * LANE_BYTES as u32;
    // No room for the first buffer, and room for the input only.
    for pages in [0, 3] {
        let fixture = Fixture::new();
        let (plan, _) = prepare_pair(&fixture);
        let (_card, guard) = lane_window_card(Some(pages), None);
        let plain = SessionPlan::open(&[fixture.0.join("projection.dxnn")]).unwrap().load(Submission::Fast, 0).unwrap();
        let expected = (plain.residency(), plain.device_available, plain.top_slot);
        drop(plain);
        drop(guard);

        let (card, _guard) = lane_window_card(Some(pages), None);
        let mut session = plan.with_optional_arena_io(&[(pair, pair)]).load_checked_fast(0).unwrap();
        assert_eq!(session.optional_arena_fallback(), Some("pair_dma"));
        assert_eq!(session.arena_bytes(), 0);
        assert_eq!((session.residency(), session.device_available, session.top_slot), expected);
        assert_eq!(session.device.os.live_buffers(), 0);
        assert_eq!(card.lock().unwrap().registered_bytes, 0);
        run_lane(&mut session);
    }
}

#[test]
fn half_registered_pair_makes_room_for_the_next_one() {
    let fixture = Fixture::new();
    let (plan, _) = prepare_pair(&fixture);
    let (card, _guard) = lane_window_card(Some(6), None);
    let (large, pair) = (4 * LANE_BYTES as u32, 2 * LANE_BYTES as u32);
    let session = plan.with_optional_arena_io(&[(large, large), (pair, pair)]).load_checked_fast(0).unwrap();
    assert_eq!(session.optional_arena_fallback(), None);
    assert_eq!(session.packed_arena_dma(large, large), None);
    assert_eq!(session.packed_arena_dma(pair, pair), Some("registered"));
    assert_eq!((session.residency().pinned_buffers, session.device.os.live_buffers()), (2, 2));
    assert_eq!(card.lock().unwrap().registered_bytes as u64, 4 * PAGE);
}

#[test]
fn pair_buffer_the_driver_keeps_is_not_freed_under_an_ordinary_graph() {
    let fixture = Fixture::new();
    let (plan, _) = prepare_pair(&fixture);
    // The first page is the only window. The pair fits the limit until then, and the driver refuses to
    // unregister its input, which has the size of a lane's input. The lane then runs from that buffer, and
    // the pair's output no longer fits.
    let (card, _guard) = lane_window_card(Some(5), Some(PAGE as usize));
    card.lock().unwrap().fail_unregister = Some(libc::EBUSY);
    let (lane, large) = (LANE_BYTES as u32, 4 * LANE_BYTES as u32);
    let mut session = plan.with_optional_arena_io(&[(lane, large)]).load_checked_fast(0).unwrap();
    assert_eq!(card.lock().unwrap().fail_unregister, None);
    assert_eq!(session.optional_arena_fallback(), Some("pair_dma"));
    assert_eq!((session.residency().pinned_buffers, session.device.os.live_buffers()), (2, 2));
    run_lane(&mut session);
}

#[test]
fn window_refused_for_a_pair_falls_back_to_the_ordinary_size() {
    let fixture = Fixture::new();
    let (first, _) = prepare_pair(&fixture);
    let path = fixture.0.join("projection.dxnn");
    let arena = first.arena.clone().unwrap();
    let paths = [&path, &path, &path];
    let load = |limit: Option<usize>, paired: bool| {
        let (card, _guard) = MockCard::install(1 << 20, 128 * 1024);
        {
            let mut card = card.lock().unwrap();
            card.max_v1_mapping = 128 * 1024;
            card.max_alloc_window = limit;
            card.async_features = dx_uapi::FEATURE_ASYNC;
        }
        let mut plan = SessionPlan::open(&paths).unwrap();
        if paired {
            let pair = 12 * LANE_BYTES as u32;
            plan = plan.with_arena(arena.clone()).with_optional_arena_io(&[(pair, pair)]);
        }
        let session = plan.load(Submission::Fast, 0).unwrap();
        let maps = card.lock().unwrap().calls.iter().filter(|call| **call == Call::Map).count();
        (session.residency(), maps)
    };
    let (ordinary, _) = load(None, false);
    assert!(ordinary.batch_capacity > 1);
    let (paired, maps) = load(Some(ordinary.mapped_bytes), true);
    assert_eq!((paired.mapped_bytes, paired.batch_capacity), (ordinary.mapped_bytes, ordinary.batch_capacity));
    // One refused attempt at the pair's size, without waiting, then the ordinary window.
    assert_eq!(maps, 2);
}

#[test]
fn single_graph_arena_supports_arena_batch_packed_window_and_optional_arena() {
    let f = Fixture::new();
    let files = f.graphs(&[(b"weights", 1)]);
    let arena = Arena { bytes: 4 * PAGE, ..Default::default() };

    let card = MockCard::fresh();
    card.lock().unwrap().exec_inf_us = Some(5);
    let mut s = SessionPlan::open(&files)
        .unwrap()
        .with_arena(arena.clone())
        .with_packed_window(4 * PAGE)
        .load(Submission::Fast, 0)
        .unwrap();
    assert!(s.residency().batch_capacity >= 2);
    assert_eq!(s.residency().mapped_bytes, 4 * PAGE as usize);
    let us = s.arena_batch(256, &[(0, Some(1024)), (0, Some(1088))], &[9; 64], |_, _| Ok(())).unwrap();
    assert_eq!(us, 10);
    drop(s);

    let card = MockCard::fresh();
    card.lock().unwrap().exec_inf_us = Some(5);
    let opt = SessionPlan::open(&files)
        .unwrap()
        .with_optional_arena(arena, 4 * PAGE, 2)
        .load(Submission::Automatic, 0)
        .unwrap();
    assert_eq!(opt.optional_arena_fallback(), None);
    assert_eq!(opt.residency().mapped_bytes, 4 * PAGE as usize);
    assert!(opt.residency().batch_capacity >= 2);
}
