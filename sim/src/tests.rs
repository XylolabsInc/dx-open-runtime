// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::CompilerProgram;
use dx_rt::sim::{InputKind, Layout, Program};
use dx_rt::{Arena, ArenaBinding, ArenaCall, COMMAND_BYTES, ResidentCall, Runtime, Session, SessionPlan, Submission};
use dx_uapi::PAGE;
use std::path::PathBuf;

#[path = "../../runtime/crates/dx-rt/src/session/test_graph.rs"]
mod test_graph;
use test_graph::{Fixture, write_graph_with_commands};

// Two records from GraphBuilder::input_scaled(64, scale, output).
fn commands(scale: f32, refused: bool, store_offset: u32) -> Vec<u8> {
    let mut records = [[0u32; 240]; 2];
    for (i, word) in [
        (0, 0x2020),
        (1, 0x4040_2000),
        (10, u32::from(refused)),
        (13, 0x80),
        (17, scale.to_bits()),
        (83, 1),
        (85, 0x0004_0004),
        (86, 0x0004_0001),
        (92, 0x8001_0004),
        (94, 0x0040_0000),
        (102, 0x0041_0000),
        (113, 0x2000_0004),
        (114, 4),
        (115, 1),
        (116, 4),
        (118, 4),
        (120, 0x3f01_3f00),
        (125, 1),
        (134, 0x4001_0004),
        (135, 4),
        (137, 4),
        (138, 0x0400_0000),
        (168, 1),
        (170, 0x0001_0001),
        (171, 1),
        (172, 1),
        (173, 0x0001_0000),
        (177, 0x0001_0004),
        (187, 0x0041_0000),
        (198, 0x4000_0001),
        (200, 1),
        (201, 4),
        (205, 0x3f3f_3f3f),
        (210, 1),
    ] {
        records[0][i] = word;
    }
    for (i, word) in [
        (0, 0x2000),
        (2, 1),
        (94, 0x0040_0000),
        (120, 0x3f3f_3f3f),
        (125, 2),
        (139, 0x4001_0004),
        (140, 4),
        (141, store_offset),
        (142, 4),
        (143, 0x0400_0800),
        (205, 0x3f3f_3f3f),
    ] {
        records[1][i] = word;
    }
    for rec in &mut records {
        rec[237] = rec[..237].iter().fold(0, |sum, word| sum ^ word);
    }
    records.into_iter().flatten().flat_map(u32::to_le_bytes).collect()
}

fn graph(dir: &Fixture, name: &str, records: &[u8], scratch: usize) -> PathBuf {
    let path = dir.0.join(name);
    write_graph_with_commands(&path, &[0; 64], 1, [64, 64], records, scratch);
    path
}

fn register() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| dx_rt::sim::register::<CompilerProgram>().unwrap());
}

fn row(v: f32) -> Vec<u8> {
    v.to_le_bytes().repeat(64)
}

#[test]
fn compiler_executes_a_shifted_input_and_scratch_transfer() {
    let mut list = commands(2.0, false, 8);
    let words = list.as_chunks_mut::<4>().0;
    words[136] = 4u32.to_le_bytes(); // Load from the second 256-byte input.
    words[237] = (u32::from_le_bytes(words[237]) ^ 4).to_le_bytes();
    let program = CompilerProgram::decode(
        &list,
        Layout { input_kind: InputKind::F32, input_bytes: 512, output_bytes: 768, weight_bytes: 64 },
    )
    .unwrap();
    let output = program.run(&[0; 64], &[row(1.5), row(2.0)].concat(), &[]).unwrap();
    assert_eq!(&output.unknown[..8], &[u64::MAX; 8]);
    assert_eq!(&output.unknown[8..], &[0; 4]);
    assert_eq!(&output.bytes[512..], row(4.0));
}

#[test]
fn all_submissions_and_runtime_compute_the_graph() {
    register();
    let dir = Fixture::new();
    let files = [graph(&dir, "scale.dxnn", &commands(2.0, false, 0), 64)];
    let x = [1.5; 64];
    let mut y = [0.0; 64];
    for mode in [Submission::Combined, Submission::Split, Submission::Automatic, Submission::Fast] {
        let mut session = Session::new(&files, mode, 0).unwrap();
        assert_eq!(session.fast_count(), usize::from(matches!(mode, Submission::Automatic | Submission::Fast)));
        session.set_exec_timing(true);
        let response = session.run_f32(0, &x, &mut y).unwrap();
        assert_eq!(y, [3.0; 64]);
        assert!(response.inf_time > 0);
        assert!(session.last_exec().is_none());
    }
    let mut session = Session::with_pinned_io(&files, Submission::Fast, 0, 0..1, 1 << 20).unwrap();
    assert_eq!(session.residency().pinned_buffers, 2);
    session.run_f32(0, &x, &mut y).unwrap();
    assert_eq!(y, [3.0; 64]);

    let mut runtime = Runtime::new(&files[0], Submission::Fast, 0).unwrap();
    runtime.input("x").unwrap().copy_from_slice(&x);
    runtime.run().unwrap();
    assert_eq!(runtime.output("y").unwrap(), [3.0; 64]);
}

#[test]
fn async_batch_and_chains_use_the_simulated_device() {
    register();
    let dir = Fixture::new();
    let files = [
        graph(&dir, "double.dxnn", &commands(2.0, false, 0), 64),
        graph(&dir, "triple.dxnn", &commands(3.0, false, 0), 0),
    ];
    let mut s = Session::new(&files, Submission::Fast, 0).unwrap();
    assert!(s.async_supported());
    s.submit_raw_with(1, |_, input| {
        input.copy_from_slice(&row(1.5));
        Ok(())
    })
    .unwrap();
    assert!(s.is_in_flight());
    assert!(s.wait_raw_with(0, |_, _| Ok(())).is_err());
    let (r, ()) = s
        .wait_raw_with(1, |_, out| {
            assert_eq!(out, row(4.5));
            Ok(())
        })
        .unwrap();
    assert!(r.inf_time > 0);
    assert!(!s.is_in_flight());

    let a = s.batch_output_offset(0, 2, 0).unwrap();
    let b = s.batch_output_offset(0, 2, 1).unwrap();
    s.run_batch_raw_with(
        0,
        2,
        |input| input.copy_from_slice(&row(1.5)),
        |io| {
            assert_eq!(&io[a..a + 256], row(3.0));
            assert_eq!(&io[a + 256..b], [0xff; 64]);
            assert_eq!(&io[b..b + 256], row(4.5));
        },
    )
    .unwrap();

    let mut output = row(0.0);
    let result = s.run_chain(&[0, 1], &row(1.5), &mut output).unwrap();
    assert!(result.device_resident);
    assert_eq!(output, row(9.0));
}

#[test]
fn resident_calls_keep_the_output_and_return_the_terminal_word() {
    register();
    let dir = Fixture::new();
    let files = [graph(&dir, "resident.dxnn", &commands(2.0, false, 0), 64)];
    let mut session = SessionPlan::open(&files).unwrap().load_resident(PAGE, 0, |send| send(0, &row(1.5))).unwrap();
    let (us, word) = session.execute(ResidentCall { graph: 0, input: 0, row: None, return_word: false }).unwrap();
    assert!(us > 0);
    assert_eq!(word, None);
    let (_, word) = session.execute(ResidentCall { graph: 0, input: 256, row: None, return_word: true }).unwrap();
    assert_eq!(word, Some(6.0_f32.to_bits()));
}

#[test]
fn missing_upload_is_unknown() {
    register();
    let dir = Fixture::new();
    let files = [graph(&dir, "resident.dxnn", &commands(2.0, false, 0), 64)];
    let mut session = SessionPlan::open(&files).unwrap().load_resident(PAGE, 0, |_| Ok(())).unwrap();
    let e = session.execute(ResidentCall { graph: 0, input: 0, row: None, return_word: true }).unwrap_err();
    assert!(e.message.contains("resident.dxnn") && e.message.contains("unknown"), "{e}");
}

#[test]
fn bound_commands_are_redecoded_after_rewrites_at_the_same_address() {
    register();
    let dir = Fixture::new();
    let copy = commands(1.0, false, 0);
    let files = [graph(&dir, "stage.dxnn", &copy, 0), graph(&dir, "bound.dxnn", &copy, 0)];
    let mut s = SessionPlan::open(&files)
        .unwrap()
        .with_arena(Arena { bytes: 2 * PAGE, ..Default::default() })
        .load(Submission::Fast, 0)
        .unwrap();
    let stage = ArenaCall { graph: 0, input: PAGE, row: None };
    let stage_binding = ArenaBinding { input_bytes: Some(copy.len() as u32), ..Default::default() };
    let run = ArenaCall { graph: 1, input: 0, row: None };
    let binding = ArenaBinding { cmds: Some(PAGE), ..Default::default() };
    let mut out = row(0.0);
    for scale in [2.0, 3.0].into_iter().cycle().take(16) {
        s.arena_call_bound(stage, stage_binding, Some(&commands(scale, false, 0)), None).unwrap();
        s.arena_call_bound(run, binding, Some(&row(1.5)), Some(&mut out)).unwrap();
        assert_eq!(out, row(scale * 1.5));
    }
    s.arena_call_bound(stage, stage_binding, Some(&commands(3.0, true, 0)), None).unwrap();
    let e = s.arena_call_bound(run, binding, None, Some(&mut out)).unwrap_err();
    assert!(e.message.contains("bound.dxnn") && e.message.contains("command 0, word 10"), "{e}");
}

#[test]
fn malformed_commands_and_unknown_logical_outputs_report_the_graph() {
    register();
    let dir = Fixture::new();
    for (name, records, field) in [
        ("refused.dxnn", commands(2.0, true, 0), "command 0, word 10"),
        ("unwritten.dxnn", commands(2.0, false, 4), "OUTPUT tensor"),
    ] {
        let path = graph(&dir, name, &records, 256);
        let mut session = Session::new(&[path], Submission::Fast, 0).unwrap();
        let e = session.run_f32(0, &[1.5; 64], &mut [0.0; 64]).unwrap_err();
        assert!(e.message.contains(name) && e.message.contains(field), "{e}");
    }
}
