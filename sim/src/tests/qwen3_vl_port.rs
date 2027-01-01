// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{SIMULATED, register};
use dx_llm::resident::qwen3_vl_full::{ModelManifest, Qwen3VlModel, StepResult};
use dx_llm::resident::qwen3_vl_vision::{IMAGE_TOKEN, Qwen3VlVision};
use dx_rt::Session;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const GUARD: u8 = 0x27;
const VISION_START: usize = 151652;
const VISION_END: usize = 151653;

fn path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

fn manifest() -> ModelManifest {
    ModelManifest::load(&path("DEVICE_QWEN3VL_FULL_KIT")).unwrap()
}

fn held_out_prefix() -> Vec<usize> {
    std::fs::read_to_string(path("DEVICE_QWEN3VL_PORT_PLAN"))
        .unwrap()
        .lines()
        .take(8)
        .map(|line| line.split_once(' ').unwrap().0.parse().unwrap())
        .collect()
}

fn append_bytes(raw: &mut Vec<u8>, model: &Qwen3VlModel, session: &mut Session, step: StepResult) {
    let winner = u32::try_from(step.predicted_token.unwrap()).unwrap();
    raw.extend(winner.to_le_bytes());
    raw.extend(model.read_hidden_bytes(session).unwrap());
}

fn packet(raw: &[u8], name: &str) {
    let destination = path("DEVICE_QWEN3VL_PORT_ORACLE").join(name);
    if SIMULATED && std::env::var_os("DEVICE_QWEN3VL_WRITE_ORACLE").is_some() {
        std::fs::write(&destination, raw).unwrap();
    } else {
        let expected = std::fs::read(&destination).unwrap();
        assert_eq!(raw.len(), expected.len(), "packet size differs");
        assert_eq!(raw.iter().zip(&expected).position(|(a, b)| a != b), None, "first differing byte in {name}");
    }
    println!("byte-check {name} bytes={}", raw.len());
}

#[test]
#[ignore = "requires the calibrated text kit and its held-out byte oracle"]
fn qwen3_vl_port_text_bytes() {
    register();
    let (mut model, mut session) = manifest().load_session(Some(GUARD), true, 0).unwrap();
    let ids = held_out_prefix();
    assert_eq!(ids.len(), 8);
    let mut raw = Vec::new();
    for (pos, id) in ids.into_iter().enumerate() {
        let step = model.step(&mut session, id, pos, true).unwrap();
        append_bytes(&mut raw, &model, &mut session, step);
    }
    model.check_guards(&mut session, GUARD).unwrap();
    packet(&raw, "text.bin");
}

fn compare_vision_fp32(raw: &[u8], vision_dir: &Path) {
    let reference = std::fs::read(vision_dir.join("image.features.fp32")).unwrap();
    assert_eq!(raw.len(), reference.len());
    let floats = |row: &[u8]| {
        row.chunks_exact(4).map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap()))).collect::<Vec<_>>()
    };
    let grid_bytes = reference.len() / 4;
    for (grid, (observed, reference)) in
        raw.chunks_exact(grid_bytes).zip(reference.chunks_exact(grid_bytes)).enumerate()
    {
        let observed = floats(observed);
        let reference = floats(reference);
        let (mut dot, mut a2, mut b2, mut sq) = (0.0, 0.0, 0.0, 0.0);
        for (&a, b) in observed.iter().zip(reference) {
            assert!(a.is_finite() && b.is_finite());
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
            sq += (a - b) * (a - b);
        }
        let cosine = dot / (a2 * b2).sqrt();
        let relative_l2 = (sq / b2).sqrt();
        println!("vision-fp32 grid={grid} rows={} cosine={cosine:.7} rel_l2={relative_l2:.7}", grid_bytes / 8192);
        assert!(cosine >= 0.9, "vision grid {grid} differs substantially from FP32");
    }
}

fn vision_prompt(vision_dir: &Path) -> Vec<(usize, bool)> {
    match std::fs::read_to_string(vision_dir.join("image.plan")) {
        Ok(plan) => plan
            .lines()
            .map(|line| {
                let (id, score) = line.split_once(' ').unwrap();
                assert!(matches!(score, "0" | "1"));
                (id.parse().unwrap(), score == "1")
            })
            .collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            vec![(VISION_START, false), (IMAGE_TOKEN, true), (VISION_END, false), (held_out_prefix()[0], true)]
        }
        Err(e) => panic!("read image.plan: {e}"),
    }
}

#[test]
#[ignore = "requires the text and vision kits, opens no device"]
fn qwen3_vl_port_vision_memory() {
    let manifest = manifest();
    let ledger = Qwen3VlVision::memory(&manifest, &path("DEVICE_QWEN3VL_VISION_KIT")).unwrap();
    println!(
        "multimodal-capacity={} total={} graphs={} arena={} kv={}",
        manifest.config.capacity,
        ledger.total_device_bytes,
        ledger.graph_and_session_bytes,
        ledger.arena_bytes,
        ledger.kv_slab_bytes
    );
}

#[test]
#[ignore = "requires the text and vision kits and their vision byte oracle"]
fn qwen3_vl_port_vision_encode_bytes() {
    register();
    run_vision_check(false, |_, _| {});
}

#[test]
#[ignore = "requires the text and vision kits and their multimodal byte oracle"]
fn qwen3_vl_port_vision_bytes() {
    register();
    run_vision_check(true, |_, _| {});
}

pub(super) fn run_vision_check(with_text: bool, mut observe: impl FnMut(usize, usize)) {
    let vision_dir = path("DEVICE_QWEN3VL_VISION_KIT");
    let manifest = manifest();
    let checkpoint = SIMULATED.then(|| std::env::var_os("DEVICE_QWEN3VL_CHECKPOINT_IN")).flatten();
    let (mut vision, mut model, mut session) = if let Some(dir) = &checkpoint {
        Qwen3VlVision::load_diagnostic(&manifest, &vision_dir, Some(GUARD), 24, Path::new(dir))
    } else {
        Qwen3VlVision::load(&manifest, &vision_dir, Some(GUARD), 0)
    }
    .unwrap();
    println!("multimodal-device-bytes {}", model.memory().total_device_bytes);
    if checkpoint.is_none() {
        let rgb = std::fs::read(vision_dir.join("image.rgb")).unwrap();
        let start = Instant::now();
        let stats = vision.encode(&mut session, &rgb).unwrap();
        Measurements { firmware_us: stats.firmware_us, calls: stats.calls }.print(
            "vision",
            vision.image_tokens(),
            start.elapsed(),
        );
    }
    let features = vision.read_features(&mut session).unwrap();
    if SIMULATED {
        compare_vision_fp32(&features, &vision_dir);
    }
    let frame = vision.image_tokens() > 1;
    if frame && (!with_text || (SIMULATED && std::env::var_os("DEVICE_QWEN3VL_WRITE_ORACLE").is_some())) {
        packet(&features, "features.bin");
    }
    if with_text {
        let raw = if frame { Vec::new() } else { features };
        check_vision_text(&vision_dir, &vision, &mut model, &mut session, raw, &mut observe);
    }
    model.check_guards(&mut session, GUARD).unwrap();
}

fn check_vision_text(
    dir: &Path,
    vision: &Qwen3VlVision,
    model: &mut Qwen3VlModel,
    session: &mut Session,
    mut raw: Vec<u8>,
    mut observe: impl FnMut(usize, usize),
) {
    let mut pos = 0;
    for (id, predict) in vision_prompt(dir) {
        let step = if id == IMAGE_TOKEN {
            let step = vision.step_image(model, session, pos, predict).unwrap();
            pos += vision.image_tokens() - 1;
            step
        } else {
            model.step(session, id, pos, predict).unwrap()
        };
        if let Some(winner) = step.predicted_token {
            observe(pos, winner);
            append_bytes(&mut raw, model, session, step);
        }
        pos += 1;
    }
    packet(&raw, "vision.bin");
}

fn diagnostic_load(dir: &Path, block: usize) -> (Qwen3VlVision, Qwen3VlModel, Session) {
    let manifest = manifest();
    let start = Instant::now();
    let result = if block == 0 {
        Qwen3VlVision::load(&manifest, dir, Some(GUARD), 0)
    } else {
        Qwen3VlVision::load_diagnostic(&manifest, dir, Some(GUARD), block, &path("DEVICE_QWEN3VL_CHECKPOINT_IN"))
    };
    let loaded = result.unwrap();
    println!("load wall_ms={:.3}", start.elapsed().as_secs_f64() * 1000.0);
    loaded
}

#[test]
#[ignore = "requires a camera kit and a checkpoint directory per device hold"]
fn qwen3_vl_port_vision_segment() {
    register();
    let dir = path("DEVICE_QWEN3VL_VISION_KIT");
    let first: usize = std::env::var("DEVICE_QWEN3VL_FIRST_BLOCK").unwrap().parse().unwrap();
    let end: usize = std::env::var("DEVICE_QWEN3VL_END_BLOCK").unwrap().parse().unwrap();
    let rgb = (first == 0).then(|| std::fs::read(dir.join("image.rgb")).unwrap());
    let (mut vision, model, mut session) = if std::env::var_os("DEVICE_QWEN3VL_ENCODER_ONLY").is_some() {
        let start = Instant::now();
        let from = (first != 0).then(|| path("DEVICE_QWEN3VL_CHECKPOINT_IN"));
        let (v, s) = Qwen3VlVision::load_encoder(&dir, GUARD, end, from.as_deref().map(|dir| (first, dir))).unwrap();
        println!("load wall_ms={:.3} arena={}", start.elapsed().as_secs_f64() * 1000., s.arena_bytes());
        (v, None, s)
    } else {
        let (v, m, s) = diagnostic_load(&dir, first);
        (v, Some(m), s)
    };
    let start = Instant::now();
    let stats = vision.encode_through(&mut session, end, rgb.as_deref()).unwrap();
    println!("vision blocks={first}..{end}");
    Measurements { firmware_us: stats.firmware_us, calls: stats.calls }.print("vision", end - first, start.elapsed());
    vision.save_diagnostic(&mut session, &path("DEVICE_QWEN3VL_CHECKPOINT_OUT")).unwrap();
    if let Some(model) = model {
        model.check_guards(&mut session, GUARD).unwrap();
    } else {
        vision.check_encoder_guards(&mut session, GUARD).unwrap();
    }
}

#[test]
#[ignore = "requires a v4 camera kit"]
fn qwen3_vl_port_encoder_reuse() {
    register();
    let dir = path("DEVICE_QWEN3VL_VISION_KIT");
    let rgb = std::fs::read(dir.join("image.rgb")).unwrap();
    let (mut vision, mut session) = Qwen3VlVision::load_encoder(&dir, GUARD, 24, None).unwrap();
    assert!(vision.read_features(&mut session).is_err());
    let mut first = None;
    for _ in 0..2 {
        let start = Instant::now();
        let stats = vision.encode(&mut session, &rgb).unwrap();
        Measurements { firmware_us: stats.firmware_us, calls: stats.calls }.print("vision", 24, start.elapsed());
        let bytes = vision.read_features(&mut session).unwrap();
        vision.check_encoder_guards(&mut session, GUARD).unwrap();
        if std::env::var_os("DEVICE_QWEN3VL_PORT_ORACLE").is_some() {
            packet(&bytes, "features.bin");
        }
        if let Some(ref expected) = first {
            assert!(&bytes == expected, "features changed when reusing the arena");
            println!("resident feature match bytes={}", bytes.len());
        } else {
            first = Some(bytes);
        }
    }
}

#[test]
#[ignore = "requires the final vision checkpoint and multimodal byte oracles"]
fn qwen3_vl_port_vision_checkpoint_bytes() {
    register();
    let dir = path("DEVICE_QWEN3VL_VISION_KIT");
    let (vision, mut model, mut session) = diagnostic_load(&dir, 24);
    let features = vision.read_features(&mut session).unwrap();
    if SIMULATED {
        compare_vision_fp32(&features, &dir);
    }
    packet(&features, "features.bin");
    check_vision_text(&dir, &vision, &mut model, &mut session, Vec::new(), |_, _| {});
    model.check_guards(&mut session, GUARD).unwrap();
}

#[test]
#[ignore = "requires the final vision grids and a text kit"]
fn qwen3_vl_port_vision_greedy() {
    register();
    let dir = path("DEVICE_QWEN3VL_VISION_KIT");
    let (vision, mut model, mut session) = diagnostic_load(&dir, 24);
    let mut pos = 0;
    let mut scores = Vec::new();
    let mut last = None;
    for (id, predict) in vision_prompt(&dir) {
        let step = if id == IMAGE_TOKEN {
            let step = vision.step_image(&mut model, &mut session, pos, predict).unwrap();
            pos += vision.image_tokens() - 1;
            step
        } else {
            model.step(&mut session, id, pos, predict).unwrap()
        };
        last = step.predicted_token;
        if let Some(id) = last {
            scores.push((pos, id));
        }
        pos += 1;
    }
    let mut ids = vec![last.expect("prompt must score the last position")];
    for slot in pos..model.config().limit.min(pos + 7) {
        let step = model.step(&mut session, *ids.last().unwrap(), slot, true).unwrap();
        ids.push(step.predicted_token.unwrap());
    }
    println!("scored={scores:?} greedy={ids:?}");
    model.check_guards(&mut session, GUARD).unwrap();
}

#[test]
#[ignore = "requires the final vision checkpoint and camera timing plan"]
fn qwen3_vl_port_vision_checkpoint_speed() {
    register();
    let dir = path("DEVICE_QWEN3VL_VISION_KIT");
    let (vision, mut model, mut session) = diagnostic_load(&dir, 24);
    let prefill = vision_prompt(&dir).into_iter().map(|(id, _)| id).collect::<Vec<_>>();
    time_decode(&mut model, &mut session, Some(&vision), &prefill);
}

#[derive(Default)]
struct Measurements {
    firmware_us: u64,
    calls: usize,
}

impl Measurements {
    fn add(&mut self, step: StepResult) {
        self.firmware_us += step.firmware_us;
        self.calls += step.calls;
    }

    fn print(&self, phase: &str, items: usize, wall: Duration) {
        let wall_ms = wall.as_secs_f64() * 1000.0;
        let rate = items as f64 / wall.as_secs_f64();
        println!(
            "{phase} items={items} wall_ms={wall_ms:.3} items_per_s={rate:.3} firmware_us={} calls={}",
            self.firmware_us, self.calls
        );
    }
}

fn time_decode(model: &mut Qwen3VlModel, session: &mut Session, vision: Option<&Qwen3VlVision>, ids: &[usize]) {
    let prefill_slots = ids.len() + vision.map_or(0, |vision| vision.image_tokens() - 1);
    assert!(prefill_slots < model.config().limit, "need at least one free decode slot");
    let decode_slots = (model.config().limit - prefill_slots).min(8);
    let start = Instant::now();
    let mut sample = Measurements::default();
    let mut winner = None;
    let mut pos = 0;
    for (index, &id) in ids.iter().enumerate() {
        let prediction = index + 1 == ids.len();
        let step = if id == IMAGE_TOKEN {
            let vision = vision.unwrap();
            let step = vision.step_image(model, session, pos, prediction).unwrap();
            pos += vision.image_tokens() - 1;
            step
        } else {
            model.step(session, id, pos, prediction).unwrap()
        };
        sample.add(step);
        winner = step.predicted_token;
        pos += 1;
    }
    sample.print("prefill", pos, start.elapsed());
    let start = Instant::now();
    let mut sample = Measurements::default();
    for pos in pos..pos + decode_slots {
        let step = model.step(session, winner.unwrap(), pos, true).unwrap();
        sample.add(step);
        winner = step.predicted_token;
    }
    let wall = start.elapsed();
    sample.print("decode", decode_slots, wall);
}

#[test]
#[ignore = "requires the calibrated card kit and timing plan"]
fn qwen3_vl_port_text_speed() {
    register();
    let ids = held_out_prefix();
    assert_eq!(ids.len(), 8);
    let manifest = manifest();
    let start = Instant::now();
    let (mut model, mut session) = manifest.load_session(None, false, 0).unwrap();
    println!("load wall_ms={:.3}", start.elapsed().as_secs_f64() * 1000.0);
    model.step(&mut session, ids[0], 0, true).unwrap();
    model.reset(&mut session).unwrap();
    time_decode(&mut model, &mut session, None, &ids);
}

#[test]
#[ignore = "requires the multimodal card kit and timing plan"]
fn qwen3_vl_port_vision_speed() {
    register();
    let vision_dir = path("DEVICE_QWEN3VL_VISION_KIT");
    let rgb = std::fs::read(vision_dir.join("image.rgb")).unwrap();
    let manifest = manifest();
    let start = Instant::now();
    let (mut vision, mut model, mut session) = Qwen3VlVision::load(&manifest, &vision_dir, None, 0).unwrap();
    println!("load wall_ms={:.3}", start.elapsed().as_secs_f64() * 1000.0);
    let start = Instant::now();
    let timing = vision.encode(&mut session, &rgb).unwrap();
    Measurements { firmware_us: timing.firmware_us, calls: timing.calls }.print("vision", 1, start.elapsed());
    let mut prefill = vision_prompt(&vision_dir).into_iter().map(|(id, _)| id).collect::<Vec<_>>();
    if vision.image_tokens() == 1 {
        prefill.truncate(3);
        prefill.extend(held_out_prefix());
    }
    time_decode(&mut model, &mut session, Some(&vision), &prefill);
}

#[test]
#[ignore = "requires the calibrated text kit, sampling overlay and FP32 oracle"]
fn qwen3_vl_port_sample_bytes() {
    register();
    let (mut model, mut session) =
        manifest().load_sampled_session(&path("DEVICE_QWEN3VL_SAMPLE"), Some(GUARD), 0).unwrap();
    println!("device_bytes={} prediction_calls={}", model.memory().total_device_bytes, model.calls_per_token(true));
    let plan = std::fs::read_to_string(path("DEVICE_QWEN3VL_PORT_PLAN")).unwrap();
    let ids: Vec<usize> = plan.lines().take(9).map(|line| line.split_once(' ').unwrap().0.parse().unwrap()).collect();
    assert_eq!(ids.len(), 9);
    let mut raw = Vec::new();
    for (pos, &id) in ids.iter().enumerate() {
        let step = model.step(&mut session, id, pos, true).unwrap();
        assert_eq!(step.calls, model.calls_per_token(true));
        append_bytes(&mut raw, &model, &mut session, step);
    }
    assert!(model.step(&mut session, ids[0], 9, true).is_err());
    assert_eq!(model.next(), 9);
    let step = model.step(&mut session, ids[0], 9, false).unwrap();
    assert_eq!(step.calls, model.calls_per_token(false));
    model.check_guards(&mut session, GUARD).unwrap();
    model.reset(&mut session).unwrap();
    let first = model.step(&mut session, ids[0], 0, true).unwrap();
    let mut replay = Vec::new();
    append_bytes(&mut replay, &model, &mut session, first);
    assert!(raw.starts_with(&replay));
    let reference = std::fs::read(path("DEVICE_QWEN3VL_PORT_ORACLE").join("sample.bin")).unwrap();
    assert_eq!(reference.len(), raw.len());
    assert_eq!(raw.iter().zip(reference).position(|(a, b)| *a != b), None, "first differing sample byte");
    println!("byte-check sample.bin bytes={}", raw.len());
}

#[test]
#[ignore = "requires the calibrated text kit and sampling overlay"]
fn qwen3_vl_port_sample_speed() {
    register();
    let ids = held_out_prefix();
    assert_eq!(ids.len(), 8);
    let manifest = manifest();
    let start = Instant::now();
    let (mut model, mut session) = manifest.load_sampled_session(&path("DEVICE_QWEN3VL_SAMPLE"), None, 0).unwrap();
    println!("load wall_ms={:.3}", start.elapsed().as_secs_f64() * 1000.0);
    model.step(&mut session, ids[0], 0, true).unwrap();
    model.reset(&mut session).unwrap();
    time_decode(&mut model, &mut session, None, &ids);
}
