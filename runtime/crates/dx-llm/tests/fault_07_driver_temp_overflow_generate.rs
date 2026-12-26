// SPDX-License-Identifier: Apache-2.0
//! `dx_llm::driver::run_prompt` / `run_multimodal_prompt` must
//! reject non-finite or negative temperatures. Both generation paths check context limits.

use dx_llm::driver::{Options, generate, run_prompt};
use dx_llm::sample::Mt19937_64;
use dx_llm::{Engine, Residency, Result, Timing};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dx-llm-fault07-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct MockEngine {
    logits: Vec<f32>,
    forward_calls: usize,
}

impl MockEngine {
    fn new() -> Self {
        Self { logits: vec![0.0; 8], forward_calls: 0 }
    }
}

impl Engine for MockEngine {
    fn context(&self) -> usize {
        16
    }

    fn vocab(&self) -> usize {
        self.logits.len()
    }

    fn stop(&self, _token: u32) -> bool {
        false
    }

    fn output(&self) -> &[f32] {
        &self.logits
    }

    fn residency(&self) -> Residency {
        Residency::default()
    }

    fn kv_bytes(&self) -> u64 {
        0
    }

    fn head_shards(&self) -> usize {
        0
    }

    fn head_batched(&self) -> bool {
        false
    }

    fn forward(&mut self, _token: i64, _position: i64, predict: bool, _timing: &mut Timing) -> Result<()> {
        self.forward_calls += 1;
        if predict {
            self.logits[0] = 10.0;
        }
        Ok(())
    }

    fn forward_greedy(&mut self, _token: i64, _position: i64, _timing: &mut Timing) -> Result<usize> {
        self.forward_calls += 1;
        Ok(1)
    }
}

#[test]
fn run_prompt_rejects_invalid_temperatures_before_running() {
    let dir = TempDir::new("temp");
    let ids = dir.0.join("prompt.ids");
    fs::write(&ids, "1 2\n").unwrap();

    for temperature in [f32::NAN, -1.0, f32::INFINITY, f32::NEG_INFINITY] {
        let mut engine = MockEngine::new();
        let options = Options {
            output: dir.0.clone(),
            max_new: 2,
            temperature,
            trace: false,
            continuation_only: false,
            fixed_length: false,
            prefill: false,
            reference: None,
            profiler: None,
        };
        let res = run_prompt(&mut engine, &options, &ids, &mut Mt19937_64::new(1));
        assert!(res.is_err(), "temperature {temperature:?} must be rejected");
        assert_eq!(engine.forward_calls, 0, "engine must not run for invalid temperature {temperature:?}");
    }
}

#[test]
fn run_prompt_rejects_max_new_overflow_before_running() {
    let dir = TempDir::new("overflow");
    let ids = dir.0.join("prompt.ids");
    fs::write(&ids, "1 2\n").unwrap();

    let mut engine = MockEngine::new();
    let options = Options {
        output: dir.0.clone(),
        max_new: usize::MAX,
        temperature: 0.0,
        trace: false,
        continuation_only: false,
        fixed_length: false,
        prefill: false,
        reference: None,
        profiler: None,
    };
    let res = run_prompt(&mut engine, &options, &ids, &mut Mt19937_64::new(1));
    assert!(res.is_err(), "prompt.len() + (usize::MAX - 1) must return Err, not overflow");
    assert_eq!(engine.forward_calls, 0);
}

#[test]
fn generate_rejects_max_new_overflow_before_running() {
    let mut engine = MockEngine::new();
    let res = generate(&mut engine, &[1, 2], usize::MAX, 0.0, true, &mut Mt19937_64::new(1));
    assert!(res.is_err(), "generate must reject overflowing max_new cleanly");
    assert_eq!(engine.forward_calls, 0);
}

#[test]
fn generate_keeps_greedy_host_logits_available() {
    let mut engine = MockEngine::new();
    let out = generate(&mut engine, &[1, 2], 2, 0.0, false, &mut Mt19937_64::new(1)).unwrap();
    assert_eq!(out, vec![0, 0]);
    assert_eq!(engine.output()[0], 10.0);
}
