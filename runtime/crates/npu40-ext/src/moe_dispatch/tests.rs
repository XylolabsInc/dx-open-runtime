// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use npu40_ioctl::{
    CoreLockGrant, CoreSelection, DriverInfo, FastInfo, HardwareTelemetry, IoctlError,
    LockCoreMode, MockComputeHook, MockDevice, MockMemorySpace, ProcessInfo,
};
use npu40_n40::RelocPatch;
use npu40_rt::core_seq_to_imem_addr;
use serde_json::{Value, json};

use super::*;
use crate::archive::{FEATURE_VARIANT_IO_V1, FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL};
use crate::pack_llm::tests::edit_patches::{Fault, broken};
use crate::pack_llm::tests::{
    SYNTH_SLOT_DMA_OFFSET, SyntheticMoeStreamFault, W6_FIXTURE_N40, synthetic_gemm_params,
    synthetic_global8_expert_rows, synthetic_global8_gemm, synthetic_global8_gemm_chain,
    synthetic_global8_gemm_chain_custom, synthetic_global8_gemm_chain_with_stream_fault,
    synthetic_global8_gemm_with_stream_fault, synthetic_global8_gemm_writing_slot, w6_fixture,
    weight_reading_gemm_hook,
};
use crate::pack_llm::{
    PackLlmOptions, PackLlmRunner, TEST_MOCK_DEVICE, mock_prefill, pack_batched_arena_requirements,
    record_placement,
};
use crate::pack_minicpm5::tests::synthetic_moe_pack;
use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};
use crate::schema::ArchFamily;

fn assert_uncertain_slab_upload_keeps_memory(per: usize, completed_bytes: u64) {
    let mock = Arc::new(MockDevice::with_strict_dma());
    let dev: Arc<dyn Npu40Device> = mock.clone();
    let mut alloc = BankAllocator::new(1);
    mock.fail_dma_stop_after(usize::from(completed_bytes != 0));
    let error = place_slab(
        &dev,
        &mut alloc,
        0,
        2,
        per,
        &vec![1; 2 * per],
        "expert_weights",
    )
    .err()
    .expect("expert slab upload should fail");
    assert!(
        matches!(&error, ExtRuntimeError::Ioctl(e) if e.dma_uncertain()),
        "{error}"
    );
    let message = error.to_string();
    assert!(message.contains("expert_weights"), "{message}");
    assert!(message.contains("errno 5"), "{message}");
    let failed_at = NPU40_DRAM_BASE + completed_bytes;
    assert!(
        message.contains(&format!("0x{failed_at:010x}")),
        "{message}"
    );
    let stats = mock.stats();
    assert_eq!(stats.dma_inflight, 1);
    assert_eq!(stats.dma_bytes_written, completed_bytes);
    assert_eq!(stats.dma_host_releases, u64::from(completed_bytes != 0));
    assert_eq!(stats.ddr_alloc_count, 1);
    assert_eq!(stats.ddr_free_count, 0);
    assert_eq!(mock.active_ddr_allocations(), 1);
}

#[test]
fn weight_upload_keeps_aligned_expert_slab_after_first_chunk() {
    const CHUNK: usize = 32 * 1024 * 1024;
    assert_uncertain_slab_upload_keeps_memory(CHUNK / 2 + 64, CHUNK as u64);
}

#[test]
fn weight_upload_keeps_padded_expert_slab_when_stop_fails() {
    assert_uncertain_slab_upload_keeps_memory(65, 0);
}

fn router(bias: Option<Vec<f32>>, scale: f32, normalize: bool) -> MoeRouter {
    // Rows chosen so x = (1, 2) scores experts 0..4 with 1, 2, 3 and -1.
    let weight = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.0];
    let dims = MoeDims {
        hidden: 2,
        num_experts: 4,
        top_k: 2,
        inter: 1,
        shared_inter: 1,
    };
    MoeRouter::new("router", weight, bias, dims, scale, normalize).unwrap()
}

fn route(r: &MoeRouter, x: &[f32]) -> Vec<(usize, f32)> {
    let mut out = vec![(9, 9.0)];
    r.route_into(x, &mut out);
    out
}

#[test]
fn router_selects_by_biased_score_and_weights_by_sigmoid() {
    let x = [1.0f32, 2.0];
    let (s0, s1, s2) = (sigmoid_f32(1.0), sigmoid_f32(2.0), sigmoid_f32(3.0));

    let top = route(&router(None, 1.0, false), &x);
    assert_eq!(top, [(2, s2), (1, s1)]);

    // The bias moves expert 0 to the front; its weight stays the plain sigmoid.
    let bias = Some(vec![5.0, 0.0, 0.0, 0.0]);
    let top = route(&router(bias.clone(), 1.0, false), &x);
    assert_eq!(top, [(0, s0), (2, s2)]);

    let top = route(&router(bias, 2.5, true), &x);
    assert_eq!(top[0], (0, s0 / (s0 + s2) * 2.5));
    assert_eq!(top[1], (2, s2 / (s0 + s2) * 2.5));
}

#[test]
fn softmax_router_weights_the_selected_experts_by_their_biased_logits() {
    let mut r = router(Some(vec![2.5, 0.0, 0.0, 0.0]), 1.0, true);
    r.scoring = RouterScoring::BiasedTopKSoftmax;
    // The biased logits are 3.5, 2, 3 and -1.
    let top = route(&r, &[1.0, 2.0]);
    let w = 1.0 / (1.0 + (-0.5f32).exp());
    assert_eq!([top[0].0, top[1].0], [0usize, 2usize]);
    assert!(
        (top[0].1 - w).abs() < 1e-6 && (top[1].1 - (1.0 - w)).abs() < 1e-6,
        "{top:?}"
    );
}

#[test]
fn clamped_glu_follows_its_formula() {
    let gate = [-9.0f32, -1.5, 0.0, 0.3, 6.9, 7.0, 7.5, 80.0, 2.0];
    let up = [3.0f32, -80.0, 1.0, -7.5, 0.25, -0.5, 9.0, 1.0, -1.0];
    let mut got = [0.0f32; 9];
    let mut buf: Vec<f32> = gate.iter().chain(&up).copied().collect();
    MoeActivation::ClampedGlu.apply(&mut buf, &mut got);
    for ((&g, &u), &y) in gate.iter().zip(&up).zip(&got) {
        let g = f64::from(g).min(7.0);
        let want = g / (1.0 + (-1.702 * g).exp()) * (f64::from(u).clamp(-7.0, 7.0) + 1.0);
        assert!(
            (f64::from(y) - want).abs() < 1e-5,
            "{g} {u}: {y}, want {want}"
        );
    }
}

#[test]
fn router_gives_ties_to_the_lower_expert() {
    let top = route(&router(None, 1.0, false), &[0.0, 0.0]);
    assert_eq!(top, [(0, 0.5), (1, 0.5)]);
}

#[test]
fn router_threads_1_and_4_match_bit_exact() {
    let dims = MoeDims {
        hidden: 256,
        num_experts: 32,
        top_k: 8,
        inter: 1,
        shared_inter: 1,
    };
    let weight: Vec<f32> = (0..dims.num_experts * dims.hidden)
        .map(|i| (((i.wrapping_mul(31) + 7) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let x: Vec<f32> = (0..dims.hidden)
        .map(|i| (((i.wrapping_mul(17) + 3) % 53) as f32 - 26.0) * 0.05)
        .collect();
    for scoring in [
        RouterScoring::SigmoidWithBiasTopK,
        RouterScoring::SoftmaxTopK,
        RouterScoring::BiasedTopKSoftmax,
    ] {
        let bias = matches!(
            scoring,
            RouterScoring::SigmoidWithBiasTopK | RouterScoring::BiasedTopKSoftmax
        )
        .then(|| {
            (0..dims.num_experts)
                .map(|i| (i as f32) * 0.01 - 0.1)
                .collect()
        });
        let r = MoeRouter::with_scoring("router", weight.clone(), bias, dims, 1.0, true, scoring)
            .unwrap();
        let mut out1 = Vec::new();
        let mut out4 = Vec::new();
        r.route_into_with_threads(&x, &mut out1, 1);
        r.route_into_with_threads(&x, &mut out4, 4);
        assert_eq!(out1.len(), out4.len());
        for (&(id1, w1), &(id4, w4)) in out1.iter().zip(&out4) {
            assert_eq!(id1, id4);
            assert_eq!(w1.to_bits(), w4.to_bits());
        }
    }
}

#[test]
fn router_refuses_bad_dimensions() {
    let dims = MoeDims {
        hidden: 2,
        num_experts: 4,
        top_k: 5,
        inter: 1,
        shared_inter: 1,
    };
    let new = |w: usize, bias: Option<Vec<f32>>, dims, scale| {
        MoeRouter::new("router", vec![0.0; w], bias, dims, scale, true).is_err()
    };
    assert!(new(8, None, dims, 1.0), "top-k past the expert count");
    let dims = MoeDims { top_k: 2, ..dims };
    assert!(!new(8, None, dims, 1.0));
    assert!(new(7, None, dims, 1.0), "short weight");
    assert!(new(8, Some(vec![0.0; 3]), dims, 1.0), "short bias");
    assert!(new(8, None, dims, f32::NAN), "NaN scale");
}

const K: usize = 128;
const N: usize = 512;
type SyntheticGemm = fn(usize, usize, &[u8], &[u8], f32) -> Vec<u8>;

/// A bank of 5 experts in two groups, `[4, 0, 2]` and `[3, 1]`, each with its own template.
fn two_group_bank() -> (Value, Vec<SynthEntry>) {
    mixed_bank("", K, N, [8, 8], synthetic_global8_gemm)
}

fn mixed_bank(
    prefix: &str,
    k: usize,
    n: usize,
    widths: [u8; 2],
    gemm: SyntheticGemm,
) -> (Value, Vec<SynthEntry>) {
    mixed_bank_with_template(prefix, k, n, widths, gemm)
}

fn mixed_bank_with_template(
    prefix: &str,
    k: usize,
    n: usize,
    widths: [u8; 2],
    mut gemm: impl FnMut(usize, usize, &[u8], &[u8], f32) -> Vec<u8>,
) -> (Value, Vec<SynthEntry>) {
    let mut entries = Vec::new();
    let mut groups = Vec::new();
    for (g, (ids, bits)) in [vec![4usize, 0, 2], vec![3, 1]]
        .into_iter()
        .zip(widths)
        .enumerate()
    {
        let weight_bytes = k * n * usize::from(bits) / 8;
        let bank_bytes = weight_bytes / 4;
        let weights = |e| {
            (0..weight_bytes)
                .map(|i| ((i * 7 + e * 31 + i / 97 * (e + 3)) % 251) as u8)
                .collect::<Vec<_>>()
        };
        let name = |s: &str| format!("{prefix}g{g}_{s}");
        // The shift differs between experts: the parameters matter too.
        let prm = |e: usize| synthetic_gemm_params(n, 30 + (e % 2) as u8);
        let tmpl = gemm(k, n, &weights(ids[0]), &prm(ids[0]), 0.002);
        entries.push(SynthEntry::n40(name("tmpl.n40"), tmpl));
        for b in 0..4 {
            let slab = ids
                .iter()
                .flat_map(|&e| weights(e)[b * bank_bytes..(b + 1) * bank_bytes].to_vec())
                .collect();
            entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
        }
        let slab = ids.iter().flat_map(|&e| prm(e)).collect();
        entries.push(SynthEntry::raw_bytes(name("prm"), slab));
        let scales: Vec<f32> = ids
            .iter()
            .flat_map(|&e| (0..n).map(move |i| 0.001 * (1 + e + i % 5) as f32))
            .collect();
        entries.push(SynthEntry::tensor(
            name("scales"),
            vec![scales.len() as u64],
            &scales,
        ));
        let norms: Vec<f32> = ids.iter().map(|&e| 2000.0 + e as f32).collect();
        entries.push(SynthEntry::tensor(
            name("l2"),
            vec![norms.len() as u64],
            &norms,
        ));
        groups.push(json!({
            "bits": bits,
            "template_n40": name("tmpl.n40"),
            "expert_ids": ids,
            "weg_entries": (0..4).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
            "weg_per_expert_bytes": vec![bank_bytes; 4],
            "prm_entry": name("prm"),
            "prm_per_expert_bytes": n / 64 * 512,
            "out_scales_entry": name("scales"),
            "out_scales_per_expert": n,
            "max_w_l2_entry": name("l2"),
        }));
    }
    (json!({"k": k, "n": n, "groups": groups}), entries)
}

fn write_pack(entries: &[SynthEntry]) -> TempPack {
    write_synthetic_pack_full(
        ArchFamily::MiniCpm5MoE,
        json!({}),
        false,
        None,
        entries,
        &[
            FEATURE_A16_S8S8_V1,
            FEATURE_BATCHED_GEMM_V1,
            FEATURE_W6_PLANES_V1,
        ],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    )
}

fn plan(reader: &N40PackArchive, meta: &Value, dims: (usize, usize), e: usize) -> Result<BankPlan> {
    let meta = serde_json::from_value(meta.clone()).unwrap();
    BankPlan::read(reader, "bank", meta, dims, e, true)
}

thread_local! {
    static OMIT_SLOT_EDIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PROGRAM_LIMIT: std::cell::Cell<Option<Option<u64>>> =
        const { std::cell::Cell::new(None) };
    static FORCED_MOE_CHAIN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static GROUP_IO: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(super) fn forced_group_io() -> Option<bool> {
    GROUP_IO.with(std::cell::Cell::get)
}

pub(crate) fn with_group_io<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            GROUP_IO.with(|c| c.set(self.0));
        }
    }
    let _guard = Reset(GROUP_IO.with(|c| c.replace(Some(enabled))));
    f()
}

pub(super) fn forced_moe_chain() -> Option<bool> {
    FORCED_MOE_CHAIN.with(std::cell::Cell::get)
}

pub(crate) fn with_moe_chain<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCED_MOE_CHAIN.with(|c| c.set(self.0));
        }
    }
    let prev = FORCED_MOE_CHAIN.with(|c| c.replace(Some(enabled)));
    let _guard = Reset(prev);
    f()
}

pub(super) fn forced_program_limit() -> Option<Option<u64>> {
    PROGRAM_LIMIT.with(std::cell::Cell::get)
}

/// Run `f` as if `NPU40_MOE_PROGRAM_MIB` allowed `limit` bytes (`None`: unset).
pub(crate) fn with_program_limit<R>(limit: Option<u64>, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<Option<u64>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            PROGRAM_LIMIT.with(|c| c.set(self.0));
        }
    }
    let _guard = Reset(PROGRAM_LIMIT.with(|c| c.replace(Some(limit))));
    f()
}

pub(super) fn omit_slot_edit_if_requested(edits: &mut ProgramEdits) {
    if OMIT_SLOT_EDIT.with(|omit| omit.replace(false)) {
        let width = edits.offsets.len();
        edits.offsets.pop().unwrap();
        edits.values = edits
            .values
            .chunks_exact(width)
            .flat_map(|row| row[..width - 1].iter().copied())
            .collect();
    }
}

#[test]
fn missing_slot_table_entry_refuses_load() {
    let (meta, entries) = two_group_bank();
    let pack = write_pack(&entries);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let dev: Arc<dyn Npu40Device> = Arc::new(MockDevice::new());
    let mut alloc = BankAllocator::new(4);
    let io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
    let bank = plan(&reader, &meta, (K, N), 5).unwrap();
    OMIT_SLOT_EDIT.with(|omit| omit.set(true));
    let err = MoeExpertBank::load(
        &reader,
        bank,
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
        true,
    )
    .err()
    .expect("a missing byte must refuse the load")
    .to_string();
    assert!(
        err.contains("cached instruction image differs from full relocation"),
        "{err}"
    );
}

/// Run every expert of `bank` on `x`.
fn run_all(
    bank: &mut MoeExpertBank,
    x: &[f32],
    n: usize,
    dev: Option<&Arc<dyn Npu40Device>>,
    mut io: Option<&mut SharedIoArena>,
) -> Vec<Vec<f32>> {
    (0..bank.expert_map.len())
        .map(|e| {
            let mut y = vec![f32::NAN; n];
            bank.dispatch_expert(e, x, dev, io.as_deref_mut(), 1000, &mut y, &mut 0, None)
                .unwrap();
            y
        })
        .collect()
}

/// Every expert runs with its own weights, parameters, scales and guard: the mock computes from
/// the memory the relocated streams point at, and must give the CPU simulator's result, with and
/// without completion polling.
#[test]
fn relocated_streams_reach_each_experts_own_slabs() {
    let (meta, entries) = two_group_bank();
    let pack = write_pack(&entries);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let x: Vec<f32> = (0..K)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03)
        .collect();

    let mut sim = MoeExpertBank::load(
        &reader,
        plan(&reader, &meta, (K, N), 5).unwrap(),
        &PackBackend::CpuSim,
        None,
        &mut BankAllocator::new(4),
        None,
        true,
    )
    .unwrap();
    let want = run_all(&mut sim, &x, N, None, None);
    for a in 0..5 {
        for b in 0..a {
            assert_ne!(want[a], want[b], "experts {a} and {b} must differ");
        }
    }

    for (poll, use_blob_uploads) in [(false, false), (true, false), (false, true)] {
        let mock = Arc::new(MockDevice::new());
        mock.set_exec_model(std::time::Duration::from_micros(200), true);
        mock.set_compute_hook(weight_reading_gemm_hook());
        let dev: Arc<dyn Npu40Device> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        if use_blob_uploads {
            assert!(alloc.reserve_expert_program(BankAllocator::EXPERT_PROGRAM_HOST_BUDGET));
        }
        let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, true, true).unwrap();
        io.set_done_poll(poll);
        let mut bank = MoeExpertBank::load(
            &reader,
            plan(&reader, &meta, (K, N), 5).unwrap(),
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        // Weights in banks 0 to 3, one stride apart.
        let (group, slot) = bank.expert_map[2];
        assert_eq!((group, slot), (0, 2));
        let ExpertStore::Device(store) = &bank.groups[0].store else {
            panic!("device store");
        };
        assert_eq!(store.program.is_none(), use_blob_uploads);
        let slabs = &store.slabs;
        let (first, third) = (slabs.weg_addrs(0), slabs.weg_addrs(2));
        for b in 0..4 {
            let (first, third) = (first[b].unwrap(), third[b].unwrap());
            assert_eq!((first - NPU40_DRAM_BASE) / BANK_STRIDE, b as u64);
            assert_eq!(third - first, 2 * (K * N / 4) as u64);
        }

        for round in 0..3 {
            let got = run_all(&mut bank, &x, N, Some(&dev), Some(&mut io));
            assert_eq!(got, want, "poll {poll}, round {round}");
        }
        // One span estimate per group, however many experts ran.
        assert_eq!(io.done_poll_waves(), if poll { 2 } else { 0 });
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }
}

#[derive(Debug, PartialEq, Eq)]
enum SlotEvent {
    Write {
        addr: u64,
        bytes: Vec<u8>,
        pinned: bool,
    },
    Dispatch(u32),
}

#[derive(Default)]
pub(crate) struct SlotAudit {
    pub(crate) device: MockDevice,
    events: Arc<Mutex<Vec<SlotEvent>>>,
    no_fast_info: bool,
    fail_fast_info: bool,
    fail_pin: AtomicBool,
    pin_failures: AtomicUsize,
    pin_addrs: Mutex<Vec<u64>>,
    refuse_unpin: Mutex<Vec<u64>>,
    fail_alloc: AtomicBool,
    fail_upload: AtomicBool,
    fail_wait: AtomicBool,
}

impl SlotAudit {
    pub(crate) fn without_fast_info() -> Self {
        Self {
            device: MockDevice::with_strict_dma(),
            no_fast_info: true,
            ..Self::default()
        }
    }

    pub(crate) fn with_failing_fast_info() -> Self {
        Self {
            device: MockDevice::with_strict_dma(),
            fail_fast_info: true,
            ..Self::default()
        }
    }

    fn log_write(&self, addr: u64, bytes: &[u8], pinned: bool) {
        self.events.lock().unwrap().push(SlotEvent::Write {
            addr,
            bytes: bytes.to_vec(),
            pinned,
        });
    }
}

impl Npu40Device for SlotAudit {
    fn backend_name(&self) -> &'static str {
        self.device.backend_name()
    }
    fn driver_info(&self) -> npu40_ioctl::Result<DriverInfo> {
        self.device.driver_info()
    }
    fn fast_info(&self) -> npu40_ioctl::Result<Option<FastInfo>> {
        if self.fail_fast_info {
            Err(std::io::Error::other("injected fast_info failure").into())
        } else if self.no_fast_info {
            Ok(None)
        } else {
            self.device.fast_info()
        }
    }
    fn telemetry(&self) -> npu40_ioctl::Result<HardwareTelemetry> {
        self.device.telemetry()
    }
    fn alloc_ddr(&self, bytes: u64, align: u8, fixed: Option<u64>) -> npu40_ioctl::Result<u64> {
        if self.fail_alloc.load(Ordering::Relaxed) {
            return Err(IoctlError::OutOfMemory { requested: bytes });
        }
        let addr = self.device.alloc_ddr(bytes, align, fixed)?;
        if bytes == 65_536 {
            // The driver can reuse DDR. Exercise nonzero bytes in every gap in a slot.
            self.dma_write(addr, &vec![0xa5; bytes as usize])?;
        }
        Ok(addr)
    }
    fn free_ddr(&self, addr: u64) -> npu40_ioctl::Result<()> {
        self.device.free_ddr(addr)
    }
    fn dma_write(&self, addr: u64, src: &[u8]) -> npu40_ioctl::Result<()> {
        self.device.dma_write(addr, src)?;
        self.log_write(addr, src, false);
        Ok(())
    }
    fn dma_read(&self, addr: u64, dst: &mut [u8]) -> npu40_ioctl::Result<()> {
        self.device.dma_read(addr, dst)
    }
    fn dma_pin(&self, ptr: u64, len: u64, dir: DmaDirection) -> npu40_ioctl::Result<()> {
        if self.fail_pin.load(Ordering::Relaxed) {
            assert_eq!(dir, DmaDirection::ToDevice);
            self.pin_failures.fetch_add(1, Ordering::Relaxed);
            return Err(IoctlError::InvalidArgument(
                "injected slot image pin failure".into(),
            ));
        }
        self.device.dma_pin(ptr, len, dir)?;
        self.pin_addrs.lock().unwrap().push(ptr);
        Ok(())
    }
    fn dma_unpin(&self, ptr: u64, len: u64, dir: DmaDirection) -> npu40_ioctl::Result<()> {
        if self.refuse_unpin.lock().unwrap().contains(&ptr) {
            return Err(IoctlError::InvalidArgument(
                "injected slot image unpin failure".into(),
            ));
        }
        self.device.dma_unpin(ptr, len, dir)
    }
    fn dma_host_release(&self, ptr: u64, len: usize) {
        self.device.dma_host_release(ptr, len);
    }
    fn dma_write_pinned(
        &self,
        addr: u64,
        ptr: u64,
        offset: u32,
        src: &[u8],
    ) -> npu40_ioctl::Result<()> {
        self.device.dma_write_pinned(addr, ptr, offset, src)?;
        self.log_write(addr, src, true);
        if self.fail_upload.swap(false, Ordering::Relaxed) {
            return Err(IoctlError::InvalidArgument(
                "injected slot DMA failure".into(),
            ));
        }
        Ok(())
    }
    fn dma_read_pinned(
        &self,
        addr: u64,
        ptr: u64,
        offset: u32,
        dst: &mut [u8],
    ) -> npu40_ioctl::Result<()> {
        self.device.dma_read_pinned(addr, ptr, offset, dst)
    }
    fn lock_cores(
        &self,
        cores: CoreSelection,
        mode: LockCoreMode,
    ) -> npu40_ioctl::Result<CoreLockGrant> {
        self.device.lock_cores(cores, mode)
    }
    fn unlock_cores(&self, cores: CoreSelection) -> npu40_ioctl::Result<()> {
        self.device.unlock_cores(cores)
    }
    fn post_infer(&self, cores: CoreSelection) -> npu40_ioctl::Result<()> {
        self.device.post_infer(cores)
    }
    fn post_infer_cq(&self, cores: CoreSelection, cq: u32) -> npu40_ioctl::Result<()> {
        self.device.post_infer_cq(cores, cq)
    }
    fn wait_done(&self, cores: CoreSelection, timeout_ms: u64) -> npu40_ioctl::Result<()> {
        if self.fail_wait.swap(false, Ordering::Relaxed) {
            return Err(IoctlError::Timeout { timeout_ms });
        }
        self.device.wait_done(cores, timeout_ms)
    }
    fn read_done_toggle(&self) -> npu40_ioctl::Result<Option<u32>> {
        self.device.read_done_toggle()
    }
    fn process_snapshots(&self) -> npu40_ioctl::Result<Vec<ProcessInfo>> {
        self.device.process_snapshots()
    }
    fn reg_write32(&self, addr: u64, value: u32) -> npu40_ioctl::Result<()> {
        self.device.reg_write32(addr, value)?;
        self.log_write(addr, &value.to_le_bytes(), false);
        Ok(())
    }
}

#[test]
fn pack_shutdown_unpins_expert_slot_images_and_returns_the_first_error() {
    let pack = synthetic_moe_pack();
    for failed_images in 0..=2 {
        let audit = Arc::new(SlotAudit {
            device: MockDevice::with_strict_dma(),
            ..SlotAudit::default()
        });
        TEST_MOCK_DEVICE.with(|device| *device.borrow_mut() = Some(audit.clone()));
        let runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        );
        TEST_MOCK_DEVICE.with(|device| *device.borrow_mut() = None);
        let mut runner = runner.unwrap();
        {
            let pins = audit.pin_addrs.lock().unwrap();
            // The fixture loads the arena first, then one slot image for each projection.
            assert!(pins.len() > 2);
            let images = &pins[pins.len() - 2..];
            audit
                .refuse_unpin
                .lock()
                .unwrap()
                .extend_from_slice(&images[..failed_images]);
        }
        let result = runner.shutdown();
        if failed_images == 0 {
            result.unwrap();
        } else {
            let err = result.unwrap_err().to_string();
            assert!(err.contains("layer_01_moe_gate_up_g0_tmpl.n40"), "{err}");
            assert!(err.contains("injected slot image unpin failure"), "{err}");
        }
        let stats = audit.device.stats();
        assert_eq!(
            stats.dma_pin_count - stats.dma_unpin_count,
            failed_images as u64
        );
        audit.refuse_unpin.lock().unwrap().clear();
        runner.shutdown().unwrap();
        let stats = audit.device.stats();
        assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
    }
}

fn mixed_layer_pack(arch: ArchFamily, writable_slot: bool) -> (TempPack, MoeDims) {
    mixed_layer_pack_with_rows(arch, writable_slot, false)
}

fn mixed_layer_pack_with_rows(
    arch: ArchFamily,
    writable_slot: bool,
    batched: bool,
) -> (TempPack, MoeDims) {
    let swiglu = arch == ArchFamily::MiniCpm5MoE;
    let dims = MoeDims {
        hidden: N,
        num_experts: 5,
        top_k: 2,
        inter: N,
        shared_inter: if swiglu { N } else { 0 },
    };
    let up_n = if swiglu { 2 * N } else { N };
    let gemm = if batched {
        synthetic_global8_expert_rows
    } else if writable_slot {
        synthetic_global8_gemm_writing_slot
    } else {
        synthetic_global8_gemm
    };
    let (up, mut entries) = mixed_bank("layer_00_moe_up_", N, up_n, [4, 8], gemm);
    let (down, down_entries) = mixed_bank("layer_00_moe_down_", N, N, [2, 4], gemm);
    entries.extend(down_entries);
    if swiglu {
        for (name, n) in [("shared_gate_up_proj", up_n), ("shared_down_proj", N)] {
            entries.push(SynthEntry::n40(
                format!("layer_00_{name}.n40"),
                synthetic_global8_gemm(N, n, &vec![0; N * n], &synthetic_gemm_params(n, 30), 0.002),
            ));
        }
    }
    entries.extend([
        SynthEntry::tensor(
            "layer_00_moe_router_w",
            vec![5, N as u64],
            &vec![0.0; 5 * N],
        ),
        SynthEntry::config_json(
            "layer_00_moe_meta.json",
            &json!({
                "version": 1,
                "num_experts": dims.num_experts,
                "top_k": dims.top_k,
                "moe_intermediate_size": dims.inter,
                "shared_intermediate_size": dims.shared_inter,
                "routed_scaling_factor": 1.0,
                "norm_topk_prob": true,
                "scoring": "sigmoid_with_bias_top_k",
                "activation": {"kind": if swiglu { "swiglu" } else { "relu2" }},
                "up_bank": up,
                "down_bank": down,
            }),
        ),
    ]);
    let mut features = vec![FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1];
    if batched {
        features.push(FEATURE_VARIANT_IO_V1);
    }
    let pack = write_synthetic_pack_full(
        arch,
        json!({}),
        false,
        None,
        &entries,
        &features,
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    );
    (pack, dims)
}

#[test]
fn dma_fault_moe_slot_padding_read() {
    let (pack, dims) = mixed_layer_pack(ArchFamily::NemotronH, false);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    for (uncertain, panic) in [(false, false), (true, false), (true, true)] {
        let plan = MoeLayerPlan::read_relu2(&reader, 0, dims, &mut BTreeSet::new()).unwrap();
        let group = plan.up.groups.into_iter().next().unwrap();
        let name = group.tmpl.name.clone();
        assert!(group.tmpl.inst_blobs.windows(2).any(|pair| {
            pair[0].slot_offset + (pair[0].raw.len() as u64) < pair[1].slot_offset
        }));
        let slab_jobs = group.meta.weg_entries.iter().flatten().count() + 1;
        let mock = Arc::new(MockDevice::with_strict_dma());
        let dev: Arc<dyn Npu40Device> = mock.clone();
        let mut alloc = BankAllocator::new(4);
        let io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
        let before = mock.stats();
        if panic {
            mock.panic_dma_after(slab_jobs);
        } else if uncertain {
            mock.fail_dma_stop_after(slab_jobs);
        } else {
            mock.timeout_dma_after(slab_jobs);
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            MoeExpertGroup::load(
                &reader,
                group,
                &PackBackend::Mock,
                Some(&dev),
                &mut alloc,
                Some(&io),
                None,
            )
        }));
        if panic {
            let payload = result.err().expect("DMA panic should propagate");
            assert_eq!(
                payload.downcast_ref::<&str>().copied(),
                Some("mock panic with DMA in flight")
            );
        } else {
            let err = result
                .unwrap()
                .err()
                .expect("slot padding read should fail");
            assert!(matches!(&err, ExtRuntimeError::Ioctl(e) if e.dma_uncertain() == uncertain));
            let message = err.to_string();
            assert!(
                message.contains(&name)
                    && message.contains("reading DDR slot padding")
                    && message.contains("DMA_TRANSACTION"),
                "{message}"
            );
        }
        drop(io);
        let stats = mock.stats();
        assert_eq!(stats.dma_writes - before.dma_writes, slab_jobs as u64);
        assert_eq!(stats.dma_reads, before.dma_reads);
        assert_eq!(stats.dma_inflight, usize::from(uncertain));
        assert_eq!(
            mock.ddr_free_attempts(),
            if uncertain { 0 } else { stats.ddr_alloc_count }
        );
        assert_eq!(stats.ddr_free_count, mock.ddr_free_attempts());
        if uncertain {
            assert_eq!(
                stats.dma_host_releases - before.dma_host_releases,
                slab_jobs as u64
            );
        } else {
            assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
        }
    }
}

fn device_experts(group: &MoeExpertGroup) -> &DeviceExperts {
    let ExpertStore::Device(store) = &group.store else {
        panic!("device expert store")
    };
    store
}

/// The one-row program of `expert`, relocated for the group's instruction slot.
fn reference_writes(
    group: &MoeExpertGroup,
    expert: usize,
    io_phy: (u64, u64),
) -> Vec<(u64, Vec<u8>)> {
    let base = device_experts(group).slabs.inst_addr();
    program_writes(group, expert, base, io_phy)
}

/// The one-row program of `expert`, relocated for instructions at `base`.
fn program_writes(
    group: &MoeExpertGroup,
    expert: usize,
    base: u64,
    io_phy: (u64, u64),
) -> Vec<(u64, Vec<u8>)> {
    let slabs = &device_experts(group).slabs;
    template_writes(&group.tmpl, slabs, expert, base, io_phy)
}

/// The instruction blobs and bootstraps of `tmpl` for `expert`, fully relocated for instructions
/// at `base`.
fn template_writes(
    tmpl: &ExpertTemplate,
    slabs: &ExpertSlabs,
    expert: usize,
    base: u64,
    io_phy: (u64, u64),
) -> Vec<(u64, Vec<u8>)> {
    let redirects = slabs.redirects(tmpl, expert, base, io_phy);
    let no_windows = [None; NPU40_MAX_DDR_BANKS];
    let relocate = |raw: &[u8], reloc: &Option<RelocGroup>| {
        let mut bytes = raw.to_vec();
        if let Some(reloc) = reloc {
            apply_reloc_redirected(&mut bytes, reloc, &no_windows, &redirects).unwrap();
        }
        bytes
    };
    tmpl.inst_blobs
        .iter()
        .map(|b| (base + b.slot_offset, relocate(&b.raw, &b.reloc)))
        .chain(tmpl.boot_blobs.iter().map(|b| {
            (
                core_seq_to_imem_addr(b.core_seq).unwrap(),
                relocate(&b.raw, &b.reloc),
            )
        }))
        .collect()
}

fn staged_program_matches(mem: &MockMemorySpace, images: &[(u64, Vec<u8>)]) -> bool {
    // Check the bootstraps first. They identify the slot whose streams follow them.
    images.iter().rev().all(|(addr, expected)| {
        let mut actual = vec![0; expected.len()];
        mem.read(*addr, &mut actual);
        actual == *expected
    })
}

/// The expert whose one-row program a group with a single frame holds.
fn one_row_resident(group: &MoeExpertGroup) -> Option<usize> {
    match device_experts(group).frames.holders() {
        [holder] => holder.map(|program| match program {
            ResidentProgram::Fixed(slot) => slot,
            ResidentProgram::Pool(_) => panic!("streamed expert"),
        }),
        frames => panic!("{} frames", frames.len()),
    }
}

/// See [`one_row_resident`]. Load the model with [`with_program_limit`] 0.
pub(crate) fn decode_residents(layer: &MoeLayerDispatch) -> Vec<Option<usize>> {
    layer
        .up_bank
        .groups
        .iter()
        .chain(&layer.down_bank.groups)
        .map(one_row_resident)
        .collect()
}

struct ComputingExpert {
    images: Vec<(u64, Vec<u8>)>,
    relocations: Vec<Option<RelocGroup>>,
    regions: Vec<(u64, u64, u64)>,
    out_compiled: u64,
    stream_count: usize,
    sim: Arc<CpuSimLinear>,
    k_dev: usize,
    n: usize,
    batch: Option<ExpertBatch>,
    name: String,
}

pub(crate) fn computing_experts(
    layer: &MoeLayerDispatch,
    mock: &MockDevice,
    io: (u64, u64),
    trace: Arc<Mutex<Vec<String>>>,
) -> MockComputeHook {
    let mut programs = Vec::new();
    for bank in [&layer.up_bank, &layer.down_bank] {
        for (eid, &(group, slot)) in bank.expert_map.iter().enumerate() {
            let group = &bank.groups[group];
            let tmpl = &group.tmpl;
            assert!(tmpl.in_is_16 && tmpl.out_is_16);
            let store = device_experts(group);
            let slabs = &store.slabs;
            let read = |addr, len| {
                let mut bytes = vec![0; len as usize];
                mock.dma_read(addr, &mut bytes).unwrap();
                bytes
            };
            let weights: Vec<_> = slabs
                .weg_addrs(slot)
                .into_iter()
                .zip(slabs.weg_strides)
                .flat_map(|(addr, stride)| addr.map(|addr| read(addr, stride)).unwrap_or_default())
                .collect();
            let params = read(slabs.prm_addr(slot), slabs.prm_stride);
            let sim = Arc::new(
                CpuSimLinear::from_raw_weg_prm(&weights, &params, tmpl.n, tmpl.k, true, tmpl.w6)
                    .unwrap(),
            );
            let frame = store.frames.of(ResidentProgram::Fixed(slot));
            let place = store
                .frames
                .place(slabs.inst.as_ref(), &store.batched, frame);
            let base = place.map_or(0, |(ddr, at)| ddr.phy_addr() + at);
            let fallback = store
                .frames
                .batch_index(frame)
                .map(|_| (tmpl, slabs.inst_addr()));
            let variants = group.batched.iter().zip(&store.batched);
            let variants = variants.filter_map(|(tmpl, program)| {
                let inst = program.as_ref()?.inst.as_ref()?;
                Some((tmpl.as_deref()?, inst.phy_addr()))
            });
            for (tmpl, base) in std::iter::once((tmpl, base))
                .chain(fallback)
                .chain(variants)
            {
                let images = template_writes(tmpl, slabs, slot, base, io);
                let regions = if tmpl.batch.is_some() {
                    let mut regions = tmpl.dma_regions(&slabs.weg_strides.map(|x| x as usize));
                    let redirects = slabs.redirects(tmpl, slot, base, io);
                    for (base, addr, _) in &mut regions {
                        *addr = redirects.iter().find(|p| p.0 == *base).unwrap().1;
                    }
                    regions
                } else {
                    vec![]
                };
                programs.push(ComputingExpert {
                    images,
                    relocations: tmpl
                        .inst_blobs
                        .iter()
                        .map(|b| b.reloc.clone())
                        .chain(tmpl.boot_blobs.iter().map(|b| b.reloc.clone()))
                        .collect(),
                    regions,
                    out_compiled: tmpl.out_compiled,
                    stream_count: tmpl.inst_blobs.len(),
                    sim: sim.clone(),
                    k_dev: tmpl.k * if tmpl.w6 { 2 } else { 1 },
                    n: tmpl.n,
                    batch: tmpl.batch,
                    name: format!(
                        "{} expert {eid} {}",
                        tmpl.name,
                        if tmpl.w6 { "W6" } else { "regular" }
                    ),
                });
            }
        }
    }
    Arc::new(move |_, _, mem| {
        let program = programs
            .iter()
            .find(|p| staged_program_matches(mem, &p.images))
            .expect("no routed expert matched the staged bootstraps and streams");
        let rows = program.batch.map_or(1, |b| b.rows);
        let valid = mock_prefill::expert_rows();
        if program.batch.is_some() {
            for (i, ((addr, expected), reloc)) in
                program.images.iter().zip(&program.relocations).enumerate()
            {
                let mut raw = vec![0; expected.len()];
                mem.read(*addr, &mut raw);
                check_expert_dma_ranges(
                    &program.name,
                    &raw,
                    i >= program.stream_count,
                    true,
                    reloc.as_ref(),
                    &program.regions,
                    program.out_compiled,
                )
                .unwrap();
            }
        }
        mock_prefill::run_a16_program(
            &program.sim,
            mem,
            [io.0, io.1],
            (program.k_dev, program.n),
            (rows, valid, program.batch.map_or(0, |b| b.k_super_lim)),
        );
        trace
            .lock()
            .unwrap()
            .push(format!("{} M{rows} ({valid})", program.name));
    })
}

type GroupedMock = (
    MoeLayerDispatch,
    Arc<SlotAudit>,
    Arc<dyn Npu40Device>,
    SharedIoArena,
);

fn grouped_mock_layer(writable: bool, batched: bool) -> GroupedMock {
    grouped_mock_layer_with(writable, batched, 4, None, |device, alloc| {
        // Keep the original placement in bank 0 and force every new program slot to spill.
        let used = alloc.allocated_by_bank[0];
        device
            .alloc_ddr(BANK_STRIDE - used, 16, Some(NPU40_DRAM_BASE + used))
            .unwrap();
        Box::new(|placed, _, _| assert!(placed))
    })
}

type PlacementCheck = Box<dyn FnOnce(bool, &MockDevice, &BankAllocator)>;

/// `prepare` runs before the slots for several rows are placed, its result afterwards.
fn grouped_mock_layer_with(
    writable: bool,
    batched: bool,
    banks: usize,
    program_limit: Option<u64>,
    prepare: impl FnOnce(&MockDevice, &mut BankAllocator) -> PlacementCheck,
) -> GroupedMock {
    let (pack, mut dims) = mixed_layer_pack_with_rows(ArchFamily::NemotronH, writable, batched);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let plan = MoeLayerPlan::read_relu2(&reader, 0, dims, &mut BTreeSet::new()).unwrap();
    let audit = Arc::new(SlotAudit {
        device: MockDevice::with_strict_dma(),
        ..SlotAudit::default()
    });
    let dev: Arc<dyn Npu40Device> = audit.clone();
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
        .unwrap();
    let mut alloc = BankAllocator::new(banks);
    let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
    io.set_done_poll(false);
    let mut layer = MoeLayerDispatch::load(
        &reader,
        plan,
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
        true,
    )
    .unwrap();
    if batched {
        layer.use_row_batches(true);
        let check = prepare(&audit.device, &mut alloc);
        let placed = MoeLayerDispatch::place_row_batches(
            std::iter::once(&mut layer),
            Some(&dev),
            Some(&io),
            &mut alloc,
        )
        .unwrap();
        check(placed, &audit.device, &alloc);
    }
    if let Some(limit) = program_limit {
        let before = alloc.total_allocated;
        let groups = layer
            .up_bank
            .groups
            .iter_mut()
            .chain(&mut layer.down_bank.groups);
        let (_, _, bytes) =
            MoeLayerDispatch::share_out(groups, Some(limit), &dev, &mut alloc).unwrap();
        assert_eq!((alloc.total_allocated - before, bytes), (0, 0));
    }

    dims.top_k = 3;
    layer.dims = dims;
    let mut weights = vec![0.0; 5 * N];
    for (w, value) in weights
        .as_chunks_mut::<N>()
        .0
        .iter_mut()
        .zip([-4.0, 4.0, 2.0, -4.0, -1.0])
    {
        w[0] = value;
    }
    layer.router = MoeRouter::new(
        "grouped fixture",
        weights,
        Some(vec![0.25, 0.0, -0.25, 0.0, 0.5]),
        dims,
        3.0,
        true,
    )
    .unwrap();
    for group in &mut layer.up_bank.groups {
        group.max_w_l2.fill(1.0);
        group.out_scales.fill(1.0);
    }
    for (group, scale) in layer
        .down_bank
        .groups
        .iter_mut()
        .zip([2.0f32.powi(30), 1.0])
    {
        group.max_w_l2.fill(1.0);
        group.out_scales.fill(scale);
    }
    (layer, audit, dev, io)
}

fn run_grouped_prefill(
    layer: &mut MoeLayerDispatch,
    raw: &[f32],
    rotated: &[f32],
    dev: &Arc<dyn Npu40Device>,
    io: &mut SharedIoArena,
    scratch: &mut MoeScratch,
) -> Result<(Vec<f32>, MoePrefillStats)> {
    let mut dst = vec![f32::NAN; raw.len()];
    scratch.prefill_stats = MoePrefillStats::default();
    layer.forward_block::<false>(
        raw.len() / N,
        0,
        raw,
        rotated,
        1,
        &PackBackend::Mock,
        Some(dev),
        Some(io),
        1000,
        scratch,
        &mut dst,
        &mut 0,
        None,
        None,
    )?;
    Ok((dst, scratch.prefill_stats))
}

#[test]
fn grouped_prefill_preserves_fp32_router_order_and_slot_residency() {
    // Rank order is [4, 0, 1] for the first eight rows (1 beats 3 on a tie),
    // then [1, 4, 2]. A block runs the experts in the order of their IDs.
    let mut raw = vec![0.0; 9 * N];
    raw[8 * N] = 1.0;
    let rotated = vec![1.0; raw.len()];
    let token_order: Vec<_> = [4, 0, 1].repeat(8).into_iter().chain([1, 4, 2]).collect();
    let bucket_order: Vec<_> = [0; 8]
        .into_iter()
        .chain([1; 9])
        .chain([2])
        .chain([4; 9])
        .collect();
    let mut reference_bits = Vec::new();

    for (grouped, writable, cold, warm) in [
        (false, false, 38, 36),
        (true, false, 8, 6),
        (true, true, 0, 0),
    ] {
        let (mut layer, audit, dev, mut io) = grouped_mock_layer(writable, false);
        assert_eq!(
            route(&layer.router, &raw[..N]),
            [(4, 1.0), (0, 1.0), (1, 1.0)]
        );
        let io_pair = io.phys();
        let images = [&layer.up_bank, &layer.down_bank].map(|bank| {
            bank.expert_map
                .iter()
                .map(|&(g, e)| reference_writes(&bank.groups[g], e, io_pair))
                .collect::<Vec<_>>()
        });
        // A block runs both projections of a use in turn, a single token all its up projections
        // first.
        let (order, uses) = if grouped {
            (&bucket_order, 1)
        } else {
            (&token_order, 3)
        };
        let dispatches: Vec<_> = order
            .chunks_exact(uses)
            .flat_map(|eids| [0, 1].map(|bank| eids.iter().map(move |&eid| (bank, eid))))
            .flatten()
            .collect();
        let every_dispatch_uploads: u64 = dispatches
            .iter()
            .map(|&(bank, eid)| {
                images[bank][eid]
                    .iter()
                    .filter(|(addr, bytes)| *addr >= NPU40_DRAM_BASE && !bytes.is_empty())
                    .count() as u64
            })
            .sum();
        let pending = Arc::new(Mutex::new(VecDeque::<(usize, usize)>::new()));
        let queue = pending.clone();
        audit.device.set_compute_hook(Arc::new(move |_, _, mem| {
            let (bank, eid) = queue
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected dispatch");
            let program = &images[bank][eid];
            assert!(
                staged_program_matches(mem, program),
                "bank {bank}, expert {eid}"
            );
            if writable {
                mem.write(
                    program[0].0 + u64::from(SYNTH_SLOT_DMA_OFFSET),
                    &[0x5a; 128],
                );
            }
            // Up produces the same row for every expert. Down produces opposing large
            // terms for 4 and 0, plus a small positive term for 1 after dequantization.
            let mut out = vec![0; 2 * N];
            for tile in out.as_chunks_mut::<128>().0 {
                tile[64..].fill(if bank == 1 && eid == 0 { 255 } else { 1 });
            }
            mem.write(io_pair.1, &out);
        }));

        let mut sc = MoeScratch::new_relu2(layer.dims);
        let counters = io.counters();
        for uploads in [cold, warm] {
            let before = counters.totals();
            let mock_before = audit.device.stats();
            pending.lock().unwrap().extend(&dispatches);
            let dst = if grouped {
                let (dst, stats) =
                    run_grouped_prefill(&mut layer, &raw, &rotated, &dev, &mut io, &mut sc)
                        .unwrap();
                assert_eq!(
                    stats,
                    MoePrefillStats {
                        chunks: 1,
                        routed_rows: 27,
                        distinct_experts: 4,
                        batches_m4: 9,
                        batches_m8: 6,
                        calls_m1: 27,
                        rows_m1: 27,
                        ..MoePrefillStats::default()
                    }
                );
                dst
            } else {
                let mut dst = vec![0.; raw.len()];
                for ((raw, rotated), out) in raw
                    .as_chunks::<N>()
                    .0
                    .iter()
                    .zip(rotated.as_chunks::<N>().0)
                    .zip(dst.as_chunks_mut::<N>().0)
                {
                    layer
                        .forward_token::<false>(
                            raw,
                            rotated,
                            1,
                            &PackBackend::Mock,
                            Some(&dev),
                            Some(&mut io),
                            1000,
                            &mut sc,
                            out,
                            &mut 0,
                            None,
                        )
                        .unwrap();
                }
                dst
            };
            let bits: Vec<_> = dst.iter().map(|x| x.to_bits()).collect();
            if reference_bits.is_empty() {
                assert!(
                    dst[0] > 0.0,
                    "large terms must cancel before the small term is added"
                );
                reference_bits = bits;
            } else {
                assert_eq!(bits[0], reference_bits[0], "FP32 sum in router rank order");
                assert_eq!(bits, reference_bits);
            }
            assert!(pending.lock().unwrap().is_empty());
            let totals = counters.totals().since(before);
            assert_eq!(totals.dispatches, 54);
            assert_eq!(audit.device.stats().dma_reads - mock_before.dma_reads, 54);
            assert_eq!(
                totals.expert_slot_uploads,
                Some(if writable {
                    every_dispatch_uploads
                } else {
                    uploads
                })
            );
            for bank in [&layer.up_bank, &layer.down_bank] {
                for eid in [if grouped { 4 } else { 2 }, 1] {
                    let (group, slot) = bank.expert_map[eid];
                    assert_eq!(
                        one_row_resident(&bank.groups[group]),
                        (!writable).then_some(slot)
                    );
                }
            }
        }
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }
}

#[test]
fn grouped_prefill_stops_on_instruction_dma_and_wait_faults() {
    for (wait, expected_error) in [(false, "instruction DMA"), (true, "wait_done")] {
        let (mut layer, audit, dev, mut io) = grouped_mock_layer(false, false);
        io.set_done_poll(wait);
        audit.fail_upload.store(!wait, Ordering::Relaxed);
        audit.fail_wait.store(wait, Ordering::Relaxed);
        let mut sc = MoeScratch::new_relu2(layer.dims);
        let raw = vec![0.0; 2 * N];
        let rotated = vec![1.0; raw.len()];
        let error =
            run_grouped_prefill(&mut layer, &raw, &rotated, &dev, &mut io, &mut sc).unwrap_err();
        assert!(error.to_string().contains(expected_error), "{error}");
        assert_eq!(audit.device.stats().infer_count, u64::from(wait));
        for group in layer.up_bank.groups.iter().chain(&layer.down_bank.groups) {
            assert_eq!(one_row_resident(group), None);
        }
        audit.events.lock().unwrap().clear();
        let retry =
            run_grouped_prefill(&mut layer, &raw, &rotated, &dev, &mut io, &mut sc).unwrap_err();
        assert!(retry.to_string().contains("runner poisoned"), "{retry}");
        assert!(audit.events.lock().unwrap().is_empty());
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }
}

#[test]
fn routed_expert_widths_follow_prefill_policy() {
    let widths = |mut rows, supported| {
        let mut widths = Vec::new();
        while rows > 0 {
            let width = expert_batch_index(rows, supported).map_or(1, |i| BATCH_WIDTHS[i]);
            widths.push(width);
            rows -= width.min(rows);
        }
        widths
    };
    for (rows, want) in [
        (1, vec![1]),
        (2, vec![4]),
        (3, vec![4]),
        (4, vec![4]),
        (5, vec![8]),
        (6, vec![8]),
        (7, vec![8]),
        (8, vec![8]),
        (9, vec![8, 1]),
        (12, vec![8, 4]),
        (13, vec![8, 8]),
        (20, vec![8, 8, 4]),
    ] {
        assert_eq!(widths(rows, [true, true]), want, "{rows} rows");
    }
    assert_eq!(widths(7, [true, false]), [4, 4]);
    assert_eq!(widths(3, [false, true]), [8]);
    assert_eq!(widths(3, [false, false]), [1, 1, 1]);
}

// The address words of the output in all streams.
fn output_words(tmpl: &mut ExpertTemplate, edit: impl Fn(&mut [u8], &mut u64)) {
    let mut edited = 0;
    for blob in &mut tmpl.inst_blobs {
        for patch in blob.reloc.iter_mut().flat_map(|r| &mut r.patches) {
            if patch.base_addr == tmpl.out_compiled {
                for &word in &patch.offset_lists[0] {
                    let at = word as usize * 8;
                    edit(&mut blob.raw[at..at + 8], &mut patch.base_addr);
                    edited += 1;
                }
            }
        }
    }
    assert!(edited > 0);
}

#[test]
fn group_io_runs_the_selected_resident_before_a_miss_in_its_frame() {
    let (mut layer, _audit, dev, _io) = with_group_io(true, || grouped_mock_layer(false, false));
    let bank = &mut layer.down_bank;
    assert!(bank.lanes.enabled());
    assert_eq!(bank.lanes.offsets(0), bank.lanes.offsets(2));
    let ExpertStore::Device(store) = &mut bank.groups[0].store else {
        unreachable!()
    };
    // Slots 0 and 2 share a lane. All three slots use the only program frame.
    store.frames.fill(0, ResidentProgram::Fixed(2));
    let routed = [(4, 0.25), (0, 0.25), (2, 0.5)];
    let mut indices = Vec::new();
    let mut steps = Vec::new();
    plan_bank_steps(
        &routed,
        bank,
        false,
        None,
        &mut Vec::new(),
        &mut indices,
        &mut steps,
    );
    assert_eq!(indices, [2, 1, 0]);
    assert_eq!((steps[0].len, steps[1].len), (2, 1));
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

#[test]
fn group_io_rejects_a_store_to_the_next_lane_before_submit() {
    let (pack, dims) = mixed_layer_pack_with_rows(ArchFamily::NemotronH, false, true);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let mut plan = MoeLayerPlan::read_relu2(&reader, 0, dims, &mut BTreeSet::new()).unwrap();
    // Move a store past slot zero's output, still well inside the shared allocation.
    let t = &mut plan.down.groups[0].tmpl;
    let stride = t.out_bytes as u32;
    output_words(t, |word, _| {
        let (hi, addr) = npu40_n40::decode_wire_word(word.try_into().unwrap());
        word.copy_from_slice(&npu40_n40::encode_wire_word(hi, addr.wrapping_add(stride)));
    });
    let mock = Arc::new(MockDevice::with_strict_dma());
    let dev: Arc<dyn Npu40Device> = mock.clone();
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
        .unwrap();
    let mut alloc = BankAllocator::new(4);
    let io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
    let err = with_group_io(true, || {
        MoeLayerDispatch::load(
            &reader,
            plan,
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
    })
    .err()
    .expect("neighboring output accepted");
    assert!(err.to_string().contains("leaves output"), "{err}");

    let stats = mock.stats();
    assert_eq!((stats.infer_count, stats.cq_infer_count), (0, 0));
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

#[test]
fn row_batch_programs_store_only_into_their_output() {
    let (pack, dims) = mixed_layer_pack_with_rows(ArchFamily::NemotronH, false, true);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let meta: MoeLayerMeta<Relu2Metadata> =
        serde_json::from_slice(&reader.read_entry("layer_00_moe_meta.json").unwrap()).unwrap();
    let group = &meta.up_bank.groups[0];
    let template = || {
        let (_, [_, m8]) = ExpertTemplate::read(&reader, group, dims.hidden, dims.inter).unwrap();
        m8.unwrap()
    };
    let refusal = |edit: &dyn Fn(&mut ExpertTemplate)| {
        let mut tmpl = template();
        edit(&mut tmpl);
        tmpl.check_dma_ranges(&group.weg_per_expert_bytes)
            .err()
            .map(|e| e.to_string())
    };
    assert_eq!(refusal(&|_| {}), None);

    let weights = refusal(&|tmpl| {
        let (out, weg) = (tmpl.out_compiled, tmpl.weg_compiled[0].unwrap());
        output_words(tmpl, |word, base| {
            let (hi, addr) = npu40_n40::decode_wire_word(word.try_into().unwrap());
            let moved = addr.wrapping_add(weg.wrapping_sub(out) as u32);
            word.copy_from_slice(&npu40_n40::encode_wire_word(hi, moved));
            *base = weg;
        });
    });
    let weights = weights.expect("a store into the weights");
    assert!(weights.contains("outside its expert region"), "{weights}");

    let unknown = refusal(&|tmpl| {
        output_words(tmpl, |word, _| {
            let (hi, lo) = npu40_n40::decode_wire_word(word.try_into().unwrap());
            word.copy_from_slice(&npu40_n40::encode_wire_word(
                (hi & 0x00ff_ffff) | 0x7700_0000,
                lo,
            ));
        })
    });
    let unknown = unknown.expect("a store to an address that is not known");
    assert!(unknown.contains("unknown register"), "{unknown}");

    let short = refusal(&|tmpl| {
        let (addr, _) = extract_bootstrap_target_isa(&tmpl.boot_blobs[0].raw).unwrap();
        let mut blobs = tmpl.inst_blobs.iter_mut();
        let stream = blobs.find(|b| b.compiled_addr == addr).unwrap();
        stream.raw.truncate(stream.raw.len() - 8);
    });
    let short = short.expect("a load past the end of the uploaded stream");
    assert!(short.contains("outside its expert region"), "{short}");

    let mut tmpl = template();
    let boot = &mut tmpl.boot_blobs[0].raw;
    let (addr, _) = extract_bootstrap_target_isa(boot).unwrap();
    // The length of the load is in r4.
    let load = boot
        .as_chunks::<8>()
        .0
        .iter()
        .position(|w| npu40_n40::decode_wire_word(*w).0 >> 24 == 0x0c);
    let at = load.unwrap() * 8;
    let set_length = npu40_n40::encode_wire_word(0x2000_0004, 0x0002_0000);
    boot.splice(at..at, set_length);
    assert_eq!(extract_bootstrap_target_isa(boot), Some((addr, 0x2_0000)));
    let mut blobs = tmpl.inst_blobs.iter_mut();
    let stream = blobs.find(|b| b.compiled_addr == addr).unwrap();
    stream.raw.resize(0x2_0000, 0);
    let long = pad_to_bootstrap_loads("m8", &mut tmpl.inst_blobs, &tmpl.boot_blobs)
        .expect_err("a load over the completion doorbell")
        .to_string();
    assert!(long.contains("the core's memory"), "{long}");
}

#[test]
fn expert_bootstraps_stay_below_the_doorbell() {
    let (pack, dims) = mixed_layer_pack_with_rows(ArchFamily::NemotronH, false, true);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let meta: MoeLayerMeta<Relu2Metadata> =
        serde_json::from_slice(&reader.read_entry("layer_00_moe_meta.json").unwrap()).unwrap();
    let group = &meta.up_bank.groups[0];
    let read = || ExpertTemplate::read(&reader, group, dims.hidden, dims.inter).unwrap();
    let check = |t: &ExpertTemplate| t.prove_input_reuse(&[], t.out_compiled);

    // The whole bootstrap is written to the core, also what follows its program.
    let (_, [_, m8]) = read();
    let mut tmpl = m8.unwrap();
    for (len, fits) in [(MAX_STREAM_BYTES, true), (MAX_STREAM_BYTES + 8, false)] {
        tmpl.boot_blobs[0].raw.resize(len as usize, 0);
        let pad = pad_to_bootstrap_loads("m8", &mut tmpl.inst_blobs, &tmpl.boot_blobs);
        assert_eq!(pad.is_ok(), fits);
        let read = check_bootstrap_lengths("m8", &tmpl.boot_blobs);
        assert_eq!(read.is_ok(), fits);
        assert_eq!(check(&tmpl).is_ok(), fits);
    }

    // One-row programs aren't padded: here the load is longer than the stream.
    let (mut tmpl, _) = read();
    check(&tmpl).unwrap();
    for (lines, len, fits) in [(2, 0xffe0u32, true), (2, 0xfff0, false)] {
        let boot = &mut tmpl.boot_blobs[0].raw;
        let (addr, _) = extract_bootstrap_target_isa(boot).unwrap();
        // r4 is the length of a line, r5 the number of lines.
        let word = npu40_n40::encode_wire_word(0x2400_0105, (len << 16) | lines);
        boot[4 * 8..5 * 8].copy_from_slice(&word);
        let loaded = u64::from(len * lines);
        assert_eq!(extract_bootstrap_target_isa(boot), Some((addr, loaded)));
        assert_eq!(loaded <= MAX_STREAM_BYTES, fits);
        assert_eq!(check(&tmpl).is_ok(), fits, "{loaded} B");
        let read = check_bootstrap_lengths("m1", &tmpl.boot_blobs);
        assert_eq!(read.is_ok(), fits, "{loaded} B");
    }
}

#[test]
fn row_batch_stores_do_not_follow_the_weight_slot() {
    let (mut layer, _audit, dev, io) = grouped_mock_layer(false, true);
    let group = &mut layer.up_bank.groups[0];
    let reload = |group: &mut MoeExpertGroup| {
        let mut alloc = BankAllocator::new(4);
        let slots = [0, 1].map(|bank| alloc.alloc_in_bank(&dev, bank, 65_536).unwrap());
        group.load_batches(&mut slots.into_iter(), &dev, &io, &mut alloc)
    };
    reload(group).unwrap();

    // Compute the output address from the weight address of the expert. The sum is right where the
    // program was compiled and for the first expert, whose weights and output are moved equally.
    let tmpl = group.batched[1].as_deref_mut().unwrap();
    let (out, weg) = (tmpl.out_compiled, tmpl.weg_compiled[0].unwrap());
    let blob = tmpl
        .inst_blobs
        .iter_mut()
        .find(|b| {
            let mut patches = b.reloc.iter().flat_map(|r| &r.patches);
            patches.any(|p| p.base_addr == weg)
        })
        .unwrap();
    for patch in blob.reloc.iter_mut().flat_map(|r| &mut r.patches) {
        if patch.base_addr == out {
            assert_eq!(patch.offset_lists[0], [15]);
            patch.offset_lists[0].clear();
        } else if patch.base_addr == weg {
            patch.offset_lists[0].push(12);
        }
    }
    let words = blob.raw.as_chunks_mut::<8>().0;
    let (set_hi, set_lo) = npu40_n40::decode_wire_word(words[15]);
    assert_eq!(set_hi, 0x2000_0029, "r41 is the output address");
    let offset = set_lo.wrapping_sub(weg as u32);
    words[12] = npu40_n40::encode_wire_word(0x2000_0014, weg as u32);
    words[15] = npu40_n40::encode_wire_word(0x4800_0529, offset);
    tmpl.prove_input_reuse(&[], out).unwrap();
    let err = reload(group).unwrap_err().to_string();
    assert!(
        err.contains("expert slot 1") && err.contains("leaves output"),
        "{err}"
    );
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

#[test]
fn a_full_bank_keeps_one_row_expert_programs() {
    let (mut one_row, audit, dev, mut io) = grouped_mock_layer(false, false);
    let trace = |layer: &MoeLayerDispatch, audit: &SlotAudit, io: &SharedIoArena| {
        let hook = computing_experts(layer, &audit.device, io.phys(), Arc::default());
        audit.device.set_compute_hook(hook);
    };
    trace(&one_row, &audit, &io);
    let mut scratch = MoeScratch::new_relu2(one_row.dims);
    let raw = vec![0.0; 11 * N];
    let rotated: Vec<_> = (0..raw.len())
        .map(|i| ((i % 181) as f32 - 90.0) / 90.0)
        .collect();
    let (want, _) =
        run_grouped_prefill(&mut one_row, &raw, &rotated, &dev, &mut io, &mut scratch).unwrap();
    dev.unlock_cores(CoreSelection::all()).unwrap();

    // The card has free memory in other banks, but the model may use only bank 0, which has room
    // for three of the eight slots.
    let (mut layer, audit, dev, mut io) =
        grouped_mock_layer_with(false, true, 1, None, |device, alloc| {
            let used = alloc.allocated_by_bank[0];
            let kept = 3 * 65_536;
            device
                .alloc_ddr(
                    BANK_STRIDE - used - kept,
                    16,
                    Some(NPU40_DRAM_BASE + used + kept),
                )
                .unwrap();
            let before = (alloc.total_allocated, device.active_ddr_allocations());
            Box::new(move |placed, device, alloc| {
                assert!(!placed);
                let after = (alloc.total_allocated, device.active_ddr_allocations());
                assert_eq!(after, before, "all slots are released");
            })
        });
    for group in layer.up_bank.groups.iter().chain(&layer.down_bank.groups) {
        assert!(group.batched.iter().all(Option::is_none));
        assert!(device_experts(group).batched.iter().all(Option::is_none));
    }
    trace(&layer, &audit, &io);
    let (got, stats) =
        run_grouped_prefill(&mut layer, &raw, &rotated, &dev, &mut io, &mut scratch).unwrap();
    assert_eq!((stats.calls_m1, stats.calls_m4, stats.calls_m8), (33, 0, 0));
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

#[test]
#[ignore = "requires the compiler's synthetic real-shape expert probe source"]
fn real_shape_expert_templates_fit_the_planned_slots() {
    let dir =
        std::path::PathBuf::from(std::env::var_os("N40C_NEMOTRON_H_REPACK_TEST_PACKS").unwrap());
    let reader = N40PackArchive::open(dir.join("expert-probe-source.n40pack")).unwrap();
    let meta: MoeLayerMeta<Relu2Metadata> =
        serde_json::from_slice(&reader.read_entry("layer_00_moe_meta.json").unwrap()).unwrap();
    for bank in [meta.up_bank, meta.down_bank] {
        for group in bank.groups {
            let (_, programs) = ExpertTemplate::read(&reader, &group, bank.k, bank.n).unwrap();
            let expected = if group.bits == 6 { 131_072 } else { 65_536 };
            for program in programs {
                assert_eq!(
                    BankAllocator::aligned_span(program.unwrap().inst_bytes).unwrap(),
                    expected
                );
            }
        }
    }
}

#[test]
fn batched_experts_use_separate_slots_and_restore_m1_at_prompt_end() {
    let (mut layer, audit, dev, mut io) = grouped_mock_layer(false, true);
    let trace = Arc::new(Mutex::new(Vec::new()));
    audit
        .device
        .set_compute_hook(computing_experts(&layer, &audit.device, io.phys(), trace));
    let mut scratch = MoeScratch::new_relu2(layer.dims);
    let raw = vec![0.0; 11 * N];
    let rotated: Vec<_> = (0..raw.len())
        .map(|i| ((i % 181) as f32 - 90.0) / 90.0)
        .collect();
    let (mut m1, m1_audit, m1_dev, mut m1_io) = grouped_mock_layer(false, false);
    m1_audit.device.set_compute_hook(computing_experts(
        &m1,
        &m1_audit.device,
        m1_io.phys(),
        Arc::default(),
    ));
    let (reference, _) =
        run_grouped_prefill(&mut m1, &raw, &rotated, &m1_dev, &mut m1_io, &mut scratch).unwrap();
    assert!(reference.iter().any(|&x| x != 0.0 && x.is_finite()));
    let counters = io.counters();
    for (batch_uploads, restore_uploads) in [(12, 4), (8, 0)] {
        let before_prompt = counters.totals();
        let (output, stats) =
            run_grouped_prefill(&mut layer, &raw, &rotated, &dev, &mut io, &mut scratch).unwrap();
        assert!(
            output
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "padded output must not enter the routed sum"
        );
        assert_eq!((stats.calls_m1, stats.calls_m4, stats.calls_m8), (0, 3, 3));
        assert_eq!((stats.rows_m4, stats.rows_m8), (9, 24));
        let before_restore = counters.totals();
        assert_eq!(before_restore.since(before_prompt).dispatches, 12);
        assert_eq!(
            before_restore.since(before_prompt).expert_slot_uploads,
            Some(batch_uploads)
        );
        let before_reads = audit.device.stats().dma_reads;
        layer
            .restore_decode_programs(dev.as_ref(), &mut io, None)
            .unwrap();
        let restore = counters.totals().since(before_restore);
        assert_eq!(restore.expert_slot_uploads, Some(restore_uploads));
        assert_eq!(restore.dispatches, 0);
        assert_eq!(audit.device.stats().dma_reads, before_reads);
        for bank in [&layer.up_bank, &layer.down_bank] {
            // The last row uses 4, 0 and 1 in this order. The batches end with 4 and 1.
            for (last_row, last_batch) in [(0, 4), (1, 1)] {
                let (g, slot) = bank.expert_map[last_row];
                assert_eq!(one_row_resident(&bank.groups[g]), Some(slot));
                let (g, slot) = bank.expert_map[last_batch];
                let store = device_experts(&bank.groups[g]);
                for program in store.batched.iter().flatten() {
                    assert_eq!(program.resident, Some(slot));
                    assert!(
                        program.inst.as_ref().unwrap().phy_addr() >= NPU40_DRAM_BASE + BANK_STRIDE
                    );
                }
            }
        }
    }
    m1_dev.unlock_cores(CoreSelection::all()).unwrap();
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

fn lending_layer(limit: u64) -> GroupedMock {
    grouped_mock_layer_with(false, true, 4, Some(limit), |_, _| {
        Box::new(|placed, _, _| assert!(placed))
    })
}

impl MoeLayerDispatch {
    pub(crate) fn borrowed_frame_count(&self) -> usize {
        self.up_bank
            .groups
            .iter()
            .chain(&self.down_bank.groups)
            .map(|group| {
                let frames = &device_experts(group).frames;
                (0..BATCH_WIDTHS.len())
                    .map(|idx| frames.batch_frames(idx).len())
                    .sum::<usize>()
            })
            .sum()
    }
}

#[test]
fn borrowed_frames_fit_the_slots_keep_batch_programs_and_reduce_decode_uploads() {
    let (mut layer, audit, dev, mut io) = lending_layer(65_536);
    let mut frames = Vec::new();
    let mut batches = Vec::new();
    for (g, group) in layer
        .up_bank
        .groups
        .iter()
        .chain(&layer.down_bank.groups)
        .enumerate()
    {
        let store = device_experts(group);
        let stride = group.tmpl.inst_bytes.next_multiple_of(4096);
        for (idx, batch) in store.batched.iter().enumerate() {
            let inst = batch.as_ref().unwrap().inst.as_ref().unwrap();
            let range = store.frames.batch_frames(idx);
            assert_eq!(range.len() as u64, inst.byte_size() / stride);
            for (i, frame) in range.enumerate() {
                let (ddr, offset) = store
                    .frames
                    .place(store.slabs.inst.as_ref(), &store.batched, frame)
                    .unwrap();
                assert_eq!(ddr.phy_addr(), inst.phy_addr());
                assert_eq!(offset, i as u64 * stride);
            }
            batches.push((
                (g, Some(idx)),
                inst.phy_addr()..inst.phy_addr() + inst.byte_size(),
            ));
        }
        for frame in 0..store.frames.holders().len() {
            let (ddr, offset) = store
                .frames
                .place(store.slabs.inst.as_ref(), &store.batched, frame)
                .unwrap();
            let start = expert_slot_addr(ddr, offset, group.tmpl.inst_bytes as usize).unwrap();
            frames.push((
                (g, store.frames.batch_index(frame)),
                start..start + group.tmpl.inst_bytes,
            ));
        }
    }
    for (i, (owner, frame)) in frames.iter().enumerate() {
        for (_, other) in &frames[..i] {
            assert!(frame.end <= other.start || other.end <= frame.start);
        }
        for (batch_owner, batch) in &batches {
            if owner != batch_owner {
                assert!(frame.end <= batch.start || batch.end <= frame.start);
            }
        }
    }

    let run = |layer: &mut MoeLayerDispatch,
               audit: &SlotAudit,
               dev: &Arc<dyn Npu40Device>,
               io: &mut SharedIoArena| {
        let trace = Arc::new(Mutex::new(Vec::new()));
        audit.device.set_compute_hook(computing_experts(
            layer,
            &audit.device,
            io.phys(),
            trace.clone(),
        ));
        let raw = vec![0.0; 9 * N];
        let rotated = vec![1.0; raw.len()];
        let mut scratch = MoeScratch::new_relu2(layer.dims);
        let mut outputs = Vec::new();
        for _ in 0..2 {
            let (out, stats) =
                run_grouped_prefill(layer, &raw, &rotated, dev, io, &mut scratch).unwrap();
            assert_eq!((stats.calls_m1, stats.calls_m8), (3, 3));
            for bank in [&layer.up_bank, &layer.down_bank] {
                let (g, slot) = bank.expert_map[1];
                let store = device_experts(&bank.groups[g]);
                assert_eq!(store.batched[1].as_ref().unwrap().resident, Some(slot));
                assert!(
                    store
                        .frames
                        .batch_frames(1)
                        .all(|f| store.frames.holders()[f].is_none())
                );
                assert!(store.frames.holds(0, ResidentProgram::Fixed(slot)));
            }
            outputs.extend(out.into_iter().map(f32::to_bits));
        }
        layer
            .restore_decode_programs(dev.as_ref(), io, None)
            .unwrap();
        for bank in [&layer.up_bank, &layer.down_bank] {
            for eid in [0, 1] {
                let (g, slot) = bank.expert_map[eid];
                let frames = &device_experts(&bank.groups[g]).frames;
                let target = ResidentProgram::Fixed(slot);
                assert!(frames.holds(frames.of(target), target));
            }
        }
        let counters = io.counters();
        let before = counters.totals();
        for _ in 0..8 {
            let mut out = [0.0; N];
            layer
                .forward_token::<false>(
                    &raw[..N],
                    &rotated[..N],
                    1,
                    &PackBackend::Mock,
                    Some(dev),
                    Some(io),
                    1000,
                    &mut scratch,
                    &mut out,
                    &mut 0,
                    None,
                )
                .unwrap();
            outputs.extend(out.into_iter().map(f32::to_bits));
        }
        (
            (outputs, std::mem::take(&mut *trace.lock().unwrap())),
            counters.totals().since(before),
        )
    };
    let (mut plain, plain_audit, plain_dev, mut plain_io) = lending_layer(0);
    let (actual, lent) = run(&mut layer, &audit, &dev, &mut io);
    let (expected, baseline) = run(&mut plain, &plain_audit, &plain_dev, &mut plain_io);
    assert_eq!(actual, expected);
    assert_eq!(lent.dispatches, baseline.dispatches);
    assert_eq!(
        (lent.expert_slot_uploads, baseline.expert_slot_uploads),
        (Some(0), Some(32))
    );
    assert!(lent.expert_slot_upload_bytes < baseline.expert_slot_upload_bytes);
    dev.unlock_cores(CoreSelection::all()).unwrap();
    plain_dev.unlock_cores(CoreSelection::all()).unwrap();
}

#[test]
fn failed_program_replacements_in_batch_slots_clear_ownership() {
    let single =
        |layer: &mut MoeLayerDispatch, dev: &Arc<dyn Npu40Device>, io: &mut SharedIoArena, eid| {
            let mut out = vec![0.0; N];
            layer.up_bank.dispatch_expert(
                eid,
                &[1.0; N],
                Some(dev),
                Some(io),
                1000,
                &mut out,
                &mut 0,
                None,
            )?;
            Ok::<_, ExtRuntimeError>(out.into_iter().map(f32::to_bits).collect::<Vec<_>>())
        };
    let batch =
        |layer: &mut MoeLayerDispatch, dev: &Arc<dyn Npu40Device>, io: &mut SharedIoArena| {
            let mut out = vec![0.0; 4 * N];
            layer.up_bank.dispatch_expert_rows(
                0,
                0,
                4,
                &[1.0; 4 * N],
                &mut Vec::new(),
                Some(dev),
                Some(io),
                1000,
                &mut out,
                &mut 0,
                None,
            )?;
            Ok::<_, ExtRuntimeError>(out.into_iter().map(f32::to_bits).collect::<Vec<_>>())
        };
    let (mut plain, audit, dev, mut io) = lending_layer(0);
    audit.device.set_compute_hook(computing_experts(
        &plain,
        &audit.device,
        io.phys(),
        Arc::default(),
    ));
    let want_single = single(&mut plain, &dev, &mut io, 0).unwrap();
    let want_batch = batch(&mut plain, &dev, &mut io).unwrap();
    dev.unlock_cores(CoreSelection::all()).unwrap();

    for to_batch in [false, true] {
        for wait in [false, true] {
            let (mut layer, audit, dev, mut io) = lending_layer(1);
            audit.device.set_compute_hook(computing_experts(
                &layer,
                &audit.device,
                io.phys(),
                Arc::default(),
            ));
            io.set_done_poll(wait);
            if to_batch {
                single(&mut layer, &dev, &mut io, 0).unwrap();
                single(&mut layer, &dev, &mut io, 2).unwrap();
            } else {
                batch(&mut layer, &dev, &mut io).unwrap();
            }
            let counters = io.counters();
            assert_eq!(
                counters
                    .totals()
                    .since(Default::default())
                    .expert_programs_resident,
                Some(if to_batch { 2 } else { 1 })
            );
            let run = |layer: &mut MoeLayerDispatch, io: &mut SharedIoArena| {
                if to_batch {
                    batch(layer, &dev, io)
                } else {
                    single(layer, &dev, io, 0)
                }
            };
            audit.fail_upload.store(!wait, Ordering::Relaxed);
            audit.fail_wait.store(wait, Ordering::Relaxed);
            let err = run(&mut layer, &mut io).unwrap_err().to_string();
            assert!(
                err.contains(if wait { "wait_done" } else { "instruction DMA" }),
                "{err}"
            );
            let (g, slot) = layer.up_bank.expert_map[0];
            let (other_group, other_slot) = layer.up_bank.expert_map[2];
            assert_eq!(g, other_group);
            let store = device_experts(&layer.up_bank.groups[g]);
            let target = ResidentProgram::Fixed(slot);
            let other = ResidentProgram::Fixed(other_slot);
            assert_eq!(store.frames.batch_index(store.frames.of(target)), Some(0));
            assert_eq!(store.frames.batch_index(store.frames.of(other)), Some(1));
            assert!(store.batched[0].as_ref().unwrap().resident.is_none());
            assert!(
                store
                    .frames
                    .batch_frames(0)
                    .all(|f| store.frames.holders()[f].is_none())
            );
            assert_eq!(store.frames.holds(store.frames.of(other), other), to_batch);
            let report = counters.totals().since(Default::default());
            let remaining = u64::from(to_batch);
            assert_eq!(report.expert_programs_resident, Some(remaining));
            assert_eq!(
                report.expert_program_resident_bytes,
                Some(remaining * layer.up_bank.groups[g].tmpl.inst_bytes)
            );
            audit.events.lock().unwrap().clear();
            assert!(
                run(&mut layer, &mut io)
                    .unwrap_err()
                    .to_string()
                    .contains("runner poisoned")
            );
            assert!(audit.events.lock().unwrap().is_empty());

            assert!(io.confirm_idle(dev.as_ref(), 1000));
            let phys = io.phys();
            io.shutdown().unwrap();
            drop(io);
            let mut io = SharedIoArena::new(
                &dev,
                &mut BankAllocator::new(4),
                65_536,
                65_536,
                false,
                true,
            )
            .unwrap();
            assert_eq!(io.phys(), phys);
            let got = run(&mut layer, &mut io).unwrap();
            assert_eq!(&got, if to_batch { &want_batch } else { &want_single });
            let report = io.counters().totals().since(Default::default());
            assert_eq!(report.expert_slot_uploads, Some(1));
            assert_eq!(report.expert_programs_resident, Some(1));
            dev.unlock_cores(CoreSelection::all()).unwrap();
        }
    }
}

#[test]
fn batched_experts_abort_without_residency_after_dma_and_wait_failures() {
    for rows in [2, 5] {
        for (wait, want) in [(false, "instruction DMA"), (true, "wait_done")] {
            let (mut layer, audit, dev, mut io) = grouped_mock_layer(false, true);
            io.set_done_poll(wait);
            audit.fail_upload.store(!wait, Ordering::Relaxed);
            audit.fail_wait.store(wait, Ordering::Relaxed);
            let mut sc = MoeScratch::new_relu2(layer.dims);
            let raw = vec![0.0; rows * N];
            let rotated = vec![1.0; raw.len()];
            let error = run_grouped_prefill(&mut layer, &raw, &rotated, &dev, &mut io, &mut sc)
                .unwrap_err();
            assert!(error.to_string().contains(want), "{error}");
            assert_eq!(audit.device.stats().infer_count, u64::from(wait));
            for group in layer.up_bank.groups.iter().chain(&layer.down_bank.groups) {
                let store = device_experts(group);
                assert_eq!(one_row_resident(group), None);
                assert!(store.batched.iter().flatten().all(|s| s.resident.is_none()));
            }
            audit.events.lock().unwrap().clear();
            let retry = run_grouped_prefill(&mut layer, &raw, &rotated, &dev, &mut io, &mut sc)
                .unwrap_err();
            assert!(retry.to_string().contains("runner poisoned"), "{retry}");
            assert!(audit.events.lock().unwrap().is_empty());
            dev.unlock_cores(CoreSelection::all()).unwrap();
        }
    }
}

#[test]
fn missing_down_batch_slot_refuses_before_dispatching_either_projection() {
    let (mut layer, audit, dev, mut io) = grouped_mock_layer(false, true);
    let (group, slot) = layer.down_bank.expert_map[0];
    let down = &mut layer.down_bank.groups[group];
    let ExpertStore::Device(store) = &mut down.store else {
        panic!("device expert store");
    };
    store.batched[0] = None;
    audit.events.lock().unwrap().clear();
    let raw = vec![0.0; 2 * N];
    let error = down
        .dispatch_rows(
            slot,
            0,
            2,
            &raw,
            &mut Vec::new(),
            Some(&dev),
            Some(&mut io),
            1000,
            &mut vec![0.0; 2 * N],
            &mut 0,
            None,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("batched expert program slot is not loaded"),
        "{error}"
    );
    let mut sc = MoeScratch::new_relu2(layer.dims);
    let error = run_grouped_prefill(&mut layer, &raw, &raw, &dev, &mut io, &mut sc).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("batched expert program slot is not loaded"),
        "{error}"
    );
    assert!(audit.events.lock().unwrap().is_empty());
    assert_eq!(audit.device.stats().infer_count, 0);
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

#[test]
fn failed_decode_slot_restore_poisons_the_runner() {
    let (mut layer, audit, dev, mut io) = grouped_mock_layer(false, true);
    let mut sc = MoeScratch::new_relu2(layer.dims);
    let raw = vec![0.0; 5 * N];
    let (_, stats) = run_grouped_prefill(&mut layer, &raw, &raw, &dev, &mut io, &mut sc).unwrap();
    assert_eq!((stats.calls_m1, stats.calls_m8), (0, 3));
    let sent = audit.device.stats().infer_count;
    audit.events.lock().unwrap().clear();
    audit.fail_upload.store(true, Ordering::Relaxed);
    let err = layer
        .restore_decode_programs(dev.as_ref(), &mut io, None)
        .unwrap_err();
    assert!(err.to_string().contains("instruction DMA"), "{err}");
    let restore = std::mem::take(&mut *audit.events.lock().unwrap());
    assert!(matches!(
        restore.as_slice(),
        [SlotEvent::Write { pinned: true, .. }]
    ));
    assert!(decode_residents(&layer).iter().all(Option::is_none));

    let retry = run_grouped_prefill(&mut layer, &raw, &raw, &dev, &mut io, &mut sc).unwrap_err();
    assert!(retry.to_string().contains("runner poisoned"), "{retry}");
    assert_eq!(audit.device.stats().infer_count, sent);
    assert!(audit.events.lock().unwrap().is_empty());
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

#[test]
fn mixed_width_program_bytes_match_c1ff90f_at_dispatch() {
    audit_mixed_width_program_bytes(SlotAuditMode::Pinned);
}

#[test]
fn mixed_width_program_bytes_match_c1ff90f_at_dispatch_with_full_cache() {
    audit_mixed_width_program_bytes(SlotAuditMode::FullCache);
}

#[test]
fn mixed_width_program_bytes_match_c1ff90f_at_dispatch_after_pin_failure() {
    audit_mixed_width_program_bytes(SlotAuditMode::PinFailure);
}

#[test]
fn mixed_width_program_bytes_match_c1ff90f_at_dispatch_with_writable_slot() {
    audit_mixed_width_program_bytes(SlotAuditMode::WritableSlot);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotAuditMode {
    Pinned,
    FullCache,
    PinFailure,
    WritableSlot,
}

struct ExpectedDispatch {
    images: Vec<(u64, Vec<u8>)>,
    slot_dma_dst: Option<u64>,
}

fn audit_mixed_width_program_bytes(mode: SlotAuditMode) {
    let cached = matches!(mode, SlotAuditMode::Pinned | SlotAuditMode::PinFailure);
    let pinned = mode == SlotAuditMode::Pinned;
    let writable = mode == SlotAuditMode::WritableSlot;
    // Model one output tile written by the slot DMA into the first local instruction blob.
    let dma_data = [0x5a; 128];
    for (arch, poll) in [
        (ArchFamily::NemotronH, false),
        (ArchFamily::MiniCpm5MoE, true),
    ] {
        let (pack, dims) = mixed_layer_pack(arch, writable);
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let plan = if arch == ArchFamily::NemotronH {
            MoeLayerPlan::read_relu2(&reader, 0, dims, &mut BTreeSet::new())
        } else {
            MoeLayerPlan::read(&reader, 0, dims)
        }
        .unwrap();
        let audit = Arc::new(SlotAudit {
            device: MockDevice::with_strict_dma(),
            ..SlotAudit::default()
        });
        let dev: Arc<dyn Npu40Device> = audit.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        if mode == SlotAuditMode::FullCache {
            assert!(alloc.reserve_expert_program(BankAllocator::EXPERT_PROGRAM_HOST_BUDGET));
        }
        let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
        io.set_done_poll(poll);
        audit
            .fail_pin
            .store(mode == SlotAuditMode::PinFailure, Ordering::Relaxed);
        let mut layer = MoeLayerDispatch::load(
            &reader,
            plan,
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        audit.fail_pin.store(false, Ordering::Relaxed);
        let mut reference = MockMemorySpace::default();
        let mut ranges = Vec::new();
        for group in layer.up_bank.groups.iter().chain(&layer.down_bank.groups) {
            let store = device_experts(group);
            assert_eq!(store.slot_read_only, !writable);
            let is_pinned = store
                .program
                .as_ref()
                .map(|p| p.inst.as_ref().unwrap().is_pinned());
            assert_eq!(is_pinned, cached.then_some(pinned));
            let slot = store.slabs.inst.as_ref().unwrap();
            let len = slot.byte_size() as usize;
            reference.write(slot.phy_addr(), &vec![0xa5; len]);
            ranges.push((slot.phy_addr(), len));
        }
        assert_eq!(
            audit.pin_failures.load(Ordering::Relaxed),
            if mode == SlotAuditMode::PinFailure {
                ranges.len()
            } else {
                0
            },
        );
        assert!(
            layer.up_bank.groups[0]
                .tmpl
                .inst_blobs
                .windows(2)
                .any(|pair| pair[0].slot_offset + (pair[0].raw.len() as u64) < pair[1].slot_offset)
        );
        let events = audit.events.clone();
        let expected = Arc::new(Mutex::new(None::<ExpectedDispatch>));
        let at_dispatch = expected.clone();
        audit
            .device
            .set_compute_hook(Arc::new(move |selection, _, mem| {
                let expected = at_dispatch
                    .lock()
                    .unwrap()
                    .take()
                    .expect("unexpected dispatch");
                for (addr, bytes) in expected.images {
                    let mut got = vec![0; bytes.len()];
                    mem.read(addr, &mut got);
                    let first_diff = got.iter().zip(bytes).position(|(&a, b)| a != b);
                    assert_eq!(first_diff, None, "device bytes at 0x{addr:x}");
                }
                if let Some(dst) = expected.slot_dma_dst {
                    mem.write(dst, &dma_data);
                }
                events
                    .lock()
                    .unwrap()
                    .push(SlotEvent::Dispatch(selection.to_bitmask()));
            }));

        let counters = io.counters();
        let before = counters.totals();
        let mut uploads = 0;
        let mut upload_bytes = 0;
        let (in_phy, _) = io.phys();
        audit.events.lock().unwrap().clear();
        let x = vec![0.25; N];
        let mut dst = vec![0.0; 2 * N];
        for bank in [&mut layer.up_bank, &mut layer.down_bank] {
            let mut previous = [None; 2];
            for id in [4, 4, 3, 4, 2, 0, 3, 1, 1, 2, 2, 0, 4]
                .into_iter()
                .cycle()
                .take(256)
            {
                let (group, expert) = bank.expert_map[id];
                let hit = previous[group].replace(expert) == Some(expert);
                let old = reference_writes(&bank.groups[group], expert, io.phys());
                let slot_base = old[0].0;
                let slot_dma_dst = writable.then_some(slot_base + u64::from(SYNTH_SLOT_DMA_OFFSET));
                for (addr, bytes) in &old {
                    reference.write(*addr, bytes);
                }
                let mut images = ranges.clone();
                images.extend(
                    old.iter()
                        .filter(|(a, _)| *a < NPU40_DRAM_BASE)
                        .map(|(a, b)| (*a, b.len())),
                );
                *expected.lock().unwrap() = Some(ExpectedDispatch {
                    images: images
                        .into_iter()
                        .map(|(addr, len)| {
                            let mut bytes = vec![0; len];
                            reference.read(addr, &mut bytes);
                            (addr, bytes)
                        })
                        .collect(),
                    slot_dma_dst,
                });
                bank.dispatch_expert(
                    id,
                    &x,
                    Some(&dev),
                    Some(&mut io),
                    1000,
                    &mut dst,
                    &mut 0,
                    None,
                )
                .unwrap();
                assert!(expected.lock().unwrap().is_none());
                let log = std::mem::take(&mut *audit.events.lock().unwrap());
                let (dispatch, writes) = log.split_last().unwrap();
                assert!(matches!(dispatch, SlotEvent::Dispatch(mask) if *mask == 0b100001));
                let mut slot_writes = Vec::new();
                for event in writes {
                    let SlotEvent::Write {
                        addr,
                        bytes,
                        pinned: write_pinned,
                    } = event
                    else {
                        panic!("unexpected additional dispatch")
                    };
                    if *addr == in_phy {
                        continue;
                    }
                    let mut wanted = vec![0; bytes.len()];
                    reference.read(*addr, &mut wanted);
                    assert_eq!(bytes, &wanted);
                    if *addr >= NPU40_DRAM_BASE {
                        assert_eq!(*write_pinned, pinned);
                        slot_writes.push((*addr, bytes.len()));
                        upload_bytes += bytes.len() as u64;
                    }
                }
                let mut wanted_writes = Vec::new();
                if !hit || writable {
                    wanted_writes.extend(
                        old.iter()
                            .filter(|(addr, bytes)| *addr >= NPU40_DRAM_BASE && !bytes.is_empty())
                            .map(|(addr, bytes)| (*addr, bytes.len())),
                    );
                    if cached {
                        let (addr, len) = wanted_writes.pop().unwrap();
                        wanted_writes.clear();
                        wanted_writes.push((slot_base, (addr - slot_base) as usize + len));
                    }
                }
                assert_eq!(slot_writes, wanted_writes, "expert {id}, repeat {hit}");
                uploads += slot_writes.len() as u64;
                if let Some(dst) = slot_dma_dst {
                    reference.write(dst, &dma_data);
                }
            }
        }
        let totals = counters.totals().since(before);
        assert_eq!(totals.dispatches, 512);
        assert_eq!(totals.expert_slot_uploads, Some(uploads));
        assert_eq!(totals.expert_slot_upload_bytes, Some(upload_bytes));

        // A failed replacement upload and a timeout on a cache hit each invalidate the group.
        if !pinned {
            dev.unlock_cores(CoreSelection::all()).unwrap();
            continue;
        }
        assert!((1..512).contains(&uploads));
        audit.device.set_compute_hook(Arc::new(|_, _, _| {}));
        let bank = &mut layer.down_bank;
        let (group, resident) = bank.expert_map[0];
        assert_eq!(
            device_experts(&bank.groups[group]).frames.holders(),
            [Some(ResidentProgram::Fixed(resident))]
        );
        let id = if poll {
            audit.fail_wait.store(true, Ordering::Relaxed);
            0
        } else {
            audit.fail_upload.store(true, Ordering::Relaxed);
            4
        };
        let run = |bank: &mut MoeExpertBank, io: &mut SharedIoArena| {
            bank.dispatch_expert(
                id,
                &x,
                Some(&dev),
                Some(io),
                1000,
                &mut vec![0.0; N],
                &mut 0,
                None,
            )
        };
        let err = run(bank, &mut io).unwrap_err().to_string();
        assert!(
            err.contains(if poll { "wait_done" } else { "instruction DMA" }),
            "{err}"
        );
        assert_eq!(device_experts(&bank.groups[group]).frames.holders(), [None]);
        audit.events.lock().unwrap().clear();
        assert!(
            run(bank, &mut io)
                .unwrap_err()
                .to_string()
                .contains("runner poisoned")
        );
        assert!(audit.events.lock().unwrap().is_empty());
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }
}

/// A bank whose template is a compiled W6 projection matches that projection run on its own.
#[test]
fn w6_experts_match_the_same_static_projection() {
    let fx = w6_fixture();
    let archive = N40Archive::parse(W6_FIXTURE_N40).unwrap();
    let mode = select_pack_exec_mode(&archive);
    let blobs = &archive.bundles[0].static_blobs;
    let bytes = |kind: BlobKind| -> Vec<u8> {
        blobs
            .iter()
            .filter(|b| b.kind == kind && b.addr_for_mode(mode).is_some())
            .flat_map(|b| archive.blob_bytes(b).to_vec())
            .collect()
    };
    let (weg, prm) = (bytes(BlobKind::Weights), bytes(BlobKind::Descriptor));
    let scales = &archive.bundles[0].outputs[0].scales;
    let twice = |b: &[u8]| [b, b].concat();
    let twice_f32 = |s: &[f32]| [s, s].concat();
    let entries = [
        SynthEntry::n40("w6.n40", W6_FIXTURE_N40.to_vec()),
        SynthEntry::raw_bytes("weg", twice(&weg)),
        SynthEntry::raw_bytes("prm", twice(&prm)),
        SynthEntry::tensor("scales", vec![2 * scales.len() as u64], &twice_f32(scales)),
        SynthEntry::tensor("l2", vec![2], &[4000.0, 4000.0]),
    ];
    let pack = write_pack(&entries);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let meta = json!({"k": fx.k, "n": fx.n, "groups": [{
        "bits": 6,
        "template_n40": "w6.n40",
        "expert_ids": [1, 0],
        "weg_entries": ["weg", null, null, null],
        "weg_per_expert_bytes": [weg.len(), 0, 0, 0],
        "prm_entry": "prm",
        "prm_per_expert_bytes": prm.len(),
        "out_scales_entry": "scales",
        "out_scales_per_expert": scales.len(),
        "max_w_l2_entry": "l2",
    }]});
    let mut alloc = BankAllocator::new(4);
    let sim = &PackBackend::CpuSim;
    let mut experts = MoeExpertBank::load(
        &reader,
        plan(&reader, &meta, (fx.k, fx.n), 2).unwrap(),
        sim,
        None,
        &mut alloc,
        None,
        true,
    )
    .unwrap();
    let direct = CpuSimLinear::from_raw_weg_prm(&weg, &prm, fx.n, fx.k, true, true).unwrap();
    let in_scale = archive.bundles[0].inputs[0].scales[0];
    for x in fx.x_dec.chunks_exact(fx.k).take(fx.rows) {
        let mut q = vec![0i32; 2 * fx.k];
        let dyn_in = quantize_input_dynamic_a16_w6_i32(x, 4000.0, &mut q);
        let mut want = vec![0f32; fx.n];
        direct.run_a16_into(&q, scales, dyn_in / in_scale, &mut want);
        assert!(want.iter().any(|v| *v != 0.0));
        assert_eq!(
            run_all(&mut experts, x, fx.n, None, None),
            [want.clone(), want]
        );
    }

    let dev: Arc<dyn Npu40Device> = Arc::new(MockDevice::with_strict_dma());
    let mut alloc = BankAllocator::new(4);
    let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
    let bank = MoeExpertBank::load(
        &reader,
        plan(&reader, &meta, (fx.k, fx.n), 2).unwrap(),
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
        true,
    )
    .unwrap();
    assert_eq!(bank.groups[0].tmpl.exec_mode, CoreMode::Single);
    assert_eq!(
        bank.input_reuse.templates_proven, 1,
        "{:?}",
        bank.input_reuse.first_refusal
    );
    assert_eq!(
        bank.input_reuse.experts_proven, 2,
        "{:?}",
        bank.input_reuse.first_refusal
    );
    assert!(bank.input_reuse.first_refusal.is_none());
    drop(bank);
    io.shutdown().unwrap();

    // Use different rows in two W6 lanes. The mock consumes both A16 planes at
    // the assigned addresses. The group stores [expert 1, expert 0] in that order.
    let mock = Arc::new(MockDevice::with_strict_dma());
    let dev: Arc<dyn Npu40Device> = mock.clone();
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
        .unwrap();
    let mut alloc = BankAllocator::new(4);
    let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
    let (k, n) = (fx.k, fx.n);
    let down = BankPlan::read(
        &reader,
        "down",
        serde_json::from_value(meta).unwrap(),
        (k, n),
        2,
        false,
    )
    .unwrap();
    let mut bank = with_group_io(true, || {
        MoeExpertBank::load_with_placement(
            &reader,
            None,
            down,
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            false,
            None,
            2,
        )
    })
    .unwrap();
    assert!(bank.lanes.enabled());
    let (input, output) = io.phys();
    let calls = AtomicUsize::new(0);
    mock.set_compute_hook(Arc::new(move |_, _, mem| {
        let lane = 1 - calls.fetch_add(1, Ordering::Relaxed);
        mock_prefill::run_a16_program(
            &direct,
            mem,
            [
                input + (lane * k * 4) as u64,
                output + (lane * n * 2) as u64,
            ],
            (2 * k, n),
            (1, 1, 16),
        );
    }));
    let mut x = fx.x_dec[..k].to_vec();
    x.extend(fx.x_dec[..k].iter().rev().copied());
    let routed = [(0, 0.7), (1, 0.3)];
    let mut want = vec![0.0; n];
    for &(eid, weight) in &routed {
        let ys = run_all(&mut experts, &x[eid * k..][..k], n, None, None);
        crate::host_simd::axpy_inplace(&mut want, &ys[eid], weight);
    }
    let mut got = vec![0.0; n];
    let mut sum = group_io::DownSum {
        dst: &mut got,
        bias: None,
        next: 0,
        pending: &mut Vec::new(),
        ready: &mut [false; 2],
    };
    bank.dispatch_group(
        0,
        BankKind::Down,
        &routed,
        &[0, 1],
        &x,
        k,
        None,
        None,
        false,
        Some(&dev),
        Some(&mut io),
        1000,
        &mut vec![0.0; n],
        &mut 0,
        None,
        None,
        Some(&mut sum),
    )
    .unwrap();
    assert_eq!(sum.next, 2);
    mock_prefill::assert_prefill_bits_eq(&want, &got);
    drop(bank);
    io.shutdown().unwrap();
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

/// Each defect is found by the plan, which has no device to allocate from.
#[test]
fn malformed_banks_are_refused_by_the_plan() {
    let check = |what: &str, edit: &dyn Fn(&mut Value, &mut Vec<SynthEntry>), want: &str| {
        let (mut meta, mut entries) = two_group_bank();
        edit(&mut meta, &mut entries);
        let pack = write_pack(&entries);
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let err = plan(&reader, &meta, (K, N), 5)
            .err()
            .unwrap_or_else(|| panic!("{what}: accepted"))
            .to_string();
        assert!(err.contains(want), "{what}: {err}");
    };
    let set = |ptr: &'static str, v: Value| {
        move |m: &mut Value, _: &mut Vec<SynthEntry>| *m.pointer_mut(ptr).unwrap() = v.clone()
    };
    let cut = |name: &'static str| {
        move |_: &mut Value, e: &mut Vec<SynthEntry>| {
            let data = &mut e.iter_mut().find(|e| e.name == name).unwrap().data;
            data.truncate(data.len() - 64);
        }
    };
    let drop = |name: &'static str| {
        move |_: &mut Value, e: &mut Vec<SynthEntry>| e.retain(|e| e.name != name)
    };

    check("dimensions", &set("/k", json!(64)), "expected (128, 512)");
    check(
        "expert past the count",
        &set("/groups/1/expert_ids/0", json!(5)),
        "expert 5 of 5",
    );
    check(
        "expert listed twice",
        &set("/groups/1/expert_ids/0", json!(4)),
        "listed twice",
    );
    check(
        "expert missing",
        &set("/groups/1/expert_ids", json!([3])),
        "expert 1 is missing",
    );
    check(
        "weight width",
        &set("/groups/0/bits", json!(4)),
        "weight byte",
    );
    check(
        "W6 without planes",
        &set("/groups/0/bits", json!(6)),
        "do not match the template",
    );
    check(
        "weights per expert",
        &set("/groups/0/weg_per_expert_bytes/2", json!(64)),
        "template holds 16384 weight bytes in bank 2",
    );
    check(
        "missing bank",
        &set("/groups/0/weg_entries/3", Value::Null),
        "in bank 3",
    );
    check(
        "parameters per expert",
        &set("/groups/0/prm_per_expert_bytes", json!(512)),
        "template holds 4096 parameter bytes",
    );
    check(
        "scales per expert",
        &set("/groups/0/out_scales_per_expert", json!(3)),
        "expected 1 or 512",
    );
    check("short weight slab", &cut("g0_weg_b1"), "g0_weg_b1");
    check("short parameter slab", &cut("g1_prm"), "g1_prm");
    check("short scales", &cut("g1_scales"), "g1_scales");
    check("no weight slab", &drop("g0_weg_b1"), "g0_weg_b1");
    check("no template", &drop("g1_tmpl.n40"), "g1_tmpl.n40");
    check(
        "NaN guard",
        &|_, e| {
            let l2 = e.iter_mut().find(|e| e.name == "g0_l2").unwrap();
            l2.data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        },
        "must be finite",
    );
}

/// A stream that keeps a compiled address would use whatever memory is there. Every way of
/// leaving one, in every kind of stream, is refused.
#[test]
fn incomplete_relocations_are_refused() {
    let (meta, entries) = two_group_bank();
    let pack = write_pack(&entries);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let mut p = plan(&reader, &meta, (K, N), 5).unwrap();
    let tmpl = &mut p.groups[0].tmpl;
    tmpl.check_relocations().unwrap();
    let n_streams = tmpl.inst_blobs.len();
    assert_eq!((n_streams, tmpl.boot_blobs.len()), (10, 2));

    let mut refused = |what: &str, stream: usize, edit: &dyn Fn(&mut Vec<RelocPatch>)| {
        fn patches(t: &mut ExpertTemplate, stream: usize) -> &mut Vec<RelocPatch> {
            let n = t.inst_blobs.len();
            let reloc = if stream < n {
                &mut t.inst_blobs[stream].reloc
            } else {
                &mut t.boot_blobs[stream - n].reloc
            };
            &mut reloc.as_mut().unwrap().patches
        }
        let saved = patches(tmpl, stream).clone();
        edit(patches(tmpl, stream));
        let err = tmpl
            .check_relocations()
            .err()
            .unwrap_or_else(|| panic!("{what}, stream {stream}: accepted"))
            .to_string();
        *patches(tmpl, stream) = saved;
        err
    };

    // Streams 0 to 3 are local (input, output, four weight banks, parameters), 4 is a controller
    // (four local streams), and the bootstraps come last (one controller each).
    for (stream, count) in [(0, 7), (3, 7), (4, 4), (n_streams, 1), (n_streams + 1, 1)] {
        for i in 0..count {
            refused("patch removed", stream, &|p| {
                assert_eq!(p.len(), count);
                p.remove(i);
            });
            refused("patch base cleared", stream, &|p| p[i].base_addr = 0);
            refused("patch of another address", stream, &|p| {
                p[i].base_addr += 64
            });
            refused("address not patched", stream, &|p| {
                p[i].offset_lists[0].clear()
            });
            refused("bank not patched", stream, &|p| {
                p[i].offset_lists[1].clear();
                p[i].offset_lists[2].clear();
            });
            let err = refused("patched twice", stream, &|p| p.push(p[i].clone()));
            assert!(err.contains("relocated twice"), "{err}");
            let err = refused("past the end", stream, &|p| p[i].offset_lists[0][0] = 512);
            assert!(err.contains("past the end"), "{err}");
        }
    }

    // All streams agree, but nothing moves the parameters.
    let prm = tmpl.prm_compiled;
    tmpl.prm_compiled += 1 << 20;
    assert!(tmpl.check_relocations().is_err());
    tmpl.prm_compiled = tmpl.in_compiled;
    let err = tmpl.check_relocations().unwrap_err().to_string();
    assert!(err.contains("are equal"), "{err}");
    tmpl.prm_compiled = prm;
    tmpl.check_relocations().unwrap();
}

/// Faults that counting the patches of each address does not show, in the template file itself.
#[test]
fn templates_with_a_misplaced_or_unpatched_address_are_refused() {
    let (meta, entries) = two_group_bank();
    let refused_with = |what: &str, why: &str, edit: &dyn Fn(&[u8]) -> Vec<u8>| {
        let (_, mut entries) = two_group_bank();
        let tmpl = entries.iter_mut().find(|e| e.name == "g0_tmpl.n40");
        let tmpl = tmpl.unwrap();
        tmpl.data = edit(&tmpl.data);
        let pack = write_pack(&entries);
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let err = plan(&reader, &meta, (K, N), 5).err();
        let err = err
            .unwrap_or_else(|| panic!("{what}: accepted"))
            .to_string();
        assert!(err.contains(why), "{what}: {err}");
    };
    let refused = |what: &str, edit: &dyn Fn(&[u8]) -> Vec<u8>| {
        refused_with(what, "relocation table", edit);
    };
    let pack = write_pack(&entries);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    assert!(plan(&reader, &meta, (K, N), 5).is_ok());

    refused("patch on the word before the address", &|raw| {
        broken(raw, Fault::WrongWord)
    });
    // Write one word into every local stream: those that load the input address in word 9.
    let set_word = |raw: &[u8], at: usize, word: &dyn Fn(u32) -> (u32, u32)| {
        let archive = N40Archive::parse(raw).unwrap();
        let input = archive.bundles[0].inputs[0]
            .addr_for_mode(CoreMode::Global8)
            .unwrap() as u32;
        let load = npu40_n40::encode_wire_word(0x2000_0000u32 | 17, input);
        let (mut out, mut n) = (raw.to_vec(), 0);
        for blob in &archive.bundles[0].instruction_blobs {
            let code = archive.blob_bytes(blob);
            if code.get(72..80) == Some(&load[..]) {
                let start = code.as_ptr().addr() - raw.as_ptr().addr() + 8 * at;
                let (hi, lo) = word(input);
                out[start..start + 8].copy_from_slice(&npu40_n40::encode_wire_word(hi, lo));
                // The stored checksum follows the block: the sum of its bytes.
                let begin = start - 8 * at;
                let end = begin + code.len();
                let sum: u32 = out[begin..end].iter().map(|&b| u32::from(b)).sum();
                out[end..end + 4].copy_from_slice(&sum.to_le_bytes());
                n += 1;
            }
        }
        assert_eq!(n, 8, "local streams");
        out
    };
    // Word 12 sets a register nothing uses; the transfer of word 13 reads register 17.
    refused("address loaded twice, patched once", &|raw| {
        set_word(raw, 12, &|input| (0x2000_0000 | 17, input))
    });
    // A transfer from card memory with bit 16 set, past the end of the program.
    // Word 12 again, now with an instruction the check does not decode. The tables stay right.
    refused_with("unknown instruction", "cannot follow", &|raw| {
        set_word(raw, 12, &|_| (0x5400_0000, 0))
    });
    refused("unpatched transfer with bit 16 set", &|raw| {
        set_word(raw, 40, &|_| {
            (
                0x0c00_0000 | (17 << 15) | (18 << 3),
                (1 << 29) | (11 << 23) | (1 << 16) | (8 << 8),
            )
        })
    });
}

#[test]
fn unknown_metadata_is_refused() {
    let layer = json!({
        "version": 1, "num_experts": 5, "top_k": 2,
        "moe_intermediate_size": 256, "shared_intermediate_size": 256,
        "routed_scaling_factor": 3.66, "norm_topk_prob": true,
        "scoring": "sigmoid_with_bias_top_k", "activation": {"kind": "swiglu"},
        "up_bank": {"k": 1, "n": 1, "groups": []},
        "down_bank": {"k": 1, "n": 1, "groups": []},
    });
    let parse = |v: Value| serde_json::from_value::<MoeLayerMeta>(v).map(|_| ());
    parse(layer.clone()).unwrap();
    for (key, value) in [
        ("scoring", json!("softmax_top_k")),
        ("activation", json!({"kind": "relu2"})),
        ("activation", json!({"kind": "swiglu", "gate_clamp": 3.0})),
        ("router_temperature", json!(2.0)),
    ] {
        let mut v = layer.clone();
        v[key] = value;
        assert!(parse(v.clone()).is_err(), "{key}: {}", v[key]);
    }

    // SoftmaxTopK metadata accepts only `softmax_top_k` + `swiglu` and refuses sigmoid/relu2.
    let mut softmax_layer = layer.clone();
    softmax_layer["scoring"] = json!("softmax_top_k");
    let parse_softmax = |v: Value| {
        serde_json::from_value::<MoeLayerMeta<SwiGluMetadata, SoftmaxTopKScoring>>(v).map(|_| ())
    };
    parse_softmax(softmax_layer.clone()).unwrap();
    // The Qwen4 packs built so far spell the activation `swi_glu`.
    let mut old_spelling = softmax_layer.clone();
    old_spelling["activation"] = json!({"kind": "swi_glu"});
    parse_softmax(old_spelling).unwrap();
    assert!(parse_softmax(layer).is_err());
    let mut bad_act = softmax_layer.clone();
    bad_act["activation"] = json!({"kind": "relu2"});
    assert!(parse_softmax(bad_act).is_err());

    // ClampedGlu metadata accepts only `clamped_glu` and known scoring strings (`argmax` refused).
    let mut clamped_layer = softmax_layer;
    clamped_layer["activation"] = json!({"kind": "clamped_glu", "alpha": 1.702, "limit": 7.0});
    let parse_clamped = |v: Value| {
        serde_json::from_value::<MoeLayerMeta<ClampedGluMetadata, AnyRouterScoring>>(v).map(|_| ())
    };
    parse_clamped(clamped_layer.clone()).unwrap();
    let mut bad_scoring = clamped_layer.clone();
    bad_scoring["scoring"] = json!("argmax");
    assert!(parse_clamped(bad_scoring).is_err());
    let mut wrong_act = clamped_layer.clone();
    wrong_act["activation"] = json!({"kind": "swiglu"});
    assert!(parse_clamped(wrong_act).is_err());

    // Gemma 4 MoE metadata accepts `gemma4_softmax_topk` and both `{"kind": "gelu_tanh"}` and
    // `"gelu_tanh"`, refusing other spellings and extra fields.
    let mut g4_layer = clamped_layer;
    g4_layer["scoring"] = json!("gemma4_softmax_topk");
    g4_layer["activation"] = json!({"kind": "gelu_tanh"});
    let parse_g4 = |v: Value| {
        serde_json::from_value::<MoeLayerMeta<GeluTanhMetadata, Gemma4SoftmaxTopKScoring>>(v)
            .map(|_| ())
    };
    parse_g4(g4_layer.clone()).unwrap();
    let mut g4_bare = g4_layer.clone();
    g4_bare["activation"] = json!("gelu_tanh");
    parse_g4(g4_bare).unwrap();
    for (key, value) in [
        ("scoring", json!("gemma4_softmax_top_k")),
        ("scoring", json!("softmax_top_k")),
        ("activation", json!({"kind": "gelu_tanh", "extra": 1u32})),
        ("activation", json!({"kind": "swiglu"})),
        ("activation", json!("swiglu")),
    ] {
        let mut bad = g4_layer.clone();
        bad[key] = value;
        assert!(parse_g4(bad.clone()).is_err(), "{key}: {}", bad[key]);
    }
}

#[test]
fn gemma4_router_matches_scalar_formula_across_threads_and_simd() {
    use crate::host_simd::{supported_simd_levels, with_simd_level};

    let h = 256usize;
    let e = 128usize;
    let top_k = 8usize;
    let eps = 1e-6f32;
    let weight = lcg_f32_vec(e * h, 0x1234u64, 0.25f32);
    let input_scale = lcg_f32_vec(h, 0x5678u64, 1.5f32);
    let per_expert_scale = lcg_f32_vec(e, 0x9abcu64, 2.0f32);
    let x = lcg_f32_vec(h, 0xdef0u64, 3.0f32);
    let dims = MoeDims {
        hidden: h,
        num_experts: e,
        top_k,
        inter: 64usize,
        shared_inter: 0usize,
    };
    let router = MoeRouter::new_gemma4(
        "gemma4_router",
        weight.clone(),
        input_scale.clone(),
        per_expert_scale.clone(),
        eps,
        dims,
    )
    .unwrap();

    // Exact scalar reference matching `Gemma4TextRouter.forward`.
    let want = {
        let mut norm = vec![0.0f32; h];
        let mut ss = 0.0f32;
        for &v in &x {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / (h as f32) + eps).sqrt();
        let inv_sqrt_h = (h as f32).sqrt().recip();
        for i in 0usize..h {
            norm[i] = ((x[i] * inv) * input_scale[i]) * inv_sqrt_h;
        }
        let mut logits: Vec<f32> = weight
            .chunks_exact(h)
            .map(|row| crate::host_simd::dot_f32(&norm, row))
            .collect();
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f64;
        for l in &mut logits {
            let ex = crate::portable_math::portable_exp_f64(f64::from(*l - max_l));
            *l = ex as f32;
            sum_exp += ex;
        }
        let inv_sum = sum_exp.max(1e-20f64).recip() as f32;
        let mut scored: Vec<(usize, f32)> = logits
            .into_iter()
            .enumerate()
            .map(|(eid, ex)| (eid, ex * inv_sum))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        let denom = scored.iter().map(|&(_, p)| p).sum::<f32>().max(1e-20f32);
        scored
            .into_iter()
            .map(|(eid, p)| (eid, (p / denom) * per_expert_scale[eid]))
            .collect::<Vec<_>>()
    };

    let mut got = Vec::new();
    router.route_into(&x, &mut got);
    for (&(ge, gw), &(we, ww)) in got.iter().zip(&want) {
        assert_eq!(ge, we);
        assert!((gw - ww).abs() <= 1e-6f32, "{gw} vs {ww}");
    }

    // Bit-exact across thread counts and SIMD levels (including scalar).
    let mut scalar_ref = Vec::new();
    with_simd_level(crate::host_simd::SimdLevel::Scalar, || {
        router.route_into_with_threads(&x, &mut scalar_ref, 1usize);
    });
    for threads in [1usize, 2usize, 6usize, 16usize] {
        router.route_into_with_threads(&x, &mut got, threads);
        assert_routed_bit_exact(&got, &scalar_ref, &format!("gemma4 threads={threads}"));
    }
    for level in supported_simd_levels() {
        with_simd_level(level, || {
            router.route_into(&x, &mut got);
            assert_routed_bit_exact(&got, &scalar_ref, &format!("gemma4 {level:?}"));
        });
    }

    // Ties go to lower expert id and retain per_expert_scale.
    let tie_router = MoeRouter::new_gemma4(
        "tie",
        vec![0.0f32; 4usize * 4usize],
        vec![1.0f32; 4usize],
        vec![0.5f32, 1.5f32, 2.5f32, 3.5f32],
        eps,
        MoeDims {
            hidden: 4usize,
            num_experts: 4usize,
            top_k: 2usize,
            inter: 4usize,
            shared_inter: 0usize,
        },
    )
    .unwrap();
    let tie = route(&tie_router, &[1.0f32, 2.0f32, 3.0f32, 4.0f32]);
    assert_eq!((tie[0].0, tie[1].0), (0usize, 1usize));
    assert!((tie[0].1 - 0.25f32).abs() < 1e-6f32);
    assert!((tie[1].1 - 0.75f32).abs() < 1e-6f32);
}

#[test]
fn softmax_router_selects_top_k_with_optional_renorm_and_refuses_bias() {
    let weight = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.0];
    let dims = MoeDims {
        hidden: 2,
        num_experts: 4,
        top_k: 2,
        inter: 1,
        shared_inter: 1,
    };
    assert!(
        MoeRouter::with_scoring(
            "router",
            weight.clone(),
            Some(vec![0.0; 4]),
            dims,
            1.0,
            true,
            RouterScoring::SoftmaxTopK,
        )
        .is_err()
    );

    let x = [1.0f32, 2.0];
    let r_raw = MoeRouter::with_scoring(
        "router",
        weight.clone(),
        None,
        dims,
        1.0,
        false,
        RouterScoring::SoftmaxTopK,
    )
    .unwrap();
    let top_raw = route(&r_raw, &x);
    let e0 = (1.0f32 - 3.0).exp();
    let e1 = (2.0f32 - 3.0).exp();
    let e2 = 1.0f32;
    let e3 = (-1.0f32 - 3.0).exp();
    let inv = (f64::from(e0) + f64::from(e1) + f64::from(e2) + f64::from(e3)).recip() as f32;
    assert_eq!(top_raw[0].0, 2);
    assert_eq!(top_raw[1].0, 1);
    assert!((top_raw[0].1 - e2 * inv).abs() < 1e-6);
    assert!((top_raw[1].1 - e1 * inv).abs() < 1e-6);

    let r_norm = MoeRouter::with_scoring(
        "router",
        weight,
        None,
        dims,
        1.0,
        true,
        RouterScoring::SoftmaxTopK,
    )
    .unwrap();
    let top_norm = route(&r_norm, &x);
    assert_eq!((top_norm[0].0, top_norm[1].0), (2, 1));
    assert!(((top_norm[0].1 + top_norm[1].1) - 1.0).abs() < 1e-6);
    // Ties go to lower expert id.
    let tie = route(&r_norm, &[0.0, 0.0]);
    assert_eq!((tie[0].0, tie[1].0), (0, 1));
}

/// Pre-optimization router reference: single-threaded `dot_f32` loop plus full `sort_by`.
fn legacy_route(router: &MoeRouter, x: &[f32]) -> Vec<(usize, f32)> {
    let h = router.hidden_size;
    let x_h = &x[..h];
    let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(router.num_experts);
    for (e, row) in router.weight.chunks_exact(h).enumerate() {
        let logit = crate::host_simd::dot_f32(x_h, row);
        let bias = router.bias.as_ref().map_or(0.0, |b| b[e]);
        scored.push(match router.scoring {
            RouterScoring::SigmoidWithBiasTopK => {
                let s = sigmoid_f32(logit);
                (e, s + bias, s)
            }
            RouterScoring::BiasedTopKSoftmax => (e, logit + bias, 0.0),
            RouterScoring::SoftmaxTopK | RouterScoring::Gemma4SoftmaxTopK => (e, logit, 0.0),
        });
    }
    scored.sort_by(|a, b| match (a.1.is_nan(), b.1.is_nan()) {
        (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
        (true, true) => a.0.cmp(&b.0),
        (false, true) => std::cmp::Ordering::Less,
        (true, false) => std::cmp::Ordering::Greater,
    });
    scored.truncate(router.top_k);
    if router.scoring == RouterScoring::BiasedTopKSoftmax {
        let best = scored.first().map_or(0.0, |s| s.1);
        for (_, sel, w) in &mut scored {
            *w = crate::portable_math::portable_exp_f32(*sel - best);
        }
    }
    let denom: f32 = if router.norm_topk_prob {
        scored.iter().map(|(_, _, w)| *w).sum::<f32>().max(1e-20)
    } else {
        1.0
    };
    scored
        .into_iter()
        .map(|(eid, _, w)| {
            let weight = (w / denom) * router.routed_scaling_factor;
            (eid, if weight.is_nan() { f32::NAN } else { weight })
        })
        .collect()
}

fn lcg_f32_vec(len: usize, mut seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn assert_routed_bit_exact(got: &[(usize, f32)], want: &[(usize, f32)], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (idx, (&(ge, gw), &(we, ww))) in got.iter().zip(want).enumerate() {
        assert_eq!(ge, we, "{label}[{idx}]: expert id {ge} != {we}");
        assert_eq!(
            gw.to_bits(),
            ww.to_bits(),
            "{label}[{idx}]: weight {gw} (0x{:08x}) != {ww} (0x{:08x})",
            gw.to_bits(),
            ww.to_bits()
        );
    }
}

#[test]
fn router_fast_path_matches_legacy_bit_exact_and_edge_cases() {
    use crate::host_simd::{supported_simd_levels, with_simd_level};

    let mut scores = Vec::new();
    let mut top = Vec::new();
    let mut got = Vec::new();

    let mut check = |label: &str, router: &MoeRouter, x: &[f32]| {
        let want = legacy_route(router, x);
        // Exercise the default (potentially multi-threaded) path first, reusing scratch.
        router.route_into_with_scratch(x, &mut scores, &mut top, &mut got);
        assert_routed_bit_exact(&got, &want, &format!("{label} (default)"));
        // Exercise explicit thread counts (including non-multiple-of-4 splits such as 6 threads
        // on 128, 131, and 160 experts) outside `with_simd_level` so the host pool runs.
        for threads in [1usize, 2, 6, 16] {
            router.route_into_with_threads(x, &mut got, threads);
            assert_routed_bit_exact(&got, &want, &format!("{label} (threads={threads})"));
        }
        // Exercise every SIMD level this host supports.
        for level in supported_simd_levels() {
            with_simd_level(level, || {
                let want_lvl = legacy_route(router, x);
                router.route_into_with_scratch(x, &mut scores, &mut top, &mut got);
                assert_routed_bit_exact(&got, &want_lvl, &format!("{label} ({level:?})"));
            });
        }
    };

    // Random inputs across single-threaded, multi-threaded (>= 65,536 MACs), tail rows, and
    // `top_k == 1` / `top_k == num_experts`.
    let configs = [
        (1usize, 1usize, 1usize, false, false, 1.0f32),
        (1, 1, 64, true, true, 2.5),
        (5, 2, 19, true, true, 3.66),
        (8, 8, 64, true, false, 1.5),
        (128, 6, 512, true, true, 2.5),
        (128, 1, 512, false, true, 1.0),
        (128, 128, 512, true, true, 1.0),
        (131, 5, 513, true, false, 3.0),
        (160, 16, 512, true, true, 3.66),
    ];
    for (ci, &(e, k, h, has_bias, norm, scale)) in configs.iter().enumerate() {
        let weight = lcg_f32_vec(e * h, 0x100 + ci as u64, 0.25);
        let bias = has_bias.then(|| lcg_f32_vec(e, 0x200 + ci as u64, 0.05));
        let dims = MoeDims {
            hidden: h,
            num_experts: e,
            top_k: k,
            inter: 1,
            shared_inter: 0,
        };
        let r = MoeRouter::new("rand", weight, bias, dims, scale, norm).unwrap();
        let x = lcg_f32_vec(h, 0x300 + ci as u64, 1.5);
        check(&format!("rand_e{e}_k{k}_h{h}"), &r, &x);
    }

    // Equal router scores: all-zero input, identical rows, and partial tie groups across the
    // top-k boundary (both single-threaded and multi-threaded).
    for (e, k, h) in [(1, 1, 16), (9, 4, 32), (128, 6, 512)] {
        let base_row = lcg_f32_vec(h, 0x400 + e as u64, 0.2);
        let weight: Vec<f32> = (0..e).flat_map(|_| base_row.iter().copied()).collect();
        let mut bias = vec![0.25f32; e];
        if e >= 6 {
            bias[e - 1] = 0.5;
            bias[e / 2] = 0.5;
            bias[1] = -0.0;
            bias[2] = 0.0;
        }
        let dims = MoeDims {
            hidden: h,
            num_experts: e,
            top_k: k,
            inter: 1,
            shared_inter: 0,
        };
        let r_no_bias = MoeRouter::new("tie_nb", weight.clone(), None, dims, 1.0, true).unwrap();
        check(&format!("tie_zero_e{e}"), &r_no_bias, &vec![0.0; h]);
        let r_bias = MoeRouter::new("tie_b", weight, Some(bias), dims, 2.0, true).unwrap();
        let x = lcg_f32_vec(h, 0x500 + e as u64, 1.0);
        check(&format!("tie_partial_e{e}"), &r_bias, &x);
    }

    // NaN / Inf / -0.0 handling as today: distinct NaN payloads, NaN in input, NaN in specific
    // weight rows, NaN/Inf in bias, and extreme negative logits triggering the 1e-20 clamp.
    let e = 130usize;
    let h = 512usize;
    let mut weight = lcg_f32_vec(e * h, 0x600, 0.1);
    weight[3 * h] = f32::NAN;
    weight[17 * h + 5] = f32::from_bits(0xffc0_0001);
    weight[64 * h + 11] = f32::from_bits(0x7f80_0001);
    weight[129 * h] = f32::INFINITY;
    weight[128 * h] = f32::NEG_INFINITY;
    let mut bias = vec![0.0f32; e];
    bias[0] = f32::NAN;
    bias[1] = f32::from_bits(0xffc0_0007);
    bias[2] = f32::INFINITY;
    bias[4] = f32::NEG_INFINITY;
    bias[5] = -0.0;
    let dims = MoeDims {
        hidden: h,
        num_experts: e,
        top_k: 6,
        inter: 1,
        shared_inter: 0,
    };
    let r_nan = MoeRouter::new("nan", weight, Some(bias), dims, 3.66, true).unwrap();
    let x_finite = lcg_f32_vec(h, 0x700, 1.0);
    check("nan_rows_and_bias", &r_nan, &x_finite);
    let mut x_nan = x_finite.clone();
    x_nan[7] = f32::NAN;
    check("nan_in_x", &r_nan, &x_nan);
    // Extreme negative logits -> sigmoid == 0.0 -> denom clamped to 1e-20.
    let neg_w = vec![-1000.0f32; 8 * 16];
    let r_underflow = MoeRouter::new(
        "underflow",
        neg_w,
        None,
        MoeDims {
            hidden: 16,
            num_experts: 8,
            top_k: 3,
            inter: 1,
            shared_inter: 0,
        },
        2.5,
        true,
    )
    .unwrap();
    check("underflow_denom", &r_underflow, &[1.0; 16]);
}

#[test]
fn router_nan_ranks_below_neg_inf_ties_to_lower_id_and_canonicalizes_weight() {
    use crate::host_simd::{supported_simd_levels, with_simd_level};

    // SigmoidWithBiasTopK: +inf > finite > -inf > NaN (+qNaN, -qNaN, +sNaN tied by lower id).
    let dims6 = MoeDims {
        hidden: 2,
        num_experts: 6,
        top_k: 6,
        inter: 1,
        shared_inter: 0,
    };
    let weight6 = vec![
        f32::from_bits(0x7fc0_0005),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        f32::from_bits(0x7f80_0001),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    let bias6 = vec![
        0.0,
        f32::from_bits(0xffc0_0007),
        f32::NEG_INFINITY,
        0.0,
        f32::INFINITY,
        0.0,
    ];
    let r_sig = MoeRouter::new("nan_sig", weight6, Some(bias6), dims6, 2.0, false).unwrap();
    let want_sig = [
        (4usize, 1.0f32),
        (5, 1.0),
        (2, 1.0),
        (0, f32::NAN),
        (1, 1.0),
        (3, f32::NAN),
    ];
    let want_all_nan: Vec<(usize, f32)> = (0..6).map(|e| (e, f32::NAN)).collect();

    // BiasedTopKSoftmax, SoftmaxTopK, and Gemma4SoftmaxTopK.
    let dims4 = MoeDims {
        hidden: 2,
        num_experts: 4,
        top_k: 4,
        inter: 1,
        shared_inter: 0,
    };
    let r_biased = MoeRouter::with_scoring(
        "nan_biased",
        vec![0.0; 8],
        Some(vec![
            f32::from_bits(0x7fc0_0005),
            f32::NEG_INFINITY,
            f32::from_bits(0xffc0_0007),
            1.0,
        ]),
        dims4,
        1.0,
        true,
        RouterScoring::BiasedTopKSoftmax,
    )
    .unwrap();
    let weight4 = vec![
        f32::from_bits(0x7fc0_0005),
        0.0,
        f32::NEG_INFINITY,
        0.0,
        f32::from_bits(0xffc0_0007),
        0.0,
        1.0,
        0.0,
    ];
    let r_softmax = MoeRouter::with_scoring(
        "nan_softmax",
        weight4.clone(),
        None,
        dims4,
        1.0,
        false,
        RouterScoring::SoftmaxTopK,
    )
    .unwrap();
    let r_gemma4 = MoeRouter::new_gemma4(
        "nan_gemma4",
        weight4,
        vec![1.0, 1.0],
        vec![1.0; 4],
        1e-6,
        dims4,
    )
    .unwrap();

    for level in supported_simd_levels() {
        with_simd_level(level, || {
            let got = route(&r_sig, &[1.0, 0.0]);
            assert_routed_bit_exact(&got, &want_sig, &format!("sig_order {level:?}"));
            assert_routed_bit_exact(
                &legacy_route(&r_sig, &[1.0, 0.0]),
                &want_sig,
                &format!("sig_order legacy {level:?}"),
            );

            let got_nan = route(&r_sig, &[f32::NAN, 0.0]);
            assert_routed_bit_exact(&got_nan, &want_all_nan, &format!("sig_all_nan {level:?}"));
            assert_routed_bit_exact(
                &legacy_route(&r_sig, &[f32::NAN, 0.0]),
                &want_all_nan,
                &format!("sig_all_nan legacy {level:?}"),
            );

            let got_b = route(&r_biased, &[1.0, 0.0]);
            assert_eq!(
                got_b.iter().map(|&(e, _)| e).collect::<Vec<_>>(),
                [3, 1, 0, 2]
            );
            assert_eq!(got_b[2].1.to_bits(), f32::NAN.to_bits());
            assert_eq!(got_b[3].1.to_bits(), f32::NAN.to_bits());
            assert_routed_bit_exact(
                &got_b,
                &legacy_route(&r_biased, &[1.0, 0.0]),
                &format!("biased {level:?}"),
            );

            for (name, r) in [("softmax", &r_softmax), ("gemma4", &r_gemma4)] {
                let got_s = route(r, &[1.0, 0.0]);
                assert_eq!(
                    got_s.iter().map(|&(e, _)| e).collect::<Vec<_>>(),
                    [3, 1, 0, 2],
                    "{name} {level:?}"
                );
                assert_eq!(got_s[2].1.to_bits(), f32::NAN.to_bits());
                assert_eq!(got_s[3].1.to_bits(), f32::NAN.to_bits());

                let got_sn = route(r, &[f32::NAN, 1.0]);
                assert_routed_bit_exact(
                    &got_sn,
                    &[(0, f32::NAN), (1, f32::NAN), (2, f32::NAN), (3, f32::NAN)],
                    &format!("{name}_all_nan {level:?}"),
                );
            }
        });
    }
}

/// Pre-optimization `MoeLayerDispatch::forward_token` reference: sequential shared then routed
/// up->act->down with scalar ReLU² and scalar accumulation.
#[allow(clippy::too_many_arguments)]
fn legacy_forward_token(
    layer: &mut MoeLayerDispatch,
    xn_raw: &[f32],
    xn_rot: &[f32],
    hadamard_blk: usize,
    backend: &PackBackend,
    dev: Option<&Arc<dyn Npu40Device>>,
    mut io: Option<&mut SharedIoArena>,
    timeout_ms: u32,
    dst: &mut [f32],
) {
    let MoeDims {
        hidden: h,
        inter,
        shared_inter: si,
        ..
    } = layer.dims;
    let mut npu_ns = 0u64;
    if let Some(shared) = &layer.shared {
        let mut shared_up_buf = vec![0.0; layer.activation.up_width(si)];
        let mut shared_act_buf = vec![0.0; si];
        match &shared.up {
            SharedExpertUp::SwiGlu(MlpGateUp::Fused(gu)) | SharedExpertUp::Relu2(gu) => {
                run_sharded_proj_timed::<false>(
                    gu,
                    xn_rot,
                    backend,
                    dev,
                    io.as_deref_mut(),
                    timeout_ms,
                    &mut shared_up_buf,
                    &mut npu_ns,
                    None,
                )
                .unwrap();
            }
            SharedExpertUp::SwiGlu(MlpGateUp::Separate { gate, up }) => {
                run_sharded_proj_timed::<false>(
                    gate,
                    xn_rot,
                    backend,
                    dev,
                    io.as_deref_mut(),
                    timeout_ms,
                    &mut shared_up_buf[..si],
                    &mut npu_ns,
                    None,
                )
                .unwrap();
                run_sharded_proj_timed::<false>(
                    up,
                    xn_rot,
                    backend,
                    dev,
                    io.as_deref_mut(),
                    timeout_ms,
                    &mut shared_up_buf[si..],
                    &mut npu_ns,
                    None,
                )
                .unwrap();
            }
        }
        match layer.activation {
            MoeActivation::SwiGlu => {
                let (g, u) = shared_up_buf.split_at(si);
                crate::host_simd::silu_mul_into(g, u, &mut shared_act_buf);
            }
            MoeActivation::Relu2 => {
                for (d, &u) in shared_act_buf.iter_mut().zip(&shared_up_buf) {
                    let r = u.max(0.0);
                    *d = r * r;
                }
            }
            MoeActivation::ClampedGlu
            | MoeActivation::GeluTanh
            | MoeActivation::SwiGluSoftcap { .. } => {
                unreachable!("only SwiGLU and ReLU^2 layers have a shared expert here")
            }
        }
        apply_prep_inplace_timed(
            &mut shared_act_buf,
            hadamard_blk,
            shared.down_smooth_inv.as_deref(),
            None,
        );
        run_sharded_proj_timed::<false>(
            &shared.down_proj,
            &shared_act_buf,
            backend,
            dev,
            io.as_deref_mut(),
            timeout_ms,
            &mut dst[..h],
            &mut npu_ns,
            None,
        )
        .unwrap();
    } else {
        dst[..h].fill(0.0);
    }

    let routed = legacy_route(&layer.router, xn_raw);
    let mut up_in = match layer.activation.padded(h) {
        n if n > h => vec![0.0; n],
        _ => Vec::new(),
    };
    let routed_up_in = if up_in.is_empty() {
        xn_rot
    } else {
        up_in[..h].copy_from_slice(&xn_rot[..h]);
        up_in.as_slice()
    };
    let mut up_buf = vec![0.0; layer.activation.up_width(inter)];
    let mut act_buf = vec![0.0; layer.activation.padded(inter)];
    let mut expert_out = vec![0.0; h];
    for (eid, weight) in routed {
        layer
            .up_bank
            .dispatch_expert(
                eid,
                routed_up_in,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                &mut up_buf,
                &mut npu_ns,
                None,
            )
            .unwrap();
        if let Some(bias) = &layer.bias {
            let n = up_buf.len();
            crate::host_simd::add_inplace(&mut up_buf, &bias.up[eid * n..(eid + 1) * n]);
        }
        match layer.activation {
            MoeActivation::SwiGlu => {
                let (g, u) = up_buf.split_at(inter);
                crate::host_simd::silu_mul_into(g, u, &mut act_buf[..inter]);
            }
            MoeActivation::Relu2 => {
                for (d, &u) in act_buf[..inter].iter_mut().zip(&up_buf) {
                    let r = u.max(0.0);
                    *d = r * r;
                }
            }
            MoeActivation::ClampedGlu
            | MoeActivation::GeluTanh
            | MoeActivation::SwiGluSoftcap { .. } => {
                layer.activation.apply(&mut up_buf, &mut act_buf[..inter]);
            }
        }
        if hadamard_blk > 1 {
            fwht_blocks_inplace(&mut act_buf[..inter], hadamard_blk);
        }
        layer
            .down_bank
            .dispatch_expert(
                eid,
                &act_buf,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                &mut expert_out,
                &mut npu_ns,
                None,
            )
            .unwrap();
        if let Some(bias) = &layer.bias {
            crate::host_simd::add_inplace(&mut expert_out[..h], &bias.down[eid * h..(eid + 1) * h]);
        }
        for (d, &e) in dst[..h].iter_mut().zip(&expert_out) {
            *d += e * weight;
        }
    }
}

fn single_group_layer_pack(
    arch: ArchFamily,
    num_experts: usize,
    top_k: usize,
    shared_inter: usize,
    router_w: &[f32],
    up_max_w_l2: &[f32],
) -> (TempPack, MoeDims) {
    single_group_pack_with_rows(
        arch,
        num_experts,
        top_k,
        shared_inter,
        router_w,
        up_max_w_l2,
        false,
    )
}

fn single_group_pack_with_rows(
    arch: ArchFamily,
    num_experts: usize,
    top_k: usize,
    shared_inter: usize,
    router_w: &[f32],
    up_max_w_l2: &[f32],
    batched: bool,
) -> (TempPack, MoeDims) {
    let swiglu = arch == ArchFamily::MiniCpm5MoE;
    let dims = MoeDims {
        hidden: N,
        num_experts,
        top_k,
        inter: N,
        shared_inter,
    };
    let up_n = if swiglu { 2 * N } else { N };
    let build_bank =
        |prefix: &str, k: usize, n: usize, norms: &[f32]| -> (Value, Vec<SynthEntry>) {
            let weight_bytes = k * n;
            let bank_bytes = weight_bytes / 4;
            let weights = |e: usize| -> Vec<u8> {
                (0..weight_bytes)
                    .map(|i| (((i * 11 + e * 37 + i / 83 * (e + 5)) % 61) as i8 - 30) as u8)
                    .collect()
            };
            let prm = |e: usize| synthetic_gemm_params(n, 28 + (e % 2) as u8);
            let name = |s: &str| format!("{prefix}g0_{s}");
            let gemm = if batched {
                synthetic_global8_expert_rows
            } else {
                synthetic_global8_gemm
            };
            let mut entries = vec![SynthEntry::n40(
                name("tmpl.n40"),
                gemm(k, n, &weights(0), &prm(0), 0.16),
            )];
            for b in 0..4 {
                let slab = (0..num_experts)
                    .flat_map(|e| weights(e)[b * bank_bytes..(b + 1) * bank_bytes].to_vec())
                    .collect();
                entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
            }
            let prm_slab = (0..num_experts).flat_map(prm).collect();
            entries.push(SynthEntry::raw_bytes(name("prm"), prm_slab));
            let scales: Vec<f32> = (0..num_experts)
                .flat_map(|e| (0..n).map(move |i| 0.08 * (1 + (e + i) % 3) as f32))
                .collect();
            entries.push(SynthEntry::tensor(
                name("scales"),
                vec![scales.len() as u64],
                &scales,
            ));
            entries.push(SynthEntry::tensor(
                name("l2"),
                vec![norms.len() as u64],
                norms,
            ));
            let meta = json!({
                "k": k,
                "n": n,
                "groups": [{
                    "bits": 8,
                    "template_n40": name("tmpl.n40"),
                    "expert_ids": (0..num_experts).collect::<Vec<_>>(),
                    "weg_entries": (0..4).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
                    "weg_per_expert_bytes": vec![bank_bytes; 4],
                    "prm_entry": name("prm"),
                    "prm_per_expert_bytes": n / 64 * 512,
                    "out_scales_entry": name("scales"),
                    "out_scales_per_expert": n,
                    "max_w_l2_entry": name("l2"),
                }]
            });
            (meta, entries)
        };
    let down_norms: Vec<f32> = (0..num_experts).map(|e| 700.0 + e as f32).collect();
    let (up, mut entries) = build_bank("layer_00_moe_up_", N, up_n, up_max_w_l2);
    let (down, down_entries) = build_bank("layer_00_moe_down_", N, N, &down_norms);
    entries.extend(down_entries);
    if shared_inter > 0 {
        let up_name = if swiglu {
            "layer_00_shared_gate_up_proj.n40"
        } else {
            "layer_00_shared_up_proj.n40"
        };
        let shared_up_n = if swiglu {
            2 * shared_inter
        } else {
            shared_inter
        };
        let shared_w: Vec<u8> = (0..N * shared_up_n)
            .map(|i| (((i * 13 + 7) % 41) as i8 - 20) as u8)
            .collect();
        entries.push(SynthEntry::n40(
            up_name,
            synthetic_global8_gemm(
                N,
                shared_up_n,
                &shared_w,
                &synthetic_gemm_params(shared_up_n, 28),
                0.16,
            ),
        ));
        let shared_down_w: Vec<u8> = (0..shared_inter * N)
            .map(|i| (((i * 17 + 3) % 41) as i8 - 20) as u8)
            .collect();
        entries.push(SynthEntry::n40(
            "layer_00_shared_down_proj.n40",
            synthetic_global8_gemm(
                shared_inter,
                N,
                &shared_down_w,
                &synthetic_gemm_params(N, 28),
                0.16,
            ),
        ));
    }
    entries.extend([
        SynthEntry::tensor(
            "layer_00_moe_router_w",
            vec![num_experts as u64, N as u64],
            router_w,
        ),
        SynthEntry::config_json(
            "layer_00_moe_meta.json",
            &json!({
                "version": 1,
                "num_experts": dims.num_experts,
                "top_k": dims.top_k,
                "moe_intermediate_size": dims.inter,
                "shared_intermediate_size": dims.shared_inter,
                "routed_scaling_factor": 2.5,
                "norm_topk_prob": true,
                "scoring": "sigmoid_with_bias_top_k",
                "activation": {"kind": if swiglu { "swiglu" } else { "relu2" }},
                "up_bank": up,
                "down_bank": down,
            }),
        ),
    ]);
    let mut features = vec![FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1];
    if batched {
        features.push(FEATURE_VARIANT_IO_V1);
    }
    let pack = write_synthetic_pack_full(
        arch,
        json!({}),
        false,
        None,
        &entries,
        &features,
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    );
    (pack, dims)
}

#[test]
fn group_io_matches_cpu_sim_and_single_dma_for_prompt_and_decode() {
    use crate::pack_llm::tests::weight_reading_gemm_hook_with_rows;

    // The last case selects 0, 4, 1, 5. The two collisions force a second round
    // and a different dispatch order from the order of the weighted additions.
    for (experts, top_k) in [(1, 1), (4, 4), (8, 8), (8, 4)] {
        let mut weights = vec![0.0; experts * N];
        if experts > top_k {
            for (rank, eid) in [0, 4, 1, 5].into_iter().enumerate() {
                weights[eid * N] = 1.0 - rank as f32 * 0.2;
            }
        }
        let mut norms = vec![1.0; experts];
        if experts == 8 {
            norms[1] = 50_000.0;
        }
        let (pack, dims) = single_group_pack_with_rows(
            ArchFamily::NemotronH,
            experts,
            top_k,
            0,
            &weights,
            &norms,
            true,
        );
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let plan = || MoeLayerPlan::read_relu2(&reader, 0, dims, &mut BTreeSet::new()).unwrap();
        let mut sim = MoeLayerDispatch::load(
            &reader,
            plan(),
            &PackBackend::CpuSim,
            None,
            &mut BankAllocator::new(4),
            None,
            true,
        )
        .unwrap();
        let mut sc = MoeScratch::new_relu2(dims);
        let raw = vec![1.0; 8 * N];
        let rotated = lcg_f32_vec(8 * N, 0x4a35, 0.7);
        let mut reference = vec![0.0; 8 * N];
        sim.forward_block::<false>(
            8,
            0,
            &raw,
            &rotated,
            1,
            &PackBackend::CpuSim,
            None,
            None,
            1000,
            &mut sc,
            &mut reference,
            &mut 0,
            None,
            None,
        )
        .unwrap();
        let mut token = vec![0.0; N];
        sim.forward_token::<false>(
            &raw[..N],
            &rotated[..N],
            1,
            &PackBackend::CpuSim,
            None,
            None,
            1000,
            &mut sc,
            &mut token,
            &mut 0,
            None,
        )
        .unwrap();
        let bits = |xs: &[f32]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&token), bits(&reference[..N]));
        assert!(reference.iter().any(|x| x.is_finite() && *x != 0.0));

        for (grouped, poll) in [(false, false), (true, false), (true, true)] {
            let mock = Arc::new(MockDevice::with_strict_dma());
            mock.set_compute_hook(weight_reading_gemm_hook_with_rows(|rows, _| {
                if rows == 1 {
                    1
                } else {
                    mock_prefill::expert_rows()
                }
            }));
            let dev: Arc<dyn Npu40Device> = mock.clone();
            dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
                .unwrap();
            let mut alloc = BankAllocator::new(4);
            let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
            io.set_done_poll(poll);
            let mut layer = with_group_io(grouped, || {
                MoeLayerDispatch::load(
                    &reader,
                    plan(),
                    &PackBackend::Mock,
                    Some(&dev),
                    &mut alloc,
                    Some(&io),
                    true,
                )
            })
            .unwrap();
            for bank in [&layer.up_bank, &layer.down_bank] {
                assert_eq!(bank.lanes.enabled(), grouped && top_k > 1);
            }
            layer.use_row_batches(true);
            assert!(
                MoeLayerDispatch::place_row_batches(
                    std::iter::once(&mut layer),
                    Some(&dev),
                    Some(&io),
                    &mut alloc,
                )
                .unwrap()
            );
            with_program_limit(None, || {
                MoeLayerDispatch::place_programs(
                    std::iter::once(&mut layer),
                    Some(&dev),
                    &mut alloc,
                    false,
                )
            })
            .unwrap();
            for rows in [1, 4, 8] {
                let len = rows * N;
                let (got, stats) = run_grouped_prefill(
                    &mut layer,
                    &raw[..len],
                    &rotated[..len],
                    &dev,
                    &mut io,
                    &mut sc,
                )
                .unwrap();
                assert_eq!(bits(&got), bits(&reference[..len]));
                let calls = [stats.calls_m1, stats.calls_m4, stats.calls_m8];
                assert_eq!(
                    calls,
                    [1, 4, 8].map(|m| if rows == m { top_k as u64 } else { 0 })
                );
                layer
                    .restore_decode_programs(dev.as_ref(), &mut io, None)
                    .unwrap();
                let before = mock.stats();
                let mut got = vec![f32::NAN; N];
                layer
                    .forward_token::<false>(
                        &raw[..N],
                        &rotated[..N],
                        1,
                        &PackBackend::Mock,
                        Some(&dev),
                        Some(&mut io),
                        1000,
                        &mut sc,
                        &mut got,
                        &mut 0,
                        None,
                    )
                    .unwrap();
                assert_eq!(bits(&got), bits(&token));
                let rounds = if grouped { experts / top_k } else { top_k };
                assert_eq!(
                    (mock.stats().dma_reads - before.dma_reads) as usize,
                    2 * rounds
                );
            }
            if grouped && !poll && top_k == 4 && experts == 4 {
                mock.timeout_next_dma();
                let err = io
                    .read_expert_outputs("expert group", 0, top_k * N * 2, |_| {
                        panic!("a failed read must not be consumed")
                    })
                    .unwrap_err();
                assert!(err.to_string().contains("output DMA read failed"), "{err}");
                assert!(io.ensure_usable().is_err());
            }
            dev.unlock_cores(CoreSelection::all()).unwrap();
        }
    }
}

#[test]
fn forward_token_up_first_overlap_matches_legacy_sequential_bit_exact() {
    let cases = [
        (ArchFamily::MiniCpm5MoE, 5usize, 3usize, N, 64usize),
        (ArchFamily::NemotronH, 5, 3, N, 64),
        (ArchFamily::NemotronH, 5, 3, 0, 1),
        // Edge case: single expert (num_experts == 1, top_k == 1).
        (ArchFamily::NemotronH, 1, 1, N, 64),
        (ArchFamily::MiniCpm5MoE, 1, 1, N, 1),
    ];

    for (ci, &(arch, num_experts, top_k, shared_inter, hblk)) in cases.iter().enumerate() {
        let router_w = lcg_f32_vec(num_experts * N, 0x1000 + ci as u64, 0.2);
        let up_norms: Vec<f32> = (0..num_experts).map(|e| 700.0 + e as f32).collect();
        let (pack, dims) =
            single_group_layer_pack(arch, num_experts, top_k, shared_inter, &router_w, &up_norms);
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let read_plan = || {
            if arch == ArchFamily::NemotronH {
                MoeLayerPlan::read_relu2(&reader, 0, dims, &mut BTreeSet::new()).unwrap()
            } else {
                MoeLayerPlan::read(&reader, 0, dims).unwrap()
            }
        };

        let mut xn_peaked = lcg_f32_vec(N, 0x2000 + ci as u64, 0.4);
        xn_peaked[0] = 12.0; // Peak-limited so consecutive up experts share `StagedInputKey`.
        let xn_tie = vec![0.0f32; N];
        let mut xn_nan_raw = xn_peaked.clone();
        xn_nan_raw[3] = f32::NAN;
        let inputs: [(&str, &[f32], &[f32]); 3] = [
            ("random_peaked", &xn_peaked, &xn_peaked),
            ("equal_router_scores", &xn_tie, &xn_peaked),
            ("nan_router_input", &xn_nan_raw, &xn_peaked),
        ];

        // CpuSim comparison.
        let mut alloc = BankAllocator::new(4);
        let mut sim_layer = MoeLayerDispatch::load(
            &reader,
            read_plan(),
            &PackBackend::CpuSim,
            None,
            &mut alloc,
            None,
            true,
        )
        .unwrap();
        let mut sc = if arch == ArchFamily::NemotronH {
            MoeScratch::new_relu2(dims)
        } else {
            MoeScratch::new(dims)
        };
        for &(tag, xn_raw, xn_rot) in &inputs {
            let mut want = vec![0.0; N];
            let mut got = vec![0.0; N];
            legacy_forward_token(
                &mut sim_layer,
                xn_raw,
                xn_rot,
                hblk,
                &PackBackend::CpuSim,
                None,
                None,
                1000,
                &mut want,
            );
            sim_layer
                .forward_token::<false>(
                    xn_raw,
                    xn_rot,
                    hblk,
                    &PackBackend::CpuSim,
                    None,
                    None,
                    1000,
                    &mut sc,
                    &mut got,
                    &mut 0,
                    None,
                )
                .unwrap();
            for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "CpuSim case {ci} {tag}[{j}]: {g} != {w}"
                );
            }
        }

        // MockDevice comparison with both blocking and done_poll (strict_busy_dma = true).
        for poll in [false, true] {
            let mock = Arc::new(MockDevice::new());
            mock.set_exec_model(std::time::Duration::from_micros(200), true);
            mock.set_compute_hook(weight_reading_gemm_hook());
            let dev: Arc<dyn Npu40Device> = mock.clone();
            dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
                .unwrap();
            let mut alloc = BankAllocator::new(4);
            let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
            io.set_done_poll(poll);
            let mut dev_layer = MoeLayerDispatch::load(
                &reader,
                read_plan(),
                &PackBackend::Mock,
                Some(&dev),
                &mut alloc,
                Some(&io),
                true,
            )
            .unwrap();
            for &(tag, xn_raw, xn_rot) in &inputs {
                let mut want = vec![0.0; N];
                let mut got = vec![0.0; N];
                legacy_forward_token(
                    &mut dev_layer,
                    xn_raw,
                    xn_rot,
                    hblk,
                    &PackBackend::Mock,
                    Some(&dev),
                    Some(&mut io),
                    1000,
                    &mut want,
                );
                dev_layer
                    .forward_token::<false>(
                        xn_raw,
                        xn_rot,
                        hblk,
                        &PackBackend::Mock,
                        Some(&dev),
                        Some(&mut io),
                        1000,
                        &mut sc,
                        &mut got,
                        &mut 0,
                        None,
                    )
                    .unwrap();
                for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "Mock(poll={poll}) case {ci} {tag}[{j}]: {g} != {w}"
                    );
                }
            }
            dev_layer.shutdown().unwrap();
            io.shutdown().unwrap();
            dev.unlock_cores(CoreSelection::all()).unwrap();
        }
    }
}

#[test]
fn unproven_expert_streams_load_and_upload_input_for_every_expert() {
    use SyntheticMoeStreamFault::{ControllerStore, RuntimeOffset, UnmodelledOpcode};

    for fault in [
        None,
        Some(ControllerStore),
        Some(RuntimeOffset),
        Some(UnmodelledOpcode),
    ] {
        let (meta, entries) =
            mixed_bank_with_template("", K, N, [8, 8], |k, n, w, p, scale| match fault {
                Some(fault) => synthetic_global8_gemm_with_stream_fault(k, n, w, p, scale, fault),
                None => synthetic_global8_gemm(k, n, w, p, scale),
            });
        let pack = write_pack(&entries);
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let audit = Arc::new(SlotAudit {
            device: MockDevice::with_strict_dma(),
            ..SlotAudit::default()
        });
        audit.device.set_compute_hook(weight_reading_gemm_hook());
        let dev: Arc<dyn Npu40Device> = audit.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
        let (in_phy, _) = io.phys();
        let mut bank = MoeExpertBank::load(
            &reader,
            plan(&reader, &meta, (K, N), 5).unwrap(),
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();

        let mut x = vec![0.25; K];
        x[0] = 12.0; // The peak sets the scale for every expert.
        let mut dst = vec![0.0; N];
        let mut key = None;
        for expert in 0..bank.expert_map.len() {
            audit.events.lock().unwrap().clear();
            key = bank
                .dispatch_expert_with(
                    expert,
                    &x,
                    None,
                    key,
                    true,
                    Some(&dev),
                    Some(&mut io),
                    1000,
                    &mut dst,
                    &mut 0,
                    None,
                    None,
                )
                .unwrap();
            let writes = audit
                .events
                .lock()
                .unwrap()
                .iter()
                .filter(|ev| matches!(ev, SlotEvent::Write { addr, .. } if *addr == in_phy))
                .count();
            assert_eq!(
                writes,
                usize::from(expert == 0 || fault.is_some()),
                "{fault:?}"
            );
            assert_eq!(key.is_some(), fault.is_none(), "{fault:?}");
        }
        drop(bank);
        io.shutdown().unwrap();
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }
}

fn check_input_reuse_refusal(
    good: SyntheticMoeStreamFault,
    bad: SyntheticMoeStreamFault,
    reason: &str,
) -> String {
    let mut variants = [good, bad].into_iter();
    let (meta, entries) = mixed_bank_with_template("", K, N, [8, 8], |k, n, w, p, scale| {
        synthetic_global8_gemm_with_stream_fault(k, n, w, p, scale, variants.next().unwrap())
    });
    let pack = write_pack(&entries);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let plan = plan(&reader, &meta, (K, N), 5).unwrap();
    let good = &plan.groups[0].tmpl;
    let bad = &plan.groups[1].tmpl;
    let words = |a: &[u8], b: &[u8]| {
        assert_eq!(a.len(), b.len());
        a.as_chunks::<8>()
            .0
            .iter()
            .zip(b.as_chunks::<8>().0)
            .filter(|(a, b)| a != b)
            .count()
    };
    assert_eq!(good.inst_blobs.len(), bad.inst_blobs.len());
    assert_eq!(good.boot_blobs.len(), bad.boot_blobs.len());
    assert_eq!(
        good.inst_blobs
            .iter()
            .zip(&bad.inst_blobs)
            .map(|(a, b)| words(&a.raw, &b.raw))
            .chain(
                good.boot_blobs
                    .iter()
                    .zip(&bad.boot_blobs)
                    .map(|(a, b)| words(&a.raw, &b.raw))
            )
            .sum::<usize>(),
        1
    );

    let audit = Arc::new(SlotAudit {
        device: MockDevice::with_strict_dma(),
        ..SlotAudit::default()
    });
    audit.device.set_compute_hook(weight_reading_gemm_hook());
    let dev: Arc<dyn Npu40Device> = audit.clone();
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
        .unwrap();
    let mut alloc = BankAllocator::new(4);
    let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
    let (in_phy, _) = io.phys();
    let mut bank = MoeExpertBank::load(
        &reader,
        plan,
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
        true,
    )
    .unwrap();
    let summary = &bank.input_reuse;
    let refusal = summary.first_refusal.clone().unwrap();
    assert!(refusal.starts_with("g1_tmpl.n40: "), "{refusal}");
    assert!(refusal.contains(reason), "{refusal}");
    assert_eq!(
        (summary.templates_proven, summary.templates_unproven),
        (1, 1)
    );
    assert_eq!((summary.experts_proven, summary.experts_unproven), (3, 2));

    let mut x = vec![0.25; K];
    x[0] = 12.0;
    let mut dst = vec![0.0; N];
    let mut key = None;
    for (expert, writes, keeps) in [
        (4, 1, true),
        (0, 0, true),
        (3, 1, false),
        (1, 1, false),
        (2, 1, true),
        (4, 0, true),
    ] {
        audit.events.lock().unwrap().clear();
        key = bank
            .dispatch_expert_with(
                expert,
                &x,
                None,
                key,
                true,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut dst,
                &mut 0,
                None,
                None,
            )
            .unwrap();
        let actual = audit
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|ev| matches!(ev, SlotEvent::Write { addr, .. } if *addr == in_phy))
            .count();
        assert_eq!(actual, writes, "{refusal} expert {expert}");
        assert_eq!(key.is_some(), keeps, "{refusal} expert {expert}");
    }
    drop(bank);
    io.shutdown().unwrap();
    dev.unlock_cores(CoreSelection::all()).unwrap();
    refusal
}

#[test]
fn parameter_slot_cannot_prove_a_store_address() {
    use SyntheticMoeStreamFault::{ConstantOffset, ParameterOffset};
    check_input_reuse_refusal(ConstantOffset, ParameterOffset, "unknown register");
}

#[test]
fn bank_zero_code_overwrites_refuse_input_reuse() {
    use SyntheticMoeStreamFault::{
        ImemOverlapZeroBanks, ImemOverwrite, OnChipCopy, OnChipCopyZeroBanks,
        UnknownOnChipDestination,
    };
    let reason = "on-chip DMA may write instruction memory";
    check_input_reuse_refusal(OnChipCopy, ImemOverwrite, reason);
    check_input_reuse_refusal(OnChipCopy, UnknownOnChipDestination, reason);
    check_input_reuse_refusal(OnChipCopyZeroBanks, ImemOverlapZeroBanks, reason);
}

#[test]
fn controller_control_words_need_their_compiled_r2() {
    use SyntheticMoeStreamFault::{CompiledControl, DoorbellIntoCode, SyncLength, UnknownDoorbell};
    for fault in [SyncLength, DoorbellIntoCode, UnknownDoorbell] {
        check_input_reuse_refusal(CompiledControl, fault, "unexpected r2");
    }
}

#[test]
fn controller_starts_local_cores_only_through_their_registers() {
    use SyntheticMoeStreamFault::{CompiledControl, StartIntoCode, StartWithLines};
    let reason = "on-chip DMA may write instruction memory";
    check_input_reuse_refusal(CompiledControl, StartIntoCode, reason);
    let reason = "on-chip DMA may start a local core";
    check_input_reuse_refusal(CompiledControl, StartWithLines, reason);
}

#[test]
fn warm_controller_may_not_load_after_a_start() {
    use SyntheticMoeStreamFault::{WarmLoads, WarmStartThenLoads};
    let reason = "on-chip DMA may write instruction memory";
    let refusal = check_input_reuse_refusal(WarmLoads, WarmStartThenLoads, reason);
    assert!(refusal.contains("entry 0"), "{refusal}");
}

#[test]
fn warm_controller_may_skip_all_local_loads_but_not_some() {
    use SyntheticMoeStreamFault::{WarmIntoLoads, WarmRestart};
    let reason = "on-chip DMA may write instruction memory";
    let refusal = check_input_reuse_refusal(WarmRestart, WarmIntoLoads, reason);
    assert!(refusal.contains("entry 0"), "{refusal}");
}

#[test]
fn controller_may_copy_a_table_into_parameter_memory_only() {
    use SyntheticMoeStreamFault::{ParameterTable, ParameterTableIntoCode, ParameterTablePastEnd};
    let reason = "unexpected bank-1 DMA";
    check_input_reuse_refusal(ParameterTable, ParameterTablePastEnd, reason);

    // Loading already refuses a template that copies its parameters into instruction memory.
    let (meta, entries) = mixed_bank_with_template("", K, N, [8, 8], |k, n, w, p, scale| {
        synthetic_global8_gemm_with_stream_fault(k, n, w, p, scale, ParameterTableIntoCode)
    });
    let pack = write_pack(&entries);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let error = plan(&reader, &meta, (K, N), 5).err().unwrap().to_string();
    assert!(error.contains("UnmarkedCode"), "{error}");
}

#[test]
fn controller_copies_a_table_only_from_the_parameters_and_before_a_start() {
    use SyntheticMoeStreamFault::{
        ParameterTable, ParameterTableAfterStart, ParameterTableFromCode,
    };
    for fault in [ParameterTableFromCode, ParameterTableAfterStart] {
        check_input_reuse_refusal(ParameterTable, fault, "unexpected bank-1 DMA");
    }
}

#[test]
fn controller_may_hand_the_runtime_table_to_its_local_cores_before_a_start() {
    use SyntheticMoeStreamFault::{
        RuntimeTable, RuntimeTableAfterStart, RuntimeTableElsewhere, RuntimeTableFromElsewhere,
        RuntimeTableSwapped, RuntimeTableTooLong, RuntimeTableTooShort, RuntimeTableTwoLines,
    };
    for fault in [
        RuntimeTableFromElsewhere,
        RuntimeTableElsewhere,
        RuntimeTableTooShort,
        RuntimeTableTooLong,
        RuntimeTableTwoLines,
        RuntimeTableSwapped,
        RuntimeTableAfterStart,
    ] {
        check_input_reuse_refusal(RuntimeTable, fault, "unexpected bank-1 DMA");
    }
}

#[test]
fn controller_starts_all_four_local_cores_in_full() {
    use SyntheticMoeStreamFault::{CompiledControl, StartIncomplete, StartOutOfOrder};
    let reason = "not started with 8, 1 and 0";
    check_input_reuse_refusal(CompiledControl, StartOutOfOrder, reason);
    let reason = "does not complete the start";
    check_input_reuse_refusal(CompiledControl, StartIncomplete, reason);
}

#[test]
fn up_input_reuse_load_counts_include_bootstrap_and_cold_controller_refusals() {
    use SyntheticMoeStreamFault::{BootstrapStore, CheckedStores, ColdControllerStore};
    let reason = check_input_reuse_refusal(CheckedStores, BootstrapStore, "leaves output");
    assert!(reason.contains("bootstrap 0"), "{reason}");
    let reason = check_input_reuse_refusal(CheckedStores, ColdControllerStore, "leaves output");
    assert!(reason.contains("entry 8"), "{reason}");
}

#[test]
fn zero_length_or_zero_lines_cannot_prove_a_store() {
    use SyntheticMoeStreamFault::{CheckedStores, ZeroLengthStore, ZeroLinesStore};
    for fault in [ZeroLengthStore, ZeroLinesStore] {
        check_input_reuse_refusal(CheckedStores, fault, "zero transfer length in DDR store");
    }
}

#[test]
fn up_first_reuses_staged_input_dma_and_reuploads_when_key_changes() {
    let num_experts = 5usize;
    let top_k = 3usize;
    let router_w = lcg_f32_vec(num_experts * N, 0x9000, 0.25);
    let up_norms: Vec<f32> = (0..num_experts).map(|e| 2000.0 + e as f32 * 50.0).collect();
    let (pack, dims) = single_group_layer_pack(
        ArchFamily::MiniCpm5MoE,
        num_experts,
        top_k,
        N,
        &router_w,
        &up_norms,
    );
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let plan = MoeLayerPlan::read(&reader, 0, dims).unwrap();

    let audit = Arc::new(SlotAudit {
        device: MockDevice::with_strict_dma(),
        ..SlotAudit::default()
    });
    audit
        .device
        .set_exec_model(std::time::Duration::from_micros(200), true);
    audit.device.set_compute_hook(weight_reading_gemm_hook());
    let dev: Arc<dyn Npu40Device> = audit.clone();
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
        .unwrap();
    let mut alloc = BankAllocator::new(4);
    let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
    io.set_done_poll(true);
    let (in_phy, _) = io.phys();
    let mut layer = MoeLayerDispatch::load(
        &reader,
        plan,
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
        true,
    )
    .unwrap();
    let mut sc = MoeScratch::new(dims);

    let count_in_writes = |audit: &SlotAudit| -> usize {
        audit
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|ev| matches!(ev, SlotEvent::Write { addr, .. } if *addr == in_phy))
            .count()
    };

    // 1. Peak-limited input (`amax / 32767 >> guard_min`): all 3 routed `up` experts produce the
    //    exact same `StagedInputKey`, so `in_phy` is written once for `shared_up`, once for all 3
    //    routed `up` experts combined, once for `shared_down`, and 3 times for routed `down` = 6
    //    writes (2 redundant input DMAs eliminated).
    let mut xn_peaked = lcg_f32_vec(N, 0x9100, 0.25);
    xn_peaked[0] = 12.0;
    let mut want = vec![0.0; N];
    legacy_forward_token(
        &mut layer,
        &xn_peaked,
        &xn_peaked,
        64,
        &PackBackend::Mock,
        Some(&dev),
        Some(&mut io),
        1000,
        &mut want,
    );
    audit.events.lock().unwrap().clear();
    let mut got = vec![0.0; N];
    layer
        .forward_token::<false>(
            &xn_peaked,
            &xn_peaked,
            64,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut sc,
            &mut got,
            &mut 0,
            None,
        )
        .unwrap();
    assert_eq!(count_in_writes(&audit), 1 + 1 + 1 + top_k);
    let down = &layer.down_bank;
    assert_eq!(
        down.input_reuse.templates_proven + down.input_reuse.templates_unproven,
        0
    );
    for (index, group) in down.groups.iter().enumerate() {
        let ExpertStore::Device(store) = &group.store else {
            panic!("device store");
        };
        assert!(store.reusable_inputs.is_empty());
        let t = &group.tmpl;
        t.prove_input_reuse(&[], t.out_compiled).unwrap();
        for &(i, slot) in &down.expert_map {
            if i == index {
                t.prove_input_reuse(
                    &store
                        .slabs
                        .redirects(t, slot, store.slabs.inst_addr(), io.phys()),
                    io.phys().1,
                )
                .unwrap();
            }
        }
    }
    assert!(
        !io.has_staged_input_copy(),
        "the last down projection keeps no copy"
    );
    for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "peaked[{j}]: {g} != {w}");
    }

    // 2. Guard-limited uniform input (`guard_min > amax / 32767`): each expert's distinct
    //    `max_w_l2` produces a distinct `dyn_in`, so every `up` expert re-quantizes and re-uploads
    //    `in_phy` (8 writes total) while staying bit-for-bit identical to the legacy path.
    let xn_guard = vec![1.0f32; N];
    legacy_forward_token(
        &mut layer,
        &xn_peaked,
        &xn_guard,
        64,
        &PackBackend::Mock,
        Some(&dev),
        Some(&mut io),
        1000,
        &mut want,
    );
    audit.events.lock().unwrap().clear();
    layer
        .forward_token::<false>(
            &xn_peaked,
            &xn_guard,
            64,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut sc,
            &mut got,
            &mut 0,
            None,
        )
        .unwrap();
    assert_eq!(count_in_writes(&audit), 1 + top_k + 1 + top_k);
    for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "guard[{j}]: {g} != {w}");
    }

    layer.shutdown().unwrap();
    io.shutdown().unwrap();
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

/// Covers paths not exercised by the fused single-group fixture: separate `shared_gate_proj` +
/// `shared_up_proj`, `shared_down_in_smooth_inv`, and a non-read-only expert template
/// (`writable_slot = true`) where input reuse must stay off while matching legacy bit-for-bit.
#[test]
fn forward_token_separate_shared_smooth_inv_and_non_readonly_template_match_legacy_bit_exact() {
    let num_experts = 5usize;
    let top_k = 3usize;
    let dims = MoeDims {
        hidden: N,
        num_experts,
        top_k,
        inter: N,
        shared_inter: N,
    };
    let router_w = lcg_f32_vec(num_experts * N, 0xa100, 0.2);
    let smooth_inv: Vec<f32> = (0..N).map(|i| 0.5 + (i % 7) as f32 * 0.125).collect();

    // 1. Separate shared gate/up projections + `shared_down_in_smooth_inv` (CpuSim & Mock).
    {
        let (up, mut entries) =
            mixed_bank("layer_00_moe_up_", N, 2 * N, [8, 8], synthetic_global8_gemm);
        let (down, down_entries) =
            mixed_bank("layer_00_moe_down_", N, N, [8, 8], synthetic_global8_gemm);
        entries.extend(down_entries);
        let mk_shared = |seed: usize| -> Vec<u8> {
            let w: Vec<u8> = (0..N * N)
                .map(|i| (((i * (13 + seed) + 7) % 41) as i8 - 20) as u8)
                .collect();
            synthetic_global8_gemm(N, N, &w, &synthetic_gemm_params(N, 28), 0.16)
        };
        entries.extend([
            SynthEntry::n40("layer_00_shared_gate_proj.n40", mk_shared(0)),
            SynthEntry::n40("layer_00_shared_up_proj.n40", mk_shared(1)),
            SynthEntry::n40("layer_00_shared_down_proj.n40", mk_shared(2)),
            SynthEntry::tensor(
                "layer_00_shared_down_in_smooth_inv",
                vec![N as u64],
                &smooth_inv,
            ),
            SynthEntry::tensor(
                "layer_00_moe_router_w",
                vec![num_experts as u64, N as u64],
                &router_w,
            ),
            SynthEntry::config_json(
                "layer_00_moe_meta.json",
                &json!({
                    "version": 1,
                    "num_experts": dims.num_experts,
                    "top_k": dims.top_k,
                    "moe_intermediate_size": dims.inter,
                    "shared_intermediate_size": dims.shared_inter,
                    "routed_scaling_factor": 2.5,
                    "norm_topk_prob": true,
                    "scoring": "sigmoid_with_bias_top_k",
                    "activation": {"kind": "swiglu"},
                    "up_bank": up,
                    "down_bank": down,
                }),
            ),
        ]);
        let pack = write_synthetic_pack_full(
            ArchFamily::MiniCpm5MoE,
            json!({}),
            false,
            None,
            &entries,
            &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
            FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
        );
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let mut xn = lcg_f32_vec(N, 0xa200, 0.3);
        xn[0] = 12.0;

        let mut sim_layer = MoeLayerDispatch::load(
            &reader,
            MoeLayerPlan::read(&reader, 0, dims).unwrap(),
            &PackBackend::CpuSim,
            None,
            &mut BankAllocator::new(4),
            None,
            true,
        )
        .unwrap();
        let mut sc = MoeScratch::new(dims);
        let mut want = vec![0.0; N];
        let mut got = vec![0.0; N];
        legacy_forward_token(
            &mut sim_layer,
            &xn,
            &xn,
            64,
            &PackBackend::CpuSim,
            None,
            None,
            1000,
            &mut want,
        );
        sim_layer
            .forward_token::<false>(
                &xn,
                &xn,
                64,
                &PackBackend::CpuSim,
                None,
                None,
                1000,
                &mut sc,
                &mut got,
                &mut 0,
                None,
            )
            .unwrap();
        for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "separate CpuSim[{j}]: {g} != {w}");
        }

        for poll in [false, true] {
            let mock = Arc::new(MockDevice::new());
            mock.set_exec_model(std::time::Duration::from_micros(200), true);
            mock.set_compute_hook(weight_reading_gemm_hook());
            let dev: Arc<dyn Npu40Device> = mock.clone();
            dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
                .unwrap();
            let mut alloc = BankAllocator::new(4);
            let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
            io.set_done_poll(poll);
            let mut dev_layer = MoeLayerDispatch::load(
                &reader,
                MoeLayerPlan::read(&reader, 0, dims).unwrap(),
                &PackBackend::Mock,
                Some(&dev),
                &mut alloc,
                Some(&io),
                true,
            )
            .unwrap();
            let mut want_m = vec![0.0; N];
            let mut got_m = vec![0.0; N];
            legacy_forward_token(
                &mut dev_layer,
                &xn,
                &xn,
                64,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut want_m,
            );
            dev_layer
                .forward_token::<false>(
                    &xn,
                    &xn,
                    64,
                    &PackBackend::Mock,
                    Some(&dev),
                    Some(&mut io),
                    1000,
                    &mut sc,
                    &mut got_m,
                    &mut 0,
                    None,
                )
                .unwrap();
            for (j, (&g, &w)) in got_m.iter().zip(&want_m).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "separate Mock(poll={poll})[{j}]: {g} != {w}"
                );
            }
            dev_layer.shutdown().unwrap();
            io.shutdown().unwrap();
            dev.unlock_cores(CoreSelection::all()).unwrap();
        }
    }

    // 2. A template that writes to the instruction slot cannot keep an input key.
    //    must never reuse `in_phy` (stages every up expert) and must stay bit-exact.
    {
        let (pack, dims_m) = mixed_layer_pack(ArchFamily::MiniCpm5MoE, true);
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let audit = Arc::new(SlotAudit {
            device: MockDevice::with_strict_dma(),
            ..SlotAudit::default()
        });
        audit
            .device
            .set_exec_model(std::time::Duration::from_micros(200), true);
        audit.device.set_compute_hook(weight_reading_gemm_hook());
        let dev: Arc<dyn Npu40Device> = audit.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
        io.set_done_poll(true);
        let (in_phy, _) = io.phys();
        let mut layer = MoeLayerDispatch::load(
            &reader,
            MoeLayerPlan::read(&reader, 0, dims_m).unwrap(),
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        assert!(
            layer
                .up_bank
                .groups
                .iter()
                .all(|g| g.tmpl.prove_input_reuse(&[], g.tmpl.out_compiled).is_err())
        );

        let mut xn = lcg_f32_vec(N, 0xa300, 0.25);
        xn[0] = 12.0;
        let mut want = vec![0.0; N];
        let mut got = vec![0.0; N];
        let mut sc = MoeScratch::new(dims_m);
        legacy_forward_token(
            &mut layer,
            &xn,
            &xn,
            64,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut want,
        );
        audit.events.lock().unwrap().clear();
        layer
            .forward_token::<false>(
                &xn,
                &xn,
                64,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut sc,
                &mut got,
                &mut 0,
                None,
            )
            .unwrap();
        let in_writes = audit
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|ev| matches!(ev, SlotEvent::Write { addr, .. } if *addr == in_phy))
            .count();
        // shared_up (1) + every routed up (top_k, no reuse) + shared_down (1) + routed down (top_k).
        assert_eq!(in_writes, 1 + dims_m.top_k + 1 + dims_m.top_k);
        for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "writable_slot[{j}]: {g} != {w}");
        }
        layer.shutdown().unwrap();
        io.shutdown().unwrap();
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChainPackMode {
    None,
    Valid,
    Broken,
}

/// Tiny two-layer MiniCPM5-MoE pack (`top_k = 6`, `num_experts = 8`) with optional `chain2` and
/// `chain4` templates in `layer_01_moe_meta.json`.
fn tiny_minicpm5_chain_pack(with_chains: bool) -> TempPack {
    tiny_minicpm5_prefill_pack(with_chains, false)
}

pub(crate) fn tiny_minicpm5_prefill_pack(with_chains: bool, wide: bool) -> TempPack {
    let mode = if with_chains {
        ChainPackMode::Valid
    } else {
        ChainPackMode::None
    };
    write_tiny_minicpm5_pack(mode, wide)
}

fn tiny_minicpm5_chain_pack_mode(chain_mode: ChainPackMode) -> TempPack {
    write_tiny_minicpm5_pack(chain_mode, false)
}

fn write_tiny_minicpm5_pack(chain_mode: ChainPackMode, wide: bool) -> TempPack {
    const H: usize = 512;
    const INTER: usize = 256;
    const VOCAB: usize = 512;
    const HEAD_DIM: usize = 64;
    const HEADS: usize = 3;
    const KV_HEADS: usize = 1;
    const EXPERTS: usize = 8;
    const TOP_K: usize = 6;
    const HADAMARD: usize = 64;
    const OUT_SCALE: f32 = 0.16;
    const SHIFT: u8 = 28;

    let weights = |k: usize, n: usize, seed: usize| -> Vec<u8> {
        let mut s = seed as u64 * 0x9e37_79b9 + 1;
        (0..k * n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((s >> 40) % 61) as i8 - 30) as u8
            })
            .collect()
    };
    let gemm = |name: &str, k: usize, n: usize, seed: usize| -> SynthEntry {
        let n40 = synthetic_global8_gemm(
            k,
            n,
            &weights(k, n, seed),
            &synthetic_gemm_params(n, SHIFT),
            OUT_SCALE,
        );
        SynthEntry::n40(name, n40)
    };
    let expert_bank = |role: &str,
                       k: usize,
                       n: usize,
                       seed: usize,
                       shared_input: bool,
                       base_l2: f32| {
        let name = |s: &str| format!("layer_01_moe_{role}_g0_{s}");
        let per = k * n / 4;
        let all: Vec<Vec<u8>> = (0..EXPERTS).map(|e| weights(k, n, seed + e)).collect();
        let prm0 = synthetic_gemm_params(n, SHIFT);
        let mut entries = vec![SynthEntry::n40(
            name("tmpl.n40"),
            synthetic_global8_gemm(k, n, &all[0], &prm0, OUT_SCALE),
        )];
        let mut chains_json = Vec::new();
        if chain_mode != ChainPackMode::None {
            for chain_len in [2usize, 4usize] {
                let cname = name(&format!("chain{chain_len}.n40"));
                let n40 = match (chain_mode, shared_input, chain_len) {
                    (ChainPackMode::Broken, true, 2usize) => synthetic_global8_gemm_chain_custom(
                        k,
                        n,
                        chain_len,
                        shared_input,
                        &all[0],
                        &prm0,
                        OUT_SCALE,
                        Some("up"),
                        Some(chain_len),
                        64u32,
                    ),
                    (ChainPackMode::Broken, false, 2usize) => synthetic_global8_gemm_chain_custom(
                        k,
                        n,
                        chain_len,
                        shared_input,
                        &all[0],
                        &prm0,
                        OUT_SCALE,
                        Some("up"),
                        Some(chain_len),
                        0u32,
                    ),
                    (ChainPackMode::Broken, false, 4usize) => synthetic_global8_gemm_chain_custom(
                        k,
                        n,
                        chain_len,
                        shared_input,
                        &all[0],
                        &prm0,
                        OUT_SCALE,
                        Some("down"),
                        Some(2usize),
                        0u32,
                    ),
                    _ => synthetic_global8_gemm_chain(
                        k,
                        n,
                        chain_len,
                        shared_input,
                        &all[0],
                        &prm0,
                        OUT_SCALE,
                    ),
                };
                entries.push(SynthEntry::n40(cname.clone(), n40));
                chains_json.push(json!({
                    "experts": chain_len,
                    "template_n40": cname,
                }));
            }
        }
        for b in 0..4 {
            let slab = all
                .iter()
                .flat_map(|w| w[b * per..(b + 1) * per].to_vec())
                .collect();
            entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
        }
        let prm_slab: Vec<u8> = (0..EXPERTS)
            .flat_map(|e| synthetic_gemm_params(n, SHIFT + (e % 2) as u8))
            .collect();
        entries.push(SynthEntry::raw_bytes(name("prm"), prm_slab));
        let scales: Vec<f32> = (0..EXPERTS)
            .map(|e| OUT_SCALE * (0.85 + 0.05 * (e % 4) as f32))
            .collect();
        entries.push(SynthEntry::tensor(
            name("out_scales"),
            vec![EXPERTS as u64],
            &scales,
        ));
        let l2s: Vec<f32> = (0..EXPERTS).map(|e| base_l2 + e as f32 * 5.0).collect();
        entries.push(SynthEntry::tensor(
            name("max_w_l2"),
            vec![EXPERTS as u64],
            &l2s,
        ));
        let mut group = json!({
            "bits": 8,
            "template_n40": name("tmpl.n40"),
            "expert_ids": (0..EXPERTS).collect::<Vec<_>>(),
            "weg_entries": (0..4).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
            "weg_per_expert_bytes": vec![per; 4],
            "prm_entry": name("prm"),
            "prm_per_expert_bytes": n / 64 * 512,
            "out_scales_entry": name("out_scales"),
            "out_scales_per_expert": 1,
            "max_w_l2_entry": name("max_w_l2"),
        });
        if chain_mode != ChainPackMode::None {
            group["chains"] = Value::Array(chains_json);
        }
        (json!({"k": k, "n": n, "groups": [group]}), entries)
    };

    let config = json!({
        "architectures": ["MiniCPM5MoEForCausalLM"], "model_type": "minicpm5_moe",
        "hidden_act": "silu", "hidden_size": H, "intermediate_size": INTER,
        "moe_intermediate_size": INTER, "num_hidden_layers": 2, "first_k_dense_replace": 1,
        "n_routed_experts": EXPERTS, "num_experts_per_tok": TOP_K, "n_shared_experts": 1,
        "routed_scaling_factor": 3.66, "use_gated_attention": true, "rope_scaling": null,
        "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
        "vocab_size": VOCAB, "rope_theta": 5_000_000.0, "rms_norm_eps": 1e-6,
        "bos_token_id": 0, "eos_token_id": [],
    });
    let (up_bank, up) = expert_bank("gate_up", H, 2 * INTER, 100, true, 100.0);
    let (down_bank, down) = expert_bank("down", INTER, H, 200, false, 700.0);
    let moe_meta = json!({
        "version": 1, "num_experts": EXPERTS, "top_k": TOP_K,
        "moe_intermediate_size": INTER, "shared_intermediate_size": INTER,
        "routed_scaling_factor": 3.66, "norm_topk_prob": true,
        "scoring": "sigmoid_with_bias_top_k", "activation": {"kind": "swiglu"},
        "up_bank": up_bank, "down_bank": down_bank,
    });

    let wave =
        |len: usize, f: f32| -> Vec<f32> { (0..len).map(|i| (i as f32 * f).sin() * 0.5).collect() };
    let router: Vec<f32> = wave(EXPERTS * H, 0.71).iter().map(|w| w * 0.2).collect();
    let h = H as u64;
    let q_dim = HEADS * HEAD_DIM;
    let qkv = q_dim * 2 + 2 * KV_HEADS * HEAD_DIM;
    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![VOCAB as u64, h],
            &wave(VOCAB * H, 0.013),
        ),
        SynthEntry::tensor("final_norm", vec![h], &[1.0; H]),
        gemm("lm_head.n40", H, VOCAB, 1),
        gemm("layer_00_gate_up_proj.n40", H, 2 * INTER, 2),
        gemm("layer_00_down_proj.n40", INTER, H, 3),
        SynthEntry::tensor("layer_01_moe_router_w", vec![EXPERTS as u64, h], &router),
        SynthEntry::tensor(
            "layer_01_moe_router_bias",
            vec![EXPERTS as u64],
            &[0.02, -0.03, 0.01, 0.0, -0.01, 0.03, -0.02, 0.015],
        ),
        gemm("layer_01_shared_gate_up_proj.n40", H, 2 * INTER, 4),
        gemm("layer_01_shared_down_proj.n40", INTER, H, 5),
        SynthEntry::config_json("layer_01_moe_meta.json", &moe_meta),
    ];
    for l in 0..2 {
        let name = |s: &str| format!("layer_{l:02}_{s}");
        entries.extend([
            SynthEntry::tensor(name("input_layernorm"), vec![h], &[1.0; H]),
            SynthEntry::tensor(name("post_attention_layernorm"), vec![h], &[1.0; H]),
            gemm(&name("qkv_proj.n40"), H, qkv, 10 + l),
            gemm(&name("o_proj.n40"), q_dim, H, 20 + l),
        ]);
    }
    entries.extend(up);
    entries.extend(down);
    let mut features = vec![FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1];
    if wide {
        features.push(FEATURE_VARIANT_IO_V1);
        mock_prefill::add_layer_prefill_programs(&mut entries);
    }
    write_synthetic_pack_full(
        ArchFamily::MiniCpm5MoE,
        config,
        true,
        Some(&SynthEntry::tensor(
            "hadamard_max_block",
            vec![1],
            &[HADAMARD as f32],
        )),
        &entries,
        &features,
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    )
}

fn load_pack_on_mock(mock: &Arc<MockDevice>, pack: &TempPack) -> PackLlmRunner {
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let runner = PackLlmRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::Mock,
            max_seq_len: 16,
            dispatch_stats: true,
            ..PackLlmOptions::default()
        },
    );
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
    runner.unwrap()
}

/// A tiny pack with chain templates produces bit-for-bit identical logits to the same pack without
/// chains in `--cpu-sim` and on the mock device (including multi-group ordering and guard-limited
/// inputs where `up` experts with distinct `max_w_l2` must not share one quantized input).
#[test]
fn tiny_pack_with_chains_matches_without_chains_in_cpu_sim_and_mock() {
    const PROMPT: [u32; 5] = [2, 77, 130, 401, 9];
    let pack_plain = tiny_minicpm5_chain_pack(false);
    let pack_chain = tiny_minicpm5_chain_pack(true);

    let load_sim = |pack: &TempPack| {
        PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        )
        .unwrap()
    };

    let want = load_sim(&pack_plain).eval_prompt_logits(&PROMPT).unwrap();
    let got_sim = with_moe_chain(true, || {
        load_sim(&pack_chain).eval_prompt_logits(&PROMPT).unwrap()
    });
    let got_sim_off = with_moe_chain(false, || {
        load_sim(&pack_chain).eval_prompt_logits(&PROMPT).unwrap()
    });
    assert_eq!(want.len(), PROMPT.len() * 512);
    assert!(want.iter().all(|v| v.is_finite()));
    for (i, (&g, &w)) in got_sim.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "cpu-sim chained[{i}]: {g} != {w}");
    }
    for (i, (&g, &w)) in got_sim_off.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "cpu-sim chain=0[{i}]: {g} != {w}");
    }

    // Mock device with chains enabled: identical logits, reduced decode dispatches (4+2 per bank),
    // and clean unpin/free on shutdown.
    let mock = Arc::new(MockDevice::with_strict_dma());
    mock.set_exec_model(std::time::Duration::from_micros(200), true);
    let mut runner = with_moe_chain(true, || load_pack_on_mock(&mock, &pack_chain));
    mock.set_compute_hook(weight_reading_gemm_hook());
    let got_mock = runner.eval_prompt_logits(&PROMPT).unwrap();
    for (i, (&g, &w)) in got_mock.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "mock chained[{i}]: {g} != {w}");
    }
    let report = runner.generate_ids(&PROMPT, 4, false).unwrap();
    assert_eq!(report.generated_ids.len(), 4);
    // Per token: 9 static projections + 2 up chains (4+2) + 2 down chains (4+2) = 13 dispatches.
    assert_eq!(report.dispatch.unwrap().decode.dispatches, 3 * 13);
    runner.shutdown().unwrap();
    let stats = mock.stats();
    assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
    drop(runner);
    assert_eq!(mock.active_ddr_allocations(), 0);

    // Multi-group layer (groups [4, 0, 2, 6, 7] and [3, 1, 5], top_k = 6) with chain2/chain4:
    // verifies both peak-limited chaining and guard-limited `up` splitting, and exact `routed`
    // accumulation order into `dst` on CpuSim and MockDevice.
    let num_experts = 8usize;
    let top_k = 6usize;
    let dims = MoeDims {
        hidden: N,
        num_experts,
        top_k,
        inter: N,
        shared_inter: N,
    };
    let build_two_group_chain_bank = |prefix: &str, k: usize, n: usize, shared_input: bool| {
        let mut entries = Vec::new();
        let mut groups = Vec::new();
        let weight_bytes = k * n;
        let bank_bytes = weight_bytes / 4;
        for (g, ids) in [vec![4usize, 0, 2, 6, 7], vec![3, 1, 5]]
            .into_iter()
            .enumerate()
        {
            let name = |s: &str| format!("{prefix}g{g}_{s}");
            let weights = |e: usize| -> Vec<u8> {
                (0..weight_bytes)
                    .map(|i| (((i * 11 + e * 37 + i / 83 * (e + 5)) % 61) as i8 - 30) as u8)
                    .collect()
            };
            let prm = |e: usize| synthetic_gemm_params(n, 28 + (e % 2) as u8);
            let w0 = weights(ids[0]);
            let p0 = prm(ids[0]);
            entries.push(SynthEntry::n40(
                name("tmpl.n40"),
                synthetic_global8_gemm(k, n, &w0, &p0, 0.16),
            ));
            let mut chains = Vec::new();
            for clen in [2usize, 4] {
                let cname = name(&format!("chain{clen}.n40"));
                entries.push(SynthEntry::n40(
                    cname.clone(),
                    synthetic_global8_gemm_chain(k, n, clen, shared_input, &w0, &p0, 0.16),
                ));
                chains.push(json!({"experts": clen, "template_n40": cname}));
            }
            for b in 0..4 {
                let slab = ids
                    .iter()
                    .flat_map(|&e| weights(e)[b * bank_bytes..(b + 1) * bank_bytes].to_vec())
                    .collect();
                entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
            }
            let prm_slab: Vec<u8> = ids.iter().flat_map(|&e| prm(e)).collect();
            entries.push(SynthEntry::raw_bytes(name("prm"), prm_slab));
            let scales: Vec<f32> = ids
                .iter()
                .flat_map(|&e| (0..n).map(move |i| 0.08 * (1 + (e + i) % 3) as f32))
                .collect();
            entries.push(SynthEntry::tensor(
                name("scales"),
                vec![scales.len() as u64],
                &scales,
            ));
            let l2s: Vec<f32> = ids.iter().map(|&e| 2000.0 + e as f32 * 50.0).collect();
            entries.push(SynthEntry::tensor(name("l2"), vec![l2s.len() as u64], &l2s));
            groups.push(json!({
                "bits": 8,
                "template_n40": name("tmpl.n40"),
                "expert_ids": ids,
                "weg_entries": (0..4).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
                "weg_per_expert_bytes": vec![bank_bytes; 4],
                "prm_entry": name("prm"),
                "prm_per_expert_bytes": n / 64 * 512,
                "out_scales_entry": name("scales"),
                "out_scales_per_expert": n,
                "max_w_l2_entry": name("l2"),
                "chains": chains,
            }));
        }
        (json!({"k": k, "n": n, "groups": groups}), entries)
    };
    let (up, mut entries) = build_two_group_chain_bank("layer_00_moe_up_", N, 2 * N, true);
    let (down, down_entries) = build_two_group_chain_bank("layer_00_moe_down_", N, N, false);
    entries.extend(down_entries);
    let mk_shared = |k: usize, n: usize, seed: usize| {
        let w: Vec<u8> = (0..k * n)
            .map(|i| (((i * (13 + seed) + 7) % 41) as i8 - 20) as u8)
            .collect();
        synthetic_global8_gemm(k, n, &w, &synthetic_gemm_params(n, 28), 0.16)
    };
    let router_w = lcg_f32_vec(num_experts * N, 0xcafe, 0.25);
    entries.extend([
        SynthEntry::n40("layer_00_shared_gate_up_proj.n40", mk_shared(N, 2 * N, 0)),
        SynthEntry::n40("layer_00_shared_down_proj.n40", mk_shared(N, N, 1)),
        SynthEntry::tensor(
            "layer_00_moe_router_w",
            vec![num_experts as u64, N as u64],
            &router_w,
        ),
        SynthEntry::config_json(
            "layer_00_moe_meta.json",
            &json!({
                "version": 1,
                "num_experts": dims.num_experts,
                "top_k": dims.top_k,
                "moe_intermediate_size": dims.inter,
                "shared_intermediate_size": dims.shared_inter,
                "routed_scaling_factor": 2.5,
                "norm_topk_prob": true,
                "scoring": "sigmoid_with_bias_top_k",
                "activation": {"kind": "swiglu"},
                "up_bank": up,
                "down_bank": down,
            }),
        ),
    ]);
    let mg_pack = write_pack(&entries);
    let reader = N40PackArchive::open(&mg_pack.0).unwrap();
    let mut xn_peaked = lcg_f32_vec(N, 0xbeef, 0.25);
    xn_peaked[0] = 12.0;
    let xn_guard = vec![1.0f32; N];

    let mut sim_layer = with_moe_chain(true, || {
        MoeLayerDispatch::load(
            &reader,
            MoeLayerPlan::read(&reader, 0, dims).unwrap(),
            &PackBackend::CpuSim,
            None,
            &mut BankAllocator::new(4),
            None,
            true,
        )
        .unwrap()
    });
    let mut sc = MoeScratch::new(dims);
    for (tag, xn_rot) in [("peaked", &xn_peaked), ("guard", &xn_guard)] {
        let mut want = vec![0.0; N];
        let mut got = vec![0.0; N];
        legacy_forward_token(
            &mut sim_layer,
            &xn_peaked,
            xn_rot,
            64,
            &PackBackend::CpuSim,
            None,
            None,
            1000,
            &mut want,
        );
        sim_layer
            .forward_token::<false>(
                &xn_peaked,
                xn_rot,
                64,
                &PackBackend::CpuSim,
                None,
                None,
                1000,
                &mut sc,
                &mut got,
                &mut 0,
                None,
            )
            .unwrap();
        for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "mg CpuSim {tag}[{j}]: {g} != {w}");
        }
    }

    let mock_mg = Arc::new(MockDevice::with_strict_dma());
    mock_mg.set_exec_model(std::time::Duration::from_micros(200), true);
    mock_mg.set_compute_hook(weight_reading_gemm_hook());
    let dev: Arc<dyn Npu40Device> = mock_mg.clone();
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
        .unwrap();
    let mut alloc = BankAllocator::new(4);
    let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
    io.set_done_poll(true);
    let mut dev_layer = with_moe_chain(true, || {
        MoeLayerDispatch::load(
            &reader,
            MoeLayerPlan::read(&reader, 0, dims).unwrap(),
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap()
    });
    for (tag, xn_rot) in [("peaked", &xn_peaked), ("guard", &xn_guard)] {
        let mut want = vec![0.0; N];
        let mut got = vec![0.0; N];
        legacy_forward_token(
            &mut dev_layer,
            &xn_peaked,
            xn_rot,
            64,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut want,
        );
        dev_layer
            .forward_token::<false>(
                &xn_peaked,
                xn_rot,
                64,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut sc,
                &mut got,
                &mut 0,
                None,
            )
            .unwrap();
        assert!(!io.has_staged_input_copy());
        for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "mg Mock {tag}[{j}]: {g} != {w}");
        }
    }
    dev_layer.shutdown().unwrap();
    io.shutdown().unwrap();
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

/// A pack whose metadata omits `"chains"` keeps the exact same mock dispatch count as today, and
/// `NPU40_MOE_CHAIN=0` turns chains off on a pack that declares them.
#[test]
fn meta_without_chains_keeps_same_mock_dispatch_count() {
    const PROMPT: [u32; 5] = [2, 77, 130, 401, 9];

    assert!(moe_chain_enabled_from(None));
    assert!(moe_chain_enabled_from(Some("1")));
    assert!(!moe_chain_enabled_from(Some("0")));
    assert!(!moe_chain_enabled_from(Some("off")));

    // Published-format metadata without `"chains"` (`top_k = 2`): 13 dispatches per decode token.
    let legacy_pack = synthetic_moe_pack();
    let mock = Arc::new(MockDevice::new());
    mock.set_exec_model(std::time::Duration::from_micros(200), true);
    let mut runner = with_moe_chain(true, || load_pack_on_mock(&mock, &legacy_pack));
    mock.set_compute_hook(weight_reading_gemm_hook());
    let report = runner.generate_ids(&PROMPT, 4, false).unwrap();
    assert_eq!(report.dispatch.unwrap().decode.dispatches, 3 * 13);
    runner.shutdown().unwrap();

    // `top_k = 6` pack without `"chains"` vs the same pack with `"chains"` and `NPU40_MOE_CHAIN=0`:
    // both run 9 static + 6 up + 6 down = 21 dispatches per decode token.
    let plain_pack = tiny_minicpm5_chain_pack(false);
    let mock_plain = Arc::new(MockDevice::new());
    mock_plain.set_exec_model(std::time::Duration::from_micros(200), true);
    let mut r_plain = with_moe_chain(true, || load_pack_on_mock(&mock_plain, &plain_pack));
    mock_plain.set_compute_hook(weight_reading_gemm_hook());
    let want_logits = r_plain.eval_prompt_logits(&PROMPT).unwrap();
    let rep_plain = r_plain.generate_ids(&PROMPT, 4, false).unwrap();
    assert_eq!(rep_plain.dispatch.unwrap().decode.dispatches, 3 * 21);
    r_plain.shutdown().unwrap();

    let chain_pack = tiny_minicpm5_chain_pack(true);
    let mock_off = Arc::new(MockDevice::new());
    mock_off.set_exec_model(std::time::Duration::from_micros(200), true);
    let mut r_off = with_moe_chain(false, || load_pack_on_mock(&mock_off, &chain_pack));
    mock_off.set_compute_hook(weight_reading_gemm_hook());
    assert_eq!(r_off.eval_prompt_logits(&PROMPT).unwrap(), want_logits);
    let rep_off = r_off.generate_ids(&PROMPT, 4, false).unwrap();
    assert_eq!(rep_off.dispatch.unwrap().decode.dispatches, 3 * 21);
    r_off.shutdown().unwrap();
}

/// Build a single-group bank of `4` experts `(k, n)` with one custom chain entry for loader
/// validation tests.
fn single_group_bank_with_chain(
    k: usize,
    n: usize,
    meta_experts: usize,
    chain_entry: &str,
    chain_n40: Vec<u8>,
) -> (MoeBankMeta, TempPack) {
    let slots = 4usize;
    let weight_bytes = k * n;
    let bank_bytes = weight_bytes / 4usize;
    let weights = |e: usize| -> Vec<u8> {
        (0usize..weight_bytes)
            .map(|i| (((i * 7usize + e * 31usize) % 61usize) as i8 - 30i8) as u8)
            .collect()
    };
    let prm0 = synthetic_gemm_params(n, 28u8);
    let w0 = weights(0usize);
    let mut entries = vec![
        SynthEntry::n40(
            "g0_tmpl.n40",
            synthetic_global8_gemm(k, n, &w0, &prm0, 0.16f32),
        ),
        SynthEntry::n40(chain_entry, chain_n40),
    ];
    for b in 0usize..4usize {
        let slab = (0usize..slots)
            .flat_map(|e| weights(e)[b * bank_bytes..(b + 1usize) * bank_bytes].to_vec())
            .collect();
        entries.push(SynthEntry::raw_bytes(format!("g0_weg_b{b}"), slab));
    }
    let prm_slab: Vec<u8> = (0usize..slots)
        .flat_map(|e| synthetic_gemm_params(n, 28u8 + (e % 2usize) as u8))
        .collect();
    entries.push(SynthEntry::raw_bytes("g0_prm", prm_slab));
    let scales = vec![0.16f32; slots];
    entries.push(SynthEntry::tensor("g0_scales", vec![slots as u64], &scales));
    let l2s = vec![2000.0f32; slots];
    entries.push(SynthEntry::tensor("g0_l2", vec![slots as u64], &l2s));
    let bank_json = json!({
        "k": k,
        "n": n,
        "groups": [{
            "bits": 8u8,
            "template_n40": "g0_tmpl.n40",
            "expert_ids": [0usize, 1usize, 2usize, 3usize],
            "weg_entries": ["g0_weg_b0", "g0_weg_b1", "g0_weg_b2", "g0_weg_b3"],
            "weg_per_expert_bytes": vec![bank_bytes; 4usize],
            "prm_entry": "g0_prm",
            "prm_per_expert_bytes": n / 64usize * 512usize,
            "out_scales_entry": "g0_scales",
            "out_scales_per_expert": 1usize,
            "max_w_l2_entry": "g0_l2",
            "chains": [{
                "experts": meta_experts,
                "template_n40": chain_entry,
            }],
        }],
    });
    let meta: MoeBankMeta = serde_json::from_value(bank_json).unwrap();
    (meta, write_pack(&entries))
}

#[test]
fn chain_template_storing_64_bytes_past_output_is_refused() {
    let (k, n) = (512usize, 512usize);
    let w0 = vec![1u8; k * n];
    let p0 = synthetic_gemm_params(n, 28u8);

    let bad_n40 = synthetic_global8_gemm_chain_custom(
        k,
        n,
        2usize,
        false,
        &w0,
        &p0,
        0.16f32,
        Some("down"),
        Some(2usize),
        64u32,
    );
    let (meta, pack) = single_group_bank_with_chain(k, n, 2usize, "g0_chain2.n40", bad_n40);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let err = with_moe_chain(true, || {
        BankPlan::read(&reader, "down", meta, (k, n), 4usize, false)
    })
    .map(|_| ())
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("g0_chain2.n40"), "{msg}");
    assert!(msg.contains("leaves output"), "{msg}");

    // The same template without the 64-byte overshoot passes both compiled and relocated checks.
    let good_n40 = synthetic_global8_gemm_chain_custom(
        k,
        n,
        2usize,
        false,
        &w0,
        &p0,
        0.16f32,
        Some("down"),
        Some(2usize),
        0u32,
    );
    let (meta, pack) = single_group_bank_with_chain(k, n, 2usize, "g0_chain2.n40", good_n40);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let plan = with_moe_chain(true, || {
        BankPlan::read(&reader, "down", meta, (k, n), 4usize, false).unwrap()
    });
    let dev: Arc<dyn Npu40Device> = Arc::new(MockDevice::new());
    let mut alloc = BankAllocator::new(4usize);
    let mut io =
        SharedIoArena::new(&dev, &mut alloc, 65_536usize, 65_536usize, false, true).unwrap();
    let mut bank = MoeExpertBank::load(
        &reader,
        plan,
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
        false,
    )
    .unwrap();
    if let ExpertStore::Device(store) = &mut bank.groups[0].store {
        if let Some(pin) = store.program.as_mut().and_then(|p| p.inst.as_mut()) {
            pin.try_unpin().unwrap();
        }
        for c in &mut store.chains {
            if let Some(pin) = c.program.as_mut().and_then(|p| p.inst.as_mut()) {
                pin.try_unpin().unwrap();
            }
        }
    }
    io.shutdown().unwrap();
}

#[test]
fn chain_template_may_copy_the_runtime_table_but_nothing_beyond_it() {
    use SyntheticMoeStreamFault::{RuntimeTable, RuntimeTableTooLong};
    let (k, n) = (512, 512);
    let w0 = vec![1u8; k * n];
    let p0 = synthetic_gemm_params(n, 28);
    let bank = |fault| {
        let n40 = synthetic_global8_gemm_chain_with_stream_fault(k, n, &w0, &p0, 0.16, fault);
        single_group_bank_with_chain(k, n, 2, "g0_chain2.n40", n40)
    };

    let (meta, pack) = bank(RuntimeTableTooLong);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let msg = with_moe_chain(true, || {
        BankPlan::read(&reader, "down", meta, (k, n), 4, false)
    })
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(msg.contains("g0_chain2.n40"), "{msg}");
    assert!(msg.contains("unexpected bank-1 DMA"), "{msg}");

    // The whole table passes at the compiled addresses and at those on the card.
    let (meta, pack) = bank(RuntimeTable);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let plan = with_moe_chain(true, || {
        BankPlan::read(&reader, "down", meta, (k, n), 4, false).unwrap()
    });
    let dev: Arc<dyn Npu40Device> = Arc::new(MockDevice::new());
    let mut alloc = BankAllocator::new(4);
    let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
    let mut bank = MoeExpertBank::load(
        &reader,
        plan,
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
        false,
    )
    .unwrap();
    let ExpertStore::Device(store) = &mut bank.groups[0].store else {
        panic!("the mock keeps the experts on the card");
    };
    assert_eq!(store.chains.len(), 1);
    if let Some(pin) = store.program.as_mut().and_then(|p| p.inst.as_mut()) {
        pin.try_unpin().unwrap();
    }
    if let Some(pin) = store.chains[0]
        .program
        .as_mut()
        .and_then(|p| p.inst.as_mut())
    {
        pin.try_unpin().unwrap();
    }
    io.shutdown().unwrap();
}

#[test]
fn shared_input_chain_in_down_group_is_refused() {
    let (k, n) = (512usize, 512usize);
    let w0 = vec![1u8; k * n];
    let p0 = synthetic_gemm_params(n, 28u8);

    // 1. A genuine shared-input (`up`) chain listed under a `down` group of the same k and n.
    let up_n40 = synthetic_global8_gemm_chain(k, n, 2usize, true, &w0, &p0, 0.16f32);
    let (meta, pack) = single_group_bank_with_chain(k, n, 2usize, "g0_up_in_down.n40", up_n40);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let err = with_moe_chain(true, || {
        BankPlan::read(&reader, "down", meta, (k, n), 4usize, false)
    })
    .map(|_| ())
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("g0_up_in_down.n40"), "{msg}");

    // 2. Even with a down-shaped input tensor, `provenance.chain_kind = "up"` is refused in down.
    let wrong_kind_n40 = synthetic_global8_gemm_chain_custom(
        k,
        n,
        2usize,
        false,
        &w0,
        &p0,
        0.16f32,
        Some("up"),
        Some(2usize),
        0u32,
    );
    let (meta, pack) =
        single_group_bank_with_chain(k, n, 2usize, "g0_wrong_kind.n40", wrong_kind_n40);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let err = with_moe_chain(true, || {
        BankPlan::read(&reader, "down", meta, (k, n), 4usize, false)
    })
    .map(|_| ())
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("g0_wrong_kind.n40"), "{msg}");
    assert!(msg.contains("chain_kind"), "{msg}");

    // 3. Missing provenance metadata is refused.
    let missing_kind_n40 = synthetic_global8_gemm_chain_custom(
        k,
        n,
        2usize,
        false,
        &w0,
        &p0,
        0.16f32,
        None,
        Some(2usize),
        0u32,
    );
    let (meta, pack) =
        single_group_bank_with_chain(k, n, 2usize, "g0_no_kind.n40", missing_kind_n40);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let err = with_moe_chain(true, || {
        BankPlan::read(&reader, "down", meta, (k, n), 4usize, false)
    })
    .map(|_| ())
    .unwrap_err();
    assert!(err.to_string().contains("chain_kind"), "{err}");
}

#[test]
fn chain_template_with_wrong_expert_count_is_refused() {
    let (k, n) = (512usize, 512usize);
    let w0 = vec![1u8; k * n];
    let p0 = synthetic_gemm_params(n, 28u8);

    // 1. Pack entry claims 4 experts, template is compiled for 2 experts.
    let two_n40 = synthetic_global8_gemm_chain(k, n, 2usize, true, &w0, &p0, 0.16f32);
    let (meta, pack) = single_group_bank_with_chain(k, n, 4usize, "g0_chain4.n40", two_n40);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let err = with_moe_chain(true, || {
        BankPlan::read(&reader, "up", meta, (k, n), 4usize, true)
    })
    .map(|_| ())
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("g0_chain4.n40"), "{msg}");

    // 2. Pack entry claims 2 experts, template has `provenance.chain_experts = 4`.
    let bad_prov_n40 = synthetic_global8_gemm_chain_custom(
        k,
        n,
        2usize,
        true,
        &w0,
        &p0,
        0.16f32,
        Some("up"),
        Some(4usize),
        0u32,
    );
    let (meta, pack) = single_group_bank_with_chain(k, n, 2usize, "g0_bad_count.n40", bad_prov_n40);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let err = with_moe_chain(true, || {
        BankPlan::read(&reader, "up", meta, (k, n), 4usize, true)
    })
    .map(|_| ())
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("g0_bad_count.n40"), "{msg}");
    assert!(msg.contains("chain_experts"), "{msg}");
}

#[test]
fn disabled_switch_loads_broken_chain_pack_with_plain_arena_size() {
    let plain_pack = tiny_minicpm5_chain_pack_mode(ChainPackMode::None);
    let broken_pack = tiny_minicpm5_chain_pack_mode(ChainPackMode::Broken);

    // With chains enabled, the broken chain pack is refused at load.
    let fail_res = with_moe_chain(true, || {
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(Arc::new(MockDevice::new())));
        let res = PackLlmRunner::load(
            &broken_pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 16usize,
                ..PackLlmOptions::default()
            },
        );
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        res
    });
    assert!(
        fail_res.is_err(),
        "broken chain pack must fail when chains are on"
    );

    // With NPU40_MOE_CHAIN=0, chain templates are ignored and arena requirements stay plain.
    let broken_reader = N40PackArchive::open(&broken_pack.0).unwrap();
    let (base_in, base_out) = (1024usize, 2048usize);
    let off_arena = with_moe_chain(false, || {
        pack_moe_chain_arena_requirements(&broken_reader, base_in, base_out).unwrap()
    });
    assert_eq!(off_arena, (base_in, base_out));

    let mock_plain = Arc::new(MockDevice::new());
    let (mut r_plain, trace_plain) =
        record_placement(|| with_moe_chain(true, || load_pack_on_mock(&mock_plain, &plain_pack)));
    let mock_off = Arc::new(MockDevice::new());
    let (mut r_off, trace_off) =
        record_placement(|| with_moe_chain(false, || load_pack_on_mock(&mock_off, &broken_pack)));
    assert_eq!(trace_off.arena, trace_plain.arena);
    assert_eq!(
        mock_off.active_ddr_allocations(),
        mock_plain.active_ddr_allocations()
    );
    assert_eq!(
        mock_off.stats().ddr_alloc_count,
        mock_plain.stats().ddr_alloc_count
    );
    r_plain.shutdown().unwrap();
    r_off.shutdown().unwrap();
}

/// Summary extracted from one `layer_{l:02}_moe_meta.json` entry so real-pack tests work for
/// both SwiGLU (MiniCPM5-MoE) and ReLU2 (Nemotron-H) packs.
struct RealMoeLayerHeader {
    layer: usize,
    dims: MoeDims,
    activation: MoeActivation,
    up_chain_lens: Vec<usize>,
    down_chain_lens: Vec<usize>,
}

fn scan_moe_layers_in_pack(reader: &N40PackArchive) -> Vec<RealMoeLayerHeader> {
    #[derive(Deserialize)]
    struct ScanGroup {
        #[serde(default)]
        chains: Vec<MoeChainMeta>,
    }
    #[derive(Deserialize)]
    struct ScanBank {
        k: usize,
        groups: Vec<ScanGroup>,
    }
    #[derive(Deserialize)]
    struct ScanAct {
        kind: String,
    }
    #[derive(Deserialize)]
    struct ScanMeta {
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        shared_intermediate_size: usize,
        activation: ScanAct,
        up_bank: ScanBank,
        down_bank: ScanBank,
    }

    let mut out = Vec::new();
    for entry in &reader.manifest().entries {
        let Some(rest) = entry.name.strip_prefix("layer_") else {
            continue;
        };
        let Some(l_str) = rest.strip_suffix("_moe_meta.json") else {
            continue;
        };
        let Ok(layer) = l_str.parse::<usize>() else {
            continue;
        };
        let raw = reader.read_entry(&entry.name).unwrap();
        let meta: ScanMeta = serde_json::from_slice(&raw)
            .unwrap_or_else(|e| panic!("{}: failed to parse MoE metadata: {e}", entry.name));
        let activation = match meta.activation.kind.as_str() {
            "swiglu" => MoeActivation::SwiGlu,
            "relu2" => MoeActivation::Relu2,
            "clamped_glu" => MoeActivation::ClampedGlu,
            "gelu_tanh" => MoeActivation::GeluTanh,
            other => panic!("{}: unsupported activation kind {other:?}", entry.name),
        };
        let dims = MoeDims {
            hidden: meta.up_bank.k,
            num_experts: meta.num_experts,
            top_k: meta.top_k,
            inter: meta.moe_intermediate_size,
            shared_inter: meta.shared_intermediate_size,
        };
        let up_chain_lens: Vec<usize> = meta
            .up_bank
            .groups
            .iter()
            .flat_map(|g| g.chains.iter().map(|c| c.experts))
            .collect();
        let down_chain_lens: Vec<usize> = meta
            .down_bank
            .groups
            .iter()
            .flat_map(|g| g.chains.iter().map(|c| c.experts))
            .collect();
        out.push(RealMoeLayerHeader {
            layer,
            dims,
            activation,
            up_chain_lens,
            down_chain_lens,
        });
    }
    out.sort_by_key(|h| h.layer);
    out
}

fn read_real_moe_layer_plan(
    reader: &N40PackArchive,
    hdr: &RealMoeLayerHeader,
) -> Result<MoeLayerPlan> {
    match hdr.activation {
        MoeActivation::SwiGlu => MoeLayerPlan::read(reader, hdr.layer, hdr.dims),
        MoeActivation::Relu2 => {
            let mut used = BTreeSet::new();
            MoeLayerPlan::read_relu2(reader, hdr.layer, hdr.dims, &mut used)
        }
        MoeActivation::ClampedGlu => {
            MoeLayerPlan::read_clamped_glu(reader, hdr.layer, hdr.dims, &mut BTreeSet::new())
        }
        MoeActivation::GeluTanh => {
            MoeLayerPlan::read_gemma4(reader, hdr.layer, hdr.dims, 1e-6f32, &mut BTreeSet::new())
        }
        MoeActivation::SwiGluSoftcap { .. } => {
            unreachable!("no published pack has SwiGluSoftcap layers")
        }
    }
}

/// Expert biases (`gate_up_bias` and `down_bias`) must match bit for bit across single-expert,
/// multi-group chained (`chain2`/`chain4`), cached-program, and blob-upload paths on both
/// `CpuSim` and `MockDevice`, and loading a `ClampedGlu` layer with a shared expert must fail.
#[test]
fn clamped_glu_expert_biases_match_across_single_chain_and_blob_paths() {
    let num_experts = 8usize;
    let top_k = 6usize;
    let dims = MoeDims {
        hidden: N,
        num_experts,
        top_k,
        inter: N,
        shared_inter: 0usize,
    };
    let build_bank = |prefix: &str, k: usize, n: usize, shared_input: bool| {
        let mut entries = Vec::new();
        let mut groups = Vec::new();
        let weight_bytes = k * n;
        let bank_bytes = weight_bytes / 4usize;
        for (g, ids) in [
            vec![4usize, 0usize, 2usize, 6usize, 7usize],
            vec![3usize, 1usize, 5usize],
        ]
        .into_iter()
        .enumerate()
        {
            let name = |s: &str| format!("{prefix}g{g}_{s}");
            let weights = |e: usize| -> Vec<u8> {
                (0usize..weight_bytes)
                    .map(|i| {
                        (((i * 11usize + e * 37usize + i / 83usize * (e + 5usize)) % 61usize) as i8
                            - 30i8) as u8
                    })
                    .collect()
            };
            let prm = |e: usize| synthetic_gemm_params(n, 28u8 + (e % 2usize) as u8);
            let w0 = weights(ids[0usize]);
            let p0 = prm(ids[0usize]);
            entries.push(SynthEntry::n40(
                name("tmpl.n40"),
                synthetic_global8_gemm(k, n, &w0, &p0, 0.16f32),
            ));
            let mut chains = Vec::new();
            for clen in [2usize, 4usize] {
                let cname = name(&format!("chain{clen}.n40"));
                entries.push(SynthEntry::n40(
                    cname.clone(),
                    synthetic_global8_gemm_chain(k, n, clen, shared_input, &w0, &p0, 0.16f32),
                ));
                chains.push(json!({"experts": clen, "template_n40": cname}));
            }
            for b in 0usize..4usize {
                let slab = ids
                    .iter()
                    .flat_map(|&e| weights(e)[b * bank_bytes..(b + 1usize) * bank_bytes].to_vec())
                    .collect();
                entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
            }
            let prm_slab: Vec<u8> = ids.iter().flat_map(|&e| prm(e)).collect();
            entries.push(SynthEntry::raw_bytes(name("prm"), prm_slab));
            let scales: Vec<f32> = ids
                .iter()
                .flat_map(|&e| {
                    (0usize..n).map(move |i| 0.08f32 * (1usize + (e + i) % 3usize) as f32)
                })
                .collect();
            entries.push(SynthEntry::tensor(
                name("scales"),
                vec![scales.len() as u64],
                &scales,
            ));
            let l2s: Vec<f32> = ids
                .iter()
                .map(|&e| 2000.0f32 + e as f32 * 50.0f32)
                .collect();
            entries.push(SynthEntry::tensor(name("l2"), vec![l2s.len() as u64], &l2s));
            groups.push(json!({
                "bits": 8u8,
                "template_n40": name("tmpl.n40"),
                "expert_ids": ids,
                "weg_entries": (0usize..4usize).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
                "weg_per_expert_bytes": vec![bank_bytes; 4usize],
                "prm_entry": name("prm"),
                "prm_per_expert_bytes": n / 64usize * 512usize,
                "out_scales_entry": name("scales"),
                "out_scales_per_expert": n,
                "max_w_l2_entry": name("l2"),
                "chains": chains,
            }));
        }
        (json!({"k": k, "n": n, "groups": groups}), entries)
    };

    let (up, mut entries) = build_bank("layer_00_moe_up_", N, 2usize * N, true);
    let (down, down_entries) = build_bank("layer_00_moe_down_", N, N, false);
    entries.extend(down_entries);
    let router_w = lcg_f32_vec(num_experts * N, 0x7700u64, 0.25f32);
    let router_b = lcg_f32_vec(num_experts, 0x7701u64, 0.4f32);
    let up_bias = lcg_f32_vec(num_experts * 2usize * N, 0x7702u64, 0.6f32);
    let down_bias = lcg_f32_vec(num_experts * N, 0x7703u64, 0.5f32);
    entries.extend([
        SynthEntry::tensor(
            "layer_00_moe_router_w",
            vec![num_experts as u64, N as u64],
            &router_w,
        ),
        SynthEntry::tensor(
            "layer_00_moe_router_bias",
            vec![num_experts as u64],
            &router_b,
        ),
        SynthEntry::tensor(
            "layer_00_moe_gate_up_bias",
            vec![num_experts as u64, (2usize * N) as u64],
            &up_bias,
        ),
        SynthEntry::tensor(
            "layer_00_moe_down_bias",
            vec![num_experts as u64, N as u64],
            &down_bias,
        ),
        SynthEntry::config_json(
            "layer_00_moe_meta.json",
            &json!({
                "version": 1u32,
                "num_experts": dims.num_experts,
                "top_k": dims.top_k,
                "moe_intermediate_size": dims.inter,
                "shared_intermediate_size": 0usize,
                "routed_scaling_factor": 1.0f32,
                "norm_topk_prob": true,
                "scoring": "softmax_top_k",
                "activation": {"kind": "clamped_glu", "alpha": 1.702f32, "limit": 7.0f32},
                "up_bank": up,
                "down_bank": down,
            }),
        ),
    ]);
    let pack = write_synthetic_pack_full(
        ArchFamily::GptOss,
        json!({}),
        false,
        None,
        &entries,
        &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    );
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let mut xn_peaked = lcg_f32_vec(N, 0x7710u64, 0.25f32);
    xn_peaked[0usize] = 12.0f32;
    let xn_guard = vec![1.0f32; N];
    let mut sc = MoeScratch::new_clamped_glu(dims);

    // 1. CpuSim: chained vs unchained vs legacy_forward_token (both peaked and guard-limited).
    let mut sim_chain = with_moe_chain(true, || {
        MoeLayerDispatch::load(
            &reader,
            MoeLayerPlan::read_clamped_glu(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap(),
            &PackBackend::CpuSim,
            None,
            &mut BankAllocator::new(4usize),
            None,
            true,
        )
        .unwrap()
    });
    let mut sim_single = with_moe_chain(false, || {
        MoeLayerDispatch::load(
            &reader,
            MoeLayerPlan::read_clamped_glu(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap(),
            &PackBackend::CpuSim,
            None,
            &mut BankAllocator::new(4usize),
            None,
            true,
        )
        .unwrap()
    });
    for (tag, xn_rot) in [("peaked", &xn_peaked), ("guard", &xn_guard)] {
        let mut want = vec![0.0f32; N];
        let mut got_chain = vec![0.0f32; N];
        let mut got_single = vec![0.0f32; N];
        legacy_forward_token(
            &mut sim_single,
            &xn_peaked,
            xn_rot,
            64usize,
            &PackBackend::CpuSim,
            None,
            None,
            1000u32,
            &mut want,
        );
        sim_single
            .forward_token::<false>(
                &xn_peaked,
                xn_rot,
                64usize,
                &PackBackend::CpuSim,
                None,
                None,
                1000u32,
                &mut sc,
                &mut got_single,
                &mut 0u64,
                None,
            )
            .unwrap();
        sim_chain
            .forward_token::<false>(
                &xn_peaked,
                xn_rot,
                64usize,
                &PackBackend::CpuSim,
                None,
                None,
                1000u32,
                &mut sc,
                &mut got_chain,
                &mut 0u64,
                None,
            )
            .unwrap();
        for (j, ((&gs, &gc), &w)) in got_single.iter().zip(&got_chain).zip(&want).enumerate() {
            assert_eq!(gs.to_bits(), w.to_bits(), "CpuSim single {tag}[{j}]");
            assert_eq!(gc.to_bits(), w.to_bits(), "CpuSim chain {tag}[{j}]");
        }
    }

    // 2. MockDevice: chained cached-program, chained blob-upload, and unchained match CpuSim.
    for (chains, use_blob_uploads) in [(true, false), (true, true), (false, false)] {
        let mock = Arc::new(MockDevice::with_strict_dma());
        mock.set_exec_model(std::time::Duration::from_micros(200u64), true);
        mock.set_compute_hook(weight_reading_gemm_hook());
        let dev: Arc<dyn Npu40Device> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4usize);
        if use_blob_uploads {
            assert!(alloc.reserve_expert_program(BankAllocator::EXPERT_PROGRAM_HOST_BUDGET));
        }
        let mut io =
            SharedIoArena::new(&dev, &mut alloc, 65_536usize, 65_536usize, false, true).unwrap();
        io.set_done_poll(true);
        let mut dev_layer = with_moe_chain(chains, || {
            MoeLayerDispatch::load(
                &reader,
                MoeLayerPlan::read_clamped_glu(&reader, 0usize, dims, &mut BTreeSet::new())
                    .unwrap(),
                &PackBackend::Mock,
                Some(&dev),
                &mut alloc,
                Some(&io),
                true,
            )
            .unwrap()
        });
        for (tag, xn_rot) in [("peaked", &xn_peaked), ("guard", &xn_guard)] {
            let mut want = vec![0.0f32; N];
            let mut got = vec![0.0f32; N];
            sim_single
                .forward_token::<false>(
                    &xn_peaked,
                    xn_rot,
                    64usize,
                    &PackBackend::CpuSim,
                    None,
                    None,
                    1000u32,
                    &mut sc,
                    &mut want,
                    &mut 0u64,
                    None,
                )
                .unwrap();
            dev_layer
                .forward_token::<false>(
                    &xn_peaked,
                    xn_rot,
                    64usize,
                    &PackBackend::Mock,
                    Some(&dev),
                    Some(&mut io),
                    1000u32,
                    &mut sc,
                    &mut got,
                    &mut 0u64,
                    None,
                )
                .unwrap();
            for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "Mock(chains={chains}, blobs={use_blob_uploads}) {tag}[{j}]: {g} != {w}"
                );
            }
        }
        dev_layer.shutdown().unwrap();
        io.shutdown().unwrap();
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }

    // 3. Removing the biases changes the output, confirming they were applied.
    let mut with_bias = vec![0.0f32; N];
    let mut without_bias = vec![0.0f32; N];
    sim_chain
        .forward_token::<false>(
            &xn_peaked,
            &xn_peaked,
            64usize,
            &PackBackend::CpuSim,
            None,
            None,
            1000u32,
            &mut sc,
            &mut with_bias,
            &mut 0u64,
            None,
        )
        .unwrap();
    sim_chain.bias = None;
    sim_chain
        .forward_token::<false>(
            &xn_peaked,
            &xn_peaked,
            64usize,
            &PackBackend::CpuSim,
            None,
            None,
            1000u32,
            &mut sc,
            &mut without_bias,
            &mut 0u64,
            None,
        )
        .unwrap();
    assert_ne!(with_bias, without_bias);

    // 4. Shared expert path cannot carry ClampedGlu and is refused at load.
    let mut bad_plan =
        MoeLayerPlan::read_clamped_glu(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap();
    bad_plan.dims.shared_inter = N;
    let err = MoeLayerDispatch::load(
        &reader,
        bad_plan,
        &PackBackend::CpuSim,
        None,
        &mut BankAllocator::new(4usize),
        None,
        true,
    )
    .err()
    .unwrap_or_else(|| panic!("shared expert on ClampedGlu must fail"))
    .to_string();
    assert!(
        err.contains("a shared expert is not supported for this model"),
        "{err}"
    );
}

#[test]
#[ignore]
fn real_pack_chain_templates_are_accepted() {
    let pack_path = std::env::var("NPU40_CHAIN_PACK")
        .expect("set NPU40_CHAIN_PACK to a real MoE .n40pack path");
    let reader = N40PackArchive::open(Path::new(&pack_path))
        .unwrap_or_else(|e| panic!("open {pack_path}: {e}"));
    let headers = scan_moe_layers_in_pack(&reader);
    assert!(
        !headers.is_empty(),
        "{pack_path}: no layer_*_moe_meta.json entries found"
    );

    let mut accepted: BTreeMap<(&'static str, usize), usize> = BTreeMap::new();
    with_moe_chain(true, || {
        for hdr in &headers {
            let plan = read_real_moe_layer_plan(&reader, hdr).unwrap_or_else(|err| {
                panic!("layer {:02} refused: {err}", hdr.layer);
            });
            for g in &plan.up.groups {
                for c in &g.chains {
                    *accepted.entry(("up", c.experts)).or_insert(0usize) += 1usize;
                }
            }
            for g in &plan.down.groups {
                for c in &g.chains {
                    *accepted.entry(("down", c.experts)).or_insert(0usize) += 1usize;
                }
            }
        }
    });

    let total: usize = accepted.values().sum();
    for ((kind, len), count) in &accepted {
        eprintln!("accepted {kind} chain{len}: {count}");
    }
    assert!(
        total > 0usize,
        "{pack_path}: pack contains no chain templates"
    );
}

fn pick_non_consecutive_slots(slots: usize, len: usize) -> Vec<usize> {
    assert!(
        slots >= 2usize * len - 1usize,
        "need at least {} slots for {len} non-consecutive experts, got {slots}",
        2usize * len - 1usize
    );
    let base: Vec<usize> = if slots > 2usize * len {
        let step = (slots - 1usize) / len;
        (0usize..len).map(|j| 1usize + j * step).collect()
    } else {
        (0usize..len).map(|j| j * 2usize).collect()
    };
    let ordered: Vec<usize> = match len {
        2usize => vec![base[1], base[0]],
        4usize => vec![base[2], base[0], base[3], base[1]],
        _ => base,
    };
    let mut sorted = ordered.clone();
    sorted.sort_unstable();
    for pair in sorted.windows(2usize) {
        assert!(
            pair[1] > pair[0] + 1usize,
            "chosen slots {ordered:?} are not distinct and non-consecutive"
        );
    }
    ordered
}

fn core_mode_str(mode: CoreMode) -> &'static str {
    match mode {
        CoreMode::Single => "single",
        CoreMode::Global4 => "global4",
        CoreMode::Global8 => "global8",
        other => panic!("unsupported chain core mode {other:?}"),
    }
}

struct CapturedDispatch {
    core_mask: u32,
    boots: Vec<(usize, u64, Vec<u8>)>,
    streams: Vec<(u64, Vec<u8>)>,
    input: Vec<u8>,
}

fn install_capture_hook(
    mock: &Arc<MockDevice>,
    boot_specs: Vec<(usize, u64, usize)>,
    stream_specs: Vec<(u64, usize)>,
    in_addr: u64,
    in_len: usize,
) -> Arc<Mutex<Option<CapturedDispatch>>> {
    let slot = Arc::new(Mutex::new(None));
    let dst = slot.clone();
    mock.set_compute_hook(Arc::new(move |sel, _cq, mem| {
        let boots = boot_specs
            .iter()
            .map(|&(seq, imem_addr, len)| {
                let mut buf = vec![0u8; len];
                mem.read(imem_addr, &mut buf);
                (seq, imem_addr, buf)
            })
            .collect();
        let streams = stream_specs
            .iter()
            .map(|&(addr, len)| {
                let mut buf = vec![0u8; len];
                mem.read(addr, &mut buf);
                (addr, buf)
            })
            .collect();
        let mut input = vec![0u8; in_len];
        mem.read(in_addr, &mut input);
        let prev = dst.lock().unwrap().replace(CapturedDispatch {
            core_mask: sel.to_bitmask(),
            boots,
            streams,
            input,
        });
        assert!(
            prev.is_none(),
            "expected exactly one NPU dispatch per capture"
        );
    }));
    slot
}

#[test]
#[ignore]
fn dump_relocated_chain_programs() {
    let pack_path = std::env::var("NPU40_CHAIN_PACK")
        .expect("set NPU40_CHAIN_PACK to a real MoE .n40pack path");
    let dump_root =
        std::env::var("NPU40_CHAIN_DUMP").expect("set NPU40_CHAIN_DUMP to the output directory");
    let dump_dir = Path::new(&dump_root);
    std::fs::create_dir_all(dump_dir)
        .unwrap_or_else(|e| panic!("create {}: {e}", dump_dir.display()));

    let reader = N40PackArchive::open(Path::new(&pack_path))
        .unwrap_or_else(|e| panic!("open {pack_path}: {e}"));
    let headers = scan_moe_layers_in_pack(&reader);
    assert!(
        !headers.is_empty(),
        "{pack_path}: no layer_*_moe_meta.json entries found"
    );

    let targets: [(&'static str, usize); 4] = [
        ("up", 2usize),
        ("up", 4usize),
        ("down", 2usize),
        ("down", 4usize),
    ];
    let mut remaining: BTreeSet<(&'static str, usize)> = targets.into_iter().collect();

    for hdr in &headers {
        if remaining.is_empty() {
            break;
        }
        let needed_here: Vec<(&'static str, usize)> = remaining
            .iter()
            .copied()
            .filter(|&(kind, len)| {
                if kind == "up" {
                    hdr.up_chain_lens.contains(&len)
                } else {
                    hdr.down_chain_lens.contains(&len)
                }
            })
            .collect();
        if needed_here.is_empty() {
            continue;
        }

        let plan = with_moe_chain(true, || {
            read_real_moe_layer_plan(&reader, hdr)
                .unwrap_or_else(|e| panic!("layer {:02} plan failed: {e}", hdr.layer))
        });
        let (base_in, base_out) = plan.max_io_bytes();
        let (max_in, max_out) = pack_batched_arena_requirements(
            &reader,
            base_in.max(65_536usize),
            base_out.max(65_536usize),
        )
        .unwrap();
        let (max_in, max_out) = with_moe_chain(true, || {
            pack_moe_chain_arena_requirements(&reader, max_in, max_out).unwrap()
        });

        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn Npu40Device> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4usize);
        let mut io = SharedIoArena::new(&dev, &mut alloc, max_in, max_out, false, true).unwrap();
        io.set_done_poll(false);
        let (in_phy, out_phy) = io.phys();

        let mut layer = with_moe_chain(true, || {
            MoeLayerDispatch::load(
                &reader,
                plan,
                &PackBackend::Mock,
                Some(&dev),
                &mut alloc,
                Some(&io),
                true,
            )
            .unwrap_or_else(|e| panic!("layer {:02} load failed: {e}", hdr.layer))
        });

        for &(kind, chain_len) in &needed_here {
            let shared_input = kind == "up";
            let bank = if shared_input {
                &mut layer.up_bank
            } else {
                &mut layer.down_bank
            };
            let Some(group_idx) = bank.groups.iter().position(|g| {
                g.chain_lens.contains(&chain_len) && g.max_w_l2.len() >= 2usize * chain_len - 1usize
            }) else {
                continue;
            };
            let group = &mut bank.groups[group_idx];
            let num_slots = group.max_w_l2.len();
            let chosen_slots = pick_non_consecutive_slots(num_slots, chain_len);
            let expert_ids: Vec<usize> = chosen_slots
                .iter()
                .map(|&slot| {
                    bank.expert_map
                        .iter()
                        .position(|&(g, s)| g == group_idx && s == slot)
                        .expect("slot present in expert_map")
                })
                .collect();

            let k = group.tmpl.k;
            let n = group.tmpl.n;
            let in_is_16 = group.tmpl.in_is_16;
            let out_is_16 = group.tmpl.out_is_16;
            let w6 = group.tmpl.w6;
            let single_in_bytes = group.tmpl.in_bytes;
            let single_out_bytes = group.tmpl.out_bytes;
            let single_mode = group.tmpl.exec_mode;
            let single_name = group.tmpl.name.clone();

            // Build deterministic random input(s). For shared-input `up` chains, ensure the input
            // is peak-limited across all chosen slots so every expert shares the exact same `dyn_in`.
            let seed_base = (hdr.layer as u64 + 1u64) * 0x10_0000u64
                + if shared_input { 0x1000u64 } else { 0x2000u64 }
                + chain_len as u64;
            let inputs_f32: Vec<Vec<f32>> = if shared_input {
                let mut x = lcg_f32_vec(k, seed_base, 0.25f32);
                let mut peak = 12.0f32;
                loop {
                    x[0] = peak;
                    let norms = InputNorms::of(&x);
                    let first = norms
                        .dyn_in(in_is_16, w6, group.max_w_l2[chosen_slots[0]])
                        .to_bits();
                    if chosen_slots[1..]
                        .iter()
                        .all(|&s| norms.dyn_in(in_is_16, w6, group.max_w_l2[s]).to_bits() == first)
                    {
                        break;
                    }
                    peak *= 2.0f32;
                    assert!(peak.is_finite(), "failed to find shared peak-limited input");
                }
                vec![x]
            } else {
                (0usize..chain_len)
                    .map(|j| lcg_f32_vec(k, seed_base + (j as u64 + 1u64) * 0x100u64, 0.25f32))
                    .collect()
            };

            struct DumpMeta {
                chain_name: String,
                chain_mode: CoreMode,
                chain_used_cached: bool,
                single_used_cached: bool,
                chain_in_stride: usize,
                chain_out_stride: usize,
                chain_total_in: usize,
                chain_total_out: usize,
                chain_boot_specs: Vec<(usize, u64, usize)>,
                chain_stream_specs: Vec<(u64, usize)>,
                single_boot_specs: Vec<(usize, u64, usize)>,
                single_stream_specs: Vec<(u64, usize)>,
                weight_param_specs: Vec<(usize, Option<usize>, u64, usize)>,
            }

            let meta = {
                let ExpertStore::Device(store) = &group.store else {
                    panic!("expected device store");
                };
                let chain = store
                    .chains
                    .iter()
                    .find(|c| c.tmpl.experts == chain_len)
                    .expect("device chain present");
                assert!(
                    chain.program.is_some(),
                    "{}: expected CachedChainProgram to be active",
                    chain.tmpl.name
                );
                let boot_specs_for = |mode: CoreMode, boots: &[TemplateBootBlob]| {
                    if matches!(mode, CoreMode::Global4 | CoreMode::Global8) {
                        boots
                            .iter()
                            .map(|b| {
                                (
                                    b.core_seq,
                                    core_seq_to_imem_addr(b.core_seq).unwrap(),
                                    b.raw.len(),
                                )
                            })
                            .collect::<Vec<_>>()
                    } else {
                        let seq = 1usize;
                        vec![(seq, core_seq_to_imem_addr(seq).unwrap(), boots[0].raw.len())]
                    }
                };
                let chain_inst_base = chain.inst.as_ref().map_or(0u64, DdrAllocation::phy_addr);
                let single_inst_base = store
                    .slabs
                    .inst
                    .as_ref()
                    .map_or(0u64, DdrAllocation::phy_addr);
                let chain_streams: Vec<(u64, usize)> = chain
                    .tmpl
                    .inst_blobs
                    .iter()
                    .filter(|b| !b.raw.is_empty())
                    .map(|b| (chain_inst_base + b.slot_offset, b.raw.len()))
                    .collect();
                let single_streams: Vec<(u64, usize)> = group
                    .tmpl
                    .inst_blobs
                    .iter()
                    .filter(|b| !b.raw.is_empty())
                    .map(|b| (single_inst_base + b.slot_offset, b.raw.len()))
                    .collect();

                let mut wp_specs: Vec<(usize, Option<usize>, u64, usize)> = Vec::new();
                for (j, &slot) in chosen_slots.iter().enumerate() {
                    let weg_addrs = store.slabs.weg_addrs(slot);
                    for (b, addr) in weg_addrs.into_iter().enumerate() {
                        if let Some(addr) = addr {
                            wp_specs.push((j, Some(b), addr, store.slabs.weg_strides[b] as usize));
                        }
                    }
                    wp_specs.push((
                        j,
                        None,
                        store.slabs.prm_addr(slot),
                        store.slabs.prm_stride as usize,
                    ));
                }

                DumpMeta {
                    chain_name: chain.tmpl.name.clone(),
                    chain_mode: chain.tmpl.exec_mode,
                    chain_used_cached: chain.program.is_some(),
                    single_used_cached: store.program.is_some(),
                    chain_in_stride: chain.tmpl.in_stride,
                    chain_out_stride: chain.tmpl.out_stride,
                    chain_total_in: chain.tmpl.total_in_bytes,
                    chain_total_out: chain.tmpl.total_out_bytes,
                    chain_boot_specs: boot_specs_for(chain.tmpl.exec_mode, &chain.tmpl.boot_blobs),
                    chain_stream_specs: chain_streams,
                    single_boot_specs: boot_specs_for(single_mode, &group.tmpl.boot_blobs),
                    single_stream_specs: single_streams,
                    weight_param_specs: wp_specs,
                }
            };

            // 1. Run the real chain dispatch path (`CachedChainProgram` + `dispatch_chain_with`).
            let chain_cap = install_capture_hook(
                &mock,
                meta.chain_boot_specs,
                meta.chain_stream_specs,
                in_phy,
                meta.chain_total_in,
            );
            let x_slices: Vec<&[f32]> = inputs_f32.iter().map(Vec::as_slice).collect();
            let mut dummy_chain_out = vec![0.0f32; chain_len * n];
            group
                .dispatch_chain_with(
                    &chosen_slots,
                    &x_slices,
                    None,
                    Some(&dev),
                    Some(&mut io),
                    1000u32,
                    &mut dummy_chain_out,
                    &mut 0u64,
                    None,
                    None,
                )
                .unwrap();
            let chain_snap = chain_cap
                .lock()
                .unwrap()
                .take()
                .expect("chain dispatch must invoke hook");

            // 2. Run the real single-expert dispatch path for each chosen expert with the same input.
            let mut single_snaps = Vec::with_capacity(chain_len);
            let mut dummy_single_out = vec![0.0f32; n];
            for (j, &slot) in chosen_slots.iter().enumerate() {
                let single_cap = install_capture_hook(
                    &mock,
                    meta.single_boot_specs.clone(),
                    meta.single_stream_specs.clone(),
                    in_phy,
                    single_in_bytes,
                );
                let x_j: &[f32] = if shared_input {
                    &inputs_f32[0]
                } else {
                    &inputs_f32[j]
                };
                group
                    .dispatch_slot_with(
                        slot,
                        x_j,
                        None,
                        None,
                        false,
                        Some(&dev),
                        Some(&mut io),
                        1000u32,
                        &mut dummy_single_out,
                        &mut 0u64,
                        None,
                        None,
                    )
                    .unwrap();
                let snap = single_cap
                    .lock()
                    .unwrap()
                    .take()
                    .expect("single dispatch must invoke hook");
                let want_in = if shared_input {
                    &chain_snap.input[..single_in_bytes]
                } else {
                    let off = j * meta.chain_in_stride;
                    &chain_snap.input[off..off + single_in_bytes]
                };
                assert_eq!(
                    snap.input.as_slice(),
                    want_in,
                    "{kind}_chain{chain_len} slot {j}: quantized input mismatch"
                );
                single_snaps.push(snap);
            }

            // 3. Write everything the simulator needs into `<dump_dir>/<case_name>/`.
            let case_name = format!("{kind}_chain{chain_len}");
            let case_dir = dump_dir.join(&case_name);
            std::fs::create_dir_all(&case_dir)
                .unwrap_or_else(|e| panic!("create {}: {e}", case_dir.display()));

            let write_bin = |file_name: &str, bytes: &[u8]| {
                std::fs::write(case_dir.join(file_name), bytes)
                    .unwrap_or_else(|e| panic!("write {case_name}/{file_name}: {e}"));
            };

            let mut wp_json = Vec::with_capacity(meta.weight_param_specs.len());
            for (slot_index, bank_opt, addr, len) in meta.weight_param_specs {
                let mut bytes = vec![0u8; len];
                dev.dma_read(addr, &mut bytes).unwrap();
                let (file, region_kind) = match bank_opt {
                    Some(b) => (format!("slot_{slot_index}_weg_b{b}.bin"), "weights"),
                    None => (format!("slot_{slot_index}_prm.bin"), "params"),
                };
                write_bin(&file, &bytes);
                wp_json.push(json!({
                    "addr": addr,
                    "len": len,
                    "file": file,
                    "kind": region_kind,
                    "slot_index": slot_index,
                    "bank": bank_opt,
                }));
            }

            let mut chain_boots_json = Vec::with_capacity(chain_snap.boots.len());
            for (seq, imem_addr, bytes) in &chain_snap.boots {
                let file = format!("chain_boot_core{seq}.bin");
                write_bin(&file, bytes);
                chain_boots_json.push(json!({
                    "core_seq": seq,
                    "imem_addr": imem_addr,
                    "file": file,
                }));
            }
            let mut chain_streams_json = Vec::with_capacity(chain_snap.streams.len());
            for (idx, (addr, bytes)) in chain_snap.streams.iter().enumerate() {
                let file = format!("chain_inst_{idx}.bin");
                write_bin(&file, bytes);
                chain_streams_json.push(json!({
                    "addr": addr,
                    "len": bytes.len(),
                    "file": file,
                }));
            }
            write_bin("chain_input.bin", &chain_snap.input);

            let mut singles_json = Vec::with_capacity(chain_len);
            for (j, snap) in single_snaps.iter().enumerate() {
                let mut boots_json = Vec::with_capacity(snap.boots.len());
                for (seq, imem_addr, bytes) in &snap.boots {
                    let file = format!("single_{j}_boot_core{seq}.bin");
                    write_bin(&file, bytes);
                    boots_json.push(json!({
                        "core_seq": seq,
                        "imem_addr": imem_addr,
                        "file": file,
                    }));
                }
                let mut streams_json = Vec::with_capacity(snap.streams.len());
                for (idx, (addr, bytes)) in snap.streams.iter().enumerate() {
                    let file = format!("single_{j}_inst_{idx}.bin");
                    write_bin(&file, bytes);
                    streams_json.push(json!({
                        "addr": addr,
                        "len": bytes.len(),
                        "file": file,
                    }));
                }
                let in_file = format!("single_{j}_input.bin");
                write_bin(&in_file, &snap.input);
                singles_json.push(json!({
                    "slot_index": j,
                    "expert_id": expert_ids[j],
                    "slot": chosen_slots[j],
                    "template": single_name,
                    "used_cached_program": meta.single_used_cached,
                    "mode": core_mode_str(single_mode),
                    "core_mask": snap.core_mask,
                    "boots": boots_json,
                    "streams": streams_json,
                    "input": {
                        "addr": in_phy,
                        "len": snap.input.len(),
                        "file": in_file,
                    },
                    "output": {
                        "addr": out_phy,
                        "len": single_out_bytes,
                    },
                }));
            }

            let case_json = json!({
                "name": case_name,
                "layer": hdr.layer,
                "kind": kind,
                "shared_input": shared_input,
                "chain_len": chain_len,
                "group": group_idx,
                "expert_ids": expert_ids,
                "slots": chosen_slots,
                "k": k,
                "n": n,
                "in_act_bits": if in_is_16 { 16u8 } else { 8u8 },
                "out_act_bits": if out_is_16 { 16u8 } else { 8u8 },
                "w6": w6,
                "slot_out_bytes": single_out_bytes,
                "out_stride": meta.chain_out_stride,
                "weights_and_params": wp_json,
                "chain": {
                    "template": meta.chain_name,
                    "used_cached_program": meta.chain_used_cached,
                    "mode": core_mode_str(meta.chain_mode),
                    "core_mask": chain_snap.core_mask,
                    "boots": chain_boots_json,
                    "streams": chain_streams_json,
                    "input": {
                        "addr": in_phy,
                        "len": chain_snap.input.len(),
                        "file": "chain_input.bin",
                    },
                    "output": {
                        "addr": out_phy,
                        "len": meta.chain_total_out,
                    },
                },
                "singles": singles_json,
            });
            let json_text = serde_json::to_string_pretty(&case_json).unwrap();
            std::fs::write(case_dir.join("case.json"), json_text).unwrap();
            eprintln!(
                "dumped {case_name}: layer={} group={} slots={chosen_slots:?} experts={expert_ids:?}",
                hdr.layer, group_idx
            );
            remaining.remove(&(kind, chain_len));
        }

        layer.shutdown().unwrap();
        io.shutdown().unwrap();
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }

    assert!(
        remaining.is_empty(),
        "{pack_path}: missing chain cases {remaining:?}"
    );
}

#[test]
fn expert_stream_refuses_eviction_inside_running_layer() {
    let num_experts = 5usize;
    let top_k = 3usize;
    let router_w = lcg_f32_vec(num_experts * N, 0x3100u64, 0.25f32);
    let up_norms: Vec<f32> = (0usize..num_experts).map(|e| 700.0f32 + e as f32).collect();
    let (pack, dims) = single_group_layer_pack(
        ArchFamily::NemotronH,
        num_experts,
        top_k,
        0usize,
        &router_w,
        &up_norms,
    );
    let reader = Arc::new(N40PackArchive::open(&pack.0).unwrap());
    let plan = MoeLayerPlan::read_relu2(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap();
    let geom = geom_for_streamed(&[&plan], None);
    let placement = LayerExpertPlacement::all_streamed(num_experts);

    let mock = Arc::new(MockDevice::with_strict_dma());
    let dispatches = Arc::new(AtomicUsize::new(0usize));
    let seen = dispatches.clone();
    mock.set_compute_hook(Arc::new(move |_, _, _| {
        seen.fetch_add(1usize, Ordering::Relaxed);
    }));
    let dev: Arc<dyn Npu40Device> = mock.clone();
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
        .unwrap();
    let mut alloc = BankAllocator::new(4usize);
    let mut io =
        SharedIoArena::new(&dev, &mut alloc, 65_536usize, 65_536usize, false, true).unwrap();
    // Pool has only 2 slots while this token needs top_k = 3 distinct streamed experts.
    let mut pool = ExpertStreamPool::new(dev.clone(), &mut alloc, 2usize, geom).unwrap();
    let mut layer = MoeLayerDispatch::load_with_placement(
        &reader,
        Some(&reader),
        plan,
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
        true,
        0usize,
        Some(&placement),
    )
    .unwrap();
    assert!(layer.all_streamed_mmap_backed());
    let mut sc = MoeScratch::new_relu2(dims);
    let xn = lcg_f32_vec(N, 0x3200u64, 0.4f32);
    let mut dst = vec![0.0f32; N];
    let err = layer
        .forward_token_with_pool::<false>(
            &xn,
            &xn,
            64usize,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000u32,
            &mut sc,
            &mut dst,
            &mut 0u64,
            None,
            Some(&mut pool),
        )
        .expect_err("evicting a running-layer expert must be refused");
    assert!(
        err.to_string().contains("pinned by the running layer"),
        "{err}"
    );
    assert_eq!(dispatches.load(Ordering::Relaxed), 0usize);

    layer.shutdown().unwrap();
    io.shutdown().unwrap();
    drop(layer);
    drop(pool);
    drop(io);
    dev.unlock_cores(CoreSelection::all()).unwrap();
    assert_eq!(mock.active_ddr_allocations(), 0usize);
}

#[test]
fn expert_stream_failed_and_uncertain_transfer_guards_memory() {
    let num_experts = 5usize;
    let top_k = 2usize;
    let router_w = lcg_f32_vec(num_experts * N, 0x4100u64, 0.25f32);
    let up_norms: Vec<f32> = (0usize..num_experts).map(|e| 700.0f32 + e as f32).collect();
    let (pack, dims) = single_group_layer_pack(
        ArchFamily::NemotronH,
        num_experts,
        top_k,
        0usize,
        &router_w,
        &up_norms,
    );
    let reader = Arc::new(N40PackArchive::open(&pack.0).unwrap());
    let placement = LayerExpertPlacement::all_streamed(num_experts);
    let xn = lcg_f32_vec(N, 0x4200u64, 0.4f32);

    for uncertain in [false, true] {
        let plan = MoeLayerPlan::read_relu2(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap();
        let geom = geom_for_streamed(&[&plan], None);
        let mock = Arc::new(MockDevice::with_strict_dma());
        let dispatches = Arc::new(AtomicUsize::new(0usize));
        let seen = dispatches.clone();
        mock.set_compute_hook(Arc::new(move |_, _, _| {
            seen.fetch_add(1usize, Ordering::Relaxed);
        }));
        let dev: Arc<dyn Npu40Device> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4usize);
        let mut io =
            SharedIoArena::new(&dev, &mut alloc, 65_536usize, 65_536usize, false, true).unwrap();
        let mut pool = ExpertStreamPool::new(dev.clone(), &mut alloc, 2usize, geom).unwrap();
        let mut layer = MoeLayerDispatch::load_with_placement(
            &reader,
            Some(&reader),
            plan,
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
            0usize,
            Some(&placement),
        )
        .unwrap();
        let mut sc = MoeScratch::new_relu2(dims);
        let mut dst = vec![0.0f32; N];

        if uncertain {
            mock.fail_next_dma_stop();
        } else {
            mock.timeout_next_dma();
        }
        let err = layer
            .forward_token_with_pool::<false>(
                &xn,
                &xn,
                64usize,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000u32,
                &mut sc,
                &mut dst,
                &mut 0u64,
                None,
                Some(&mut pool),
            )
            .expect_err("failed expert stream DMA must return error");
        assert!(
            matches!(&err, ExtRuntimeError::Ioctl(e) if e.dma_uncertain() == uncertain),
            "uncertain={uncertain}: {err}"
        );
        assert_eq!(dispatches.load(Ordering::Relaxed), 0usize);

        // Subsequent attempts must fail because the pool / runner is aborted.
        assert!(
            layer
                .forward_token_with_pool::<false>(
                    &xn,
                    &xn,
                    64usize,
                    &PackBackend::Mock,
                    Some(&dev),
                    Some(&mut io),
                    1000u32,
                    &mut sc,
                    &mut dst,
                    &mut 0u64,
                    None,
                    Some(&mut pool),
                )
                .is_err()
        );
        assert_eq!(dispatches.load(Ordering::Relaxed), 0usize);

        let idle = io.confirm_idle(dev.as_ref(), 1000u32);
        assert_eq!(idle, !uncertain);
        drop(layer);
        drop(pool);
        drop(io);
        if idle {
            dev.unlock_cores(CoreSelection::all()).unwrap();
        }
        let stats = mock.stats();
        if uncertain {
            assert_eq!(mock.ddr_free_attempts(), 0u64);
            assert_eq!(
                mock.active_ddr_allocations(),
                stats.ddr_alloc_count as usize
            );
        } else {
            assert_eq!(mock.active_ddr_allocations(), 0usize);
        }
    }
}

#[test]
fn expert_stream_forward_block_multi_round_matches_cpu_sim_bit_exact() {
    let dims = MoeDims {
        hidden: N,
        num_experts: 5usize,
        top_k: 2usize,
        inter: N,
        shared_inter: N,
    };
    let up_n = 2usize * N;
    // Mixed width groups: up=[4, 8] bits, down=[2, 4] bits.
    let (up, mut entries) = mixed_bank(
        "layer_00_moe_up_",
        N,
        up_n,
        [4u8, 8u8],
        synthetic_global8_gemm,
    );
    let (down, down_entries) = mixed_bank(
        "layer_00_moe_down_",
        N,
        N,
        [2u8, 4u8],
        synthetic_global8_gemm,
    );
    entries.extend(down_entries);
    for (name, n) in [("shared_gate_up_proj", up_n), ("shared_down_proj", N)] {
        let w: Vec<u8> = (0usize..N * n)
            .map(|i| (((i * 13usize + 7usize) % 41usize) as i8 - 20i8) as u8)
            .collect();
        entries.push(SynthEntry::n40(
            format!("layer_00_{name}.n40"),
            synthetic_global8_gemm(N, n, &w, &synthetic_gemm_params(n, 30u8), 0.002f32),
        ));
    }
    // Construct router weights so row r selects expert (r % 5) first and touches all 5 experts.
    let mut router_w = lcg_f32_vec(5usize * N, 0x5100u64, 0.01f32);
    for e in 0usize..5usize {
        router_w[e * N + e] = 2.0f32;
        router_w[e * N + (e + 1usize) % 5usize] = 0.5f32;
    }
    entries.extend([
        SynthEntry::tensor("layer_00_moe_router_w", vec![5u64, N as u64], &router_w),
        SynthEntry::config_json(
            "layer_00_moe_meta.json",
            &json!({
                "version": 1u32,
                "num_experts": dims.num_experts,
                "top_k": dims.top_k,
                "moe_intermediate_size": dims.inter,
                "shared_intermediate_size": dims.shared_inter,
                "routed_scaling_factor": 1.0f32,
                "norm_topk_prob": true,
                "scoring": "sigmoid_with_bias_top_k",
                "activation": {"kind": "swiglu"},
                "up_bank": up,
                "down_bank": down,
            }),
        ),
    ]);
    let pack = write_synthetic_pack_full(
        ArchFamily::MiniCpm5MoE,
        json!({}),
        false,
        None,
        &entries,
        &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    );
    let reader = Arc::new(N40PackArchive::open(&pack.0).unwrap());

    let rows = MOE_PREFILL_BLOCK_ROWS;
    let mut xn_raw_rows = vec![0.0f32; rows * N];
    let mut xn_rot_rows = vec![0.0f32; rows * N];
    for r in 0usize..rows {
        let mut row = lcg_f32_vec(N, 0x5200u64 + r as u64, 0.25f32);
        row[r % 5usize] = 10.0f32;
        xn_raw_rows[r * N..(r + 1usize) * N].copy_from_slice(&row);
        fwht_blocks_inplace(&mut row, 64usize);
        xn_rot_rows[r * N..(r + 1usize) * N].copy_from_slice(&row);
    }

    // Reference: CpuSim row-by-row.
    let mut sim_layer = MoeLayerDispatch::load(
        &reader,
        MoeLayerPlan::read(&reader, 0usize, dims).unwrap(),
        &PackBackend::CpuSim,
        None,
        &mut BankAllocator::new(4usize),
        None,
        true,
    )
    .unwrap();
    let mut sc = MoeScratch::new(dims);
    let mut want_rows = vec![0.0f32; rows * N];
    for r in 0usize..rows {
        sim_layer
            .forward_token::<false>(
                &xn_raw_rows[r * N..(r + 1usize) * N],
                &xn_rot_rows[r * N..(r + 1usize) * N],
                64usize,
                &PackBackend::CpuSim,
                None,
                None,
                1000u32,
                &mut sc,
                &mut want_rows[r * N..(r + 1usize) * N],
                &mut 0u64,
                None,
            )
            .unwrap();
    }

    // MockDevice with strict_busy_dma=true, all 5 experts streamed across a 2-slot pool (3 rounds).
    let plan = MoeLayerPlan::read(&reader, 0usize, dims).unwrap();
    let geom = geom_for_streamed(&[&plan], None);
    let placement = LayerExpertPlacement::all_streamed(dims.num_experts);
    let mock = Arc::new(MockDevice::with_strict_dma());
    mock.set_exec_model(std::time::Duration::from_micros(20u64), true);
    mock.set_compute_hook(weight_reading_gemm_hook());
    let dev: Arc<dyn Npu40Device> = mock.clone();
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
        .unwrap();
    let mut alloc = BankAllocator::new(4usize);
    let mut io =
        SharedIoArena::new(&dev, &mut alloc, 65_536usize, 65_536usize, false, true).unwrap();
    let mut pool = ExpertStreamPool::new(dev.clone(), &mut alloc, 2usize, geom).unwrap();
    let mut dev_layer = MoeLayerDispatch::load_with_placement(
        &reader,
        Some(&reader),
        plan,
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
        true,
        0usize,
        Some(&placement),
    )
    .unwrap();
    assert!(dev_layer.all_streamed_mmap_backed());

    let mut got_rows = vec![0.0f32; rows * N];
    dev_layer
        .forward_block::<false>(
            rows,
            0usize,
            &xn_raw_rows,
            &xn_rot_rows,
            64usize,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000u32,
            &mut sc,
            &mut got_rows,
            &mut 0u64,
            None,
            Some(&mut pool),
        )
        .unwrap();

    for (i, (&g, &w)) in got_rows.iter().zip(&want_rows).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "multi-round forward_block[{i}]: {g} != {w}"
        );
    }
    let snap = pool.snapshot();
    assert_eq!(snap.misses, 5u64);
    assert_eq!(snap.hits + snap.misses, (rows * dims.top_k) as u64);
    assert!(snap.bytes_streamed > 0u64);

    dev_layer.shutdown().unwrap();
    pool.shutdown().unwrap();
    io.shutdown().unwrap();
    drop(dev_layer);
    drop(pool);
    drop(io);
    dev.unlock_cores(CoreSelection::all()).unwrap();
    assert_eq!(mock.active_ddr_allocations(), 0usize);
}

#[test]
fn expert_budget_plan_uses_single_pool_and_prefill_order() {
    let num_experts = 5usize;
    let top_k = 3usize;
    let router_w = lcg_f32_vec(num_experts * N, 0x6100u64, 0.25f32);
    let up_norms: Vec<f32> = (0usize..num_experts).map(|e| 700.0f32 + e as f32).collect();
    let (pack, dims) = single_group_layer_pack(
        ArchFamily::NemotronH,
        num_experts,
        top_k,
        0usize,
        &router_w,
        &up_norms,
    );
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let plan0 = MoeLayerPlan::read_relu2(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap();
    let plan1 = MoeLayerPlan::read_relu2(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap();
    let plans = [&plan0, &plan1];
    let geom = geom_for_streamed(&plans, None);

    // Below max_top_k slots must be refused.
    let min_ddr = geom.pool_ddr_bytes(top_k).unwrap();
    let Err(err) = ExpertBudgetPlan::plan_bytes(&plans, min_ddr - 1u64) else {
        panic!("budget smaller than max_top_k slots must fail");
    };
    assert!(
        err.to_string().contains("minimum 3 streaming slot"),
        "{err}"
    );

    // Partial budget: nothing is fixed; entire budget becomes pool slots, with prefill order
    // (layer 0 expert 0, layer 1 expert 0, layer 0 expert 1, layer 1 expert 1, ...).
    let four_slot_ddr = geom.pool_ddr_bytes(4usize).unwrap();
    let partial = ExpertBudgetPlan::plan_bytes(&plans, four_slot_ddr).unwrap();
    assert!(partial.pool_slots() >= 4usize && partial.pool_slots() < 2usize * num_experts);
    for l in 0usize..2usize {
        for e in 0usize..num_experts {
            assert!(!partial.layer(l).is_fixed(e));
        }
    }
    let order = partial.prefill_order();
    assert_eq!(order.len(), partial.pool_slots());
    assert_eq!(
        &order[..4usize],
        &[
            (0usize, 0usize),
            (1usize, 0usize),
            (0usize, 1usize),
            (1usize, 1usize)
        ]
    );

    // Budget fitting all experts fixed: pool_slots == 0, every expert fixed, empty prefill order.
    let all_fit = ExpertBudgetPlan::plan_bytes(&plans, 64u64 * 1024u64 * 1024u64).unwrap();
    assert_eq!(all_fit.pool_slots(), 0usize);
    assert!(all_fit.prefill_order().is_empty());
    for l in 0usize..2usize {
        for e in 0usize..num_experts {
            assert!(all_fit.layer(l).is_fixed(e));
        }
    }
}

/// `forward_token_with_pool` and `forward_block` with an mmap-backed prefilled pool give
/// bit-identical outputs to unbudgeted `forward_token` for `ClampedGlu` with up/down biases.
#[test]
fn expert_stream_clamped_glu_with_biases_matches_no_pool_bit_exact() {
    let num_experts = 6usize;
    let top_k = 2usize;
    let dims = MoeDims {
        hidden: N,
        num_experts,
        top_k,
        inter: N,
        shared_inter: 0usize,
    };
    let build_bank = |prefix: &str, k: usize, n: usize| {
        let weight_bytes = k * n;
        let bank_bytes = weight_bytes / 4usize;
        let ids: Vec<usize> = (0usize..num_experts).collect();
        let name = |s: &str| format!("{prefix}g0_{s}");
        let weights = |e: usize| -> Vec<u8> {
            (0usize..weight_bytes)
                .map(|i| (((i * 17usize + e * 29usize + 3usize) % 53usize) as i8 - 26i8) as u8)
                .collect()
        };
        let prm = |e: usize| synthetic_gemm_params(n, 28u8 + (e % 2usize) as u8);
        let mut entries = vec![SynthEntry::n40(
            name("tmpl.n40"),
            synthetic_global8_gemm(k, n, &weights(0usize), &prm(0usize), 0.16f32),
        )];
        for b in 0usize..4usize {
            let slab: Vec<u8> = ids
                .iter()
                .flat_map(|&e| weights(e)[b * bank_bytes..(b + 1usize) * bank_bytes].to_vec())
                .collect();
            entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
        }
        let prm_slab: Vec<u8> = ids.iter().flat_map(|&e| prm(e)).collect();
        entries.push(SynthEntry::raw_bytes(name("prm"), prm_slab));
        let scales: Vec<f32> = ids
            .iter()
            .flat_map(|&e| (0usize..n).map(move |i| 0.08f32 * (1usize + (e + i) % 3usize) as f32))
            .collect();
        entries.push(SynthEntry::tensor(
            name("scales"),
            vec![scales.len() as u64],
            &scales,
        ));
        let l2s: Vec<f32> = ids
            .iter()
            .map(|&e| 1800.0f32 + e as f32 * 40.0f32)
            .collect();
        entries.push(SynthEntry::tensor(name("l2"), vec![l2s.len() as u64], &l2s));
        let bank = json!({
            "k": k,
            "n": n,
            "groups": [{
                "bits": 8u8,
                "template_n40": name("tmpl.n40"),
                "expert_ids": ids,
                "weg_entries": (0usize..4usize).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
                "weg_per_expert_bytes": vec![bank_bytes; 4usize],
                "prm_entry": name("prm"),
                "prm_per_expert_bytes": n / 64usize * 512usize,
                "out_scales_entry": name("scales"),
                "out_scales_per_expert": n,
                "max_w_l2_entry": name("l2"),
                "chains": [],
            }],
        });
        (bank, entries)
    };

    let (up, mut entries) = build_bank("layer_00_moe_up_", N, 2usize * N);
    let (down, down_entries) = build_bank("layer_00_moe_down_", N, N);
    entries.extend(down_entries);
    let router_w = lcg_f32_vec(num_experts * N, 0x8100u64, 0.25f32);
    let router_b = lcg_f32_vec(num_experts, 0x8101u64, 0.35f32);
    let up_bias = lcg_f32_vec(num_experts * 2usize * N, 0x8102u64, 0.6f32);
    let down_bias = lcg_f32_vec(num_experts * N, 0x8103u64, 0.4f32);
    entries.extend([
        SynthEntry::tensor(
            "layer_00_moe_router_w",
            vec![num_experts as u64, N as u64],
            &router_w,
        ),
        SynthEntry::tensor(
            "layer_00_moe_router_bias",
            vec![num_experts as u64],
            &router_b,
        ),
        SynthEntry::tensor(
            "layer_00_moe_gate_up_bias",
            vec![num_experts as u64, (2usize * N) as u64],
            &up_bias,
        ),
        SynthEntry::tensor(
            "layer_00_moe_down_bias",
            vec![num_experts as u64, N as u64],
            &down_bias,
        ),
        SynthEntry::config_json(
            "layer_00_moe_meta.json",
            &json!({
                "version": 1u32,
                "num_experts": dims.num_experts,
                "top_k": dims.top_k,
                "moe_intermediate_size": dims.inter,
                "shared_intermediate_size": 0usize,
                "routed_scaling_factor": 1.0f32,
                "norm_topk_prob": true,
                "scoring": "softmax_top_k",
                "activation": {"kind": "clamped_glu", "alpha": 1.702f32, "limit": 7.0f32},
                "up_bank": up,
                "down_bank": down,
            }),
        ),
    ]);
    let pack = write_synthetic_pack_full(
        ArchFamily::GptOss,
        json!({}),
        false,
        None,
        &entries,
        &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    );
    let reader = Arc::new(N40PackArchive::open(&pack.0).unwrap());

    let rows = 4usize;
    let mut xn_raw_rows = vec![0.0f32; rows * N];
    let mut xn_rot_rows = vec![0.0f32; rows * N];
    for r in 0usize..rows {
        let mut row = lcg_f32_vec(N, 0x8200u64 + r as u64, 0.35f32);
        xn_raw_rows[r * N..(r + 1usize) * N].copy_from_slice(&row);
        fwht_blocks_inplace(&mut row, 64usize);
        xn_rot_rows[r * N..(r + 1usize) * N].copy_from_slice(&row);
    }

    // Reference: unbudgeted forward_token on MockDevice without pool.
    let mock_ref = Arc::new(MockDevice::with_strict_dma());
    mock_ref.set_compute_hook(weight_reading_gemm_hook());
    let dev_ref: Arc<dyn Npu40Device> = mock_ref.clone();
    dev_ref
        .lock_cores(CoreSelection::all(), LockCoreMode::All)
        .unwrap();
    let mut alloc_ref = BankAllocator::new(4usize);
    let mut io_ref = SharedIoArena::new(
        &dev_ref,
        &mut alloc_ref,
        65_536usize,
        65_536usize,
        false,
        true,
    )
    .unwrap();
    let mut layer_ref = MoeLayerDispatch::load(
        &reader,
        MoeLayerPlan::read_clamped_glu(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap(),
        &PackBackend::Mock,
        Some(&dev_ref),
        &mut alloc_ref,
        Some(&io_ref),
        true,
    )
    .unwrap();
    let mut sc = MoeScratch::new_clamped_glu(dims);
    let mut want_rows = vec![0.0f32; rows * N];
    for r in 0usize..rows {
        layer_ref
            .forward_token::<false>(
                &xn_raw_rows[r * N..(r + 1usize) * N],
                &xn_rot_rows[r * N..(r + 1usize) * N],
                64usize,
                &PackBackend::Mock,
                Some(&dev_ref),
                Some(&mut io_ref),
                1000u32,
                &mut sc,
                &mut want_rows[r * N..(r + 1usize) * N],
                &mut 0u64,
                None,
            )
            .unwrap();
    }
    layer_ref.shutdown().unwrap();
    io_ref.shutdown().unwrap();
    drop(layer_ref);
    drop(io_ref);
    dev_ref.unlock_cores(CoreSelection::all()).unwrap();

    // Pooled: all experts streamed through a 3-slot mmap-backed prefilled pool.
    let plan = MoeLayerPlan::read_clamped_glu(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap();
    let geom = geom_for_streamed(&[&plan], None);
    let placement = LayerExpertPlacement::all_streamed(num_experts);
    let mock = Arc::new(MockDevice::with_strict_dma());
    mock.set_compute_hook(weight_reading_gemm_hook());
    let dev: Arc<dyn Npu40Device> = mock.clone();
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
        .unwrap();
    let mut alloc = BankAllocator::new(4usize);
    let mut io =
        SharedIoArena::new(&dev, &mut alloc, 65_536usize, 65_536usize, false, true).unwrap();
    let mut pool = ExpertStreamPool::new(dev.clone(), &mut alloc, 3usize, geom).unwrap();
    let mut layer = MoeLayerDispatch::load_with_placement(
        &reader,
        Some(&reader),
        plan,
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
        true,
        0usize,
        Some(&placement),
    )
    .unwrap();
    assert!(layer.all_streamed_mmap_backed());
    pool.prefill_experts(
        &[(0usize, 0usize), (0usize, 1usize), (0usize, 2usize)],
        |_, eid| layer.host_expert_payload(eid),
    )
    .unwrap();
    assert_eq!(pool.snapshot().misses, 0u64);

    let mut got_tok_rows = vec![0.0f32; rows * N];
    for r in 0usize..rows {
        layer
            .forward_token_with_pool::<false>(
                &xn_raw_rows[r * N..(r + 1usize) * N],
                &xn_rot_rows[r * N..(r + 1usize) * N],
                64usize,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000u32,
                &mut sc,
                &mut got_tok_rows[r * N..(r + 1usize) * N],
                &mut 0u64,
                None,
                Some(&mut pool),
            )
            .unwrap();
    }
    let mut got_blk_rows = vec![0.0f32; rows * N];
    layer
        .forward_block::<false>(
            rows,
            0usize,
            &xn_raw_rows,
            &xn_rot_rows,
            64usize,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000u32,
            &mut sc,
            &mut got_blk_rows,
            &mut 0u64,
            None,
            Some(&mut pool),
        )
        .unwrap();

    for (i, ((&gt, &gb), &w)) in got_tok_rows
        .iter()
        .zip(&got_blk_rows)
        .zip(&want_rows)
        .enumerate()
    {
        assert_eq!(
            gt.to_bits(),
            w.to_bits(),
            "clamped_glu token_with_pool[{i}]: {gt} != {w}"
        );
        assert_eq!(
            gb.to_bits(),
            w.to_bits(),
            "clamped_glu forward_block[{i}]: {gb} != {w}"
        );
    }

    layer.shutdown().unwrap();
    pool.shutdown().unwrap();
    io.shutdown().unwrap();
    drop(layer);
    drop(pool);
    drop(io);
    dev.unlock_cores(CoreSelection::all()).unwrap();
    assert_eq!(mock.active_ddr_allocations(), 0usize);
}

/// With a 2-slot pool shared across 5 mixed-width streamed experts, every dispatched expert
/// program (across both `forward_token_with_pool` and multi-round `forward_block`, with and
/// without completion polling, and after pool slots are evicted and reused) must load from card
/// DDR addresses holding the exact weight bytes (all four banks) and parameter bytes of that
/// expert from the pack.
#[allow(clippy::type_complexity, clippy::needless_range_loop)]
#[test]
fn relocated_pool_streams_read_each_experts_own_bytes_after_reuse() {
    let num_experts = 5usize;
    let top_k = 2usize;
    let pool_slots = 2usize;
    let dims = MoeDims {
        hidden: N,
        num_experts,
        top_k,
        inter: N,
        shared_inter: 0usize,
    };
    let (up, mut entries) =
        mixed_bank("layer_00_moe_up_", N, N, [4u8, 8u8], synthetic_global8_gemm);
    let (down, down_entries) = mixed_bank(
        "layer_00_moe_down_",
        N,
        N,
        [2u8, 4u8],
        synthetic_global8_gemm,
    );
    entries.extend(down_entries);
    let mut router_w = vec![0.0f32; num_experts * N];
    for e in 0usize..num_experts {
        router_w[e * N + e] = 1.0f32;
    }
    entries.extend([
        SynthEntry::tensor(
            "layer_00_moe_router_w",
            vec![num_experts as u64, N as u64],
            &router_w,
        ),
        SynthEntry::config_json(
            "layer_00_moe_meta.json",
            &json!({
                "version": 1u32,
                "num_experts": dims.num_experts,
                "top_k": dims.top_k,
                "moe_intermediate_size": dims.inter,
                "shared_intermediate_size": dims.shared_inter,
                "routed_scaling_factor": 1.0f32,
                "norm_topk_prob": true,
                "scoring": "sigmoid_with_bias_top_k",
                "activation": {"kind": "relu2"},
                "up_bank": up,
                "down_bank": down,
            }),
        ),
    ]);
    let pack = write_synthetic_pack_full(
        ArchFamily::NemotronH,
        json!({}),
        false,
        None,
        &entries,
        &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    );
    let reader = Arc::new(N40PackArchive::open(&pack.0).unwrap());

    struct ExpectedExpertBytes {
        weg: [Vec<u8>; 4],
        prm: Vec<u8>,
    }
    let read_bank_expected = |bank: &BankPlan| -> Vec<ExpectedExpertBytes> {
        let mut out: Vec<Option<ExpectedExpertBytes>> =
            (0usize..num_experts).map(|_| None).collect();
        for g in &bank.groups {
            let weg_slabs: [Vec<u8>; 4] = std::array::from_fn(|b| {
                reader
                    .read_entry(g.meta.weg_entries[b].as_deref().unwrap())
                    .unwrap()
            });
            let prm_slab = reader.read_entry(&g.meta.prm_entry).unwrap();
            let prm_per = g.meta.prm_per_expert_bytes;
            for (slot, &eid) in g.meta.expert_ids.iter().enumerate() {
                let weg = std::array::from_fn(|b| {
                    let per = g.meta.weg_per_expert_bytes[b];
                    weg_slabs[b][slot * per..(slot + 1usize) * per].to_vec()
                });
                let prm = prm_slab[slot * prm_per..(slot + 1usize) * prm_per].to_vec();
                out[eid] = Some(ExpectedExpertBytes { weg, prm });
            }
        }
        out.into_iter().map(Option::unwrap).collect()
    };

    let ref_plan = MoeLayerPlan::read_relu2(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap();
    let expected_pack = Arc::new([
        read_bank_expected(&ref_plan.up),
        read_bank_expected(&ref_plan.down),
    ]);

    // 15 tokens cycling through pairs (t % 5, (t + 1) % 5) so every expert is evicted and
    // reloaded into reused pool slots, including same-group slot reuse on `store.resident`.
    let n_tokens = 15usize;
    let mut xn_raw_tokens = Vec::with_capacity(n_tokens);
    let mut xn_rot_tokens = Vec::with_capacity(n_tokens);
    for t in 0usize..n_tokens {
        let mut row = lcg_f32_vec(N, 0x9100u64 + t as u64, 0.05f32);
        row[t % num_experts] = 6.0f32;
        row[(t + 1usize) % num_experts] = 4.0f32;
        xn_raw_tokens.push(row.clone());
        fwht_blocks_inplace(&mut row, 64usize);
        xn_rot_tokens.push(row);
    }

    let mut sim_layer = MoeLayerDispatch::load(
        &reader,
        ref_plan,
        &PackBackend::CpuSim,
        None,
        &mut BankAllocator::new(4usize),
        None,
        true,
    )
    .unwrap();
    let mut sc = MoeScratch::new_relu2(dims);
    let mut want_tokens = Vec::with_capacity(n_tokens);
    for t in 0usize..n_tokens {
        let mut y = vec![0.0f32; N];
        sim_layer
            .forward_token::<false>(
                &xn_raw_tokens[t],
                &xn_rot_tokens[t],
                64usize,
                &PackBackend::CpuSim,
                None,
                None,
                1000u32,
                &mut sc,
                &mut y,
                &mut 0u64,
                None,
            )
            .unwrap();
        want_tokens.push(y);
    }

    // With every expert in the pool, and with experts 0 and 3 fixed and their programs kept.
    let placements = [
        LayerExpertPlacement::all_streamed(num_experts),
        LayerExpertPlacement {
            fixed: vec![true, false, false, true, false],
        },
    ];
    for (poll, placement) in [false, true]
        .into_iter()
        .flat_map(|poll| placements.iter().map(move |p| (poll, p)))
    {
        let all_streamed = !placement.fixed.contains(&true);
        let plan = MoeLayerPlan::read_relu2(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap();
        let geom = geom_for_streamed(&[&plan], None);
        let mock = Arc::new(MockDevice::with_strict_dma());
        mock.set_exec_model(std::time::Duration::from_micros(50u64), true);
        let dev: Arc<dyn Npu40Device> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4usize);
        let mut io =
            SharedIoArena::new(&dev, &mut alloc, 65_536usize, 65_536usize, false, true).unwrap();
        io.set_done_poll(poll);
        let (in_phy, out_phy) = io.phys();
        let mut pool = ExpertStreamPool::new(dev.clone(), &mut alloc, pool_slots, geom).unwrap();
        let mut layer = MoeLayerDispatch::load_with_placement(
            &reader,
            Some(&reader),
            plan,
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
            0usize,
            Some(placement),
        )
        .unwrap();
        assert!(layer.all_streamed_mmap_backed());
        with_program_limit(None, || {
            MoeLayerDispatch::place_programs(
                std::iter::once(&mut layer),
                Some(&dev),
                &mut alloc,
                false,
            )
        })
        .unwrap();
        for group in layer.up_bank.groups.iter().chain(&layer.down_bank.groups) {
            // Frame 0 for the streamed experts, and one for the fixed expert.
            assert_eq!(
                device_experts(group).frames.holders().len(),
                if all_streamed { 1 } else { 2 }
            );
        }

        let expected_queue: Arc<Mutex<std::collections::VecDeque<(usize, usize)>>> =
            Arc::new(Mutex::new(std::collections::VecDeque::new()));
        let addr_occupants: Arc<Mutex<BTreeMap<(usize, u64), BTreeSet<usize>>>> =
            Arc::new(Mutex::new(BTreeMap::new()));
        let dispatches_checked = Arc::new(AtomicUsize::new(0usize));

        let gemm_hook = weight_reading_gemm_hook();
        let queue_hook = expected_queue.clone();
        let pack_hook = expected_pack.clone();
        let occ_hook = addr_occupants.clone();
        let checked_hook = dispatches_checked.clone();
        mock.set_compute_hook(Arc::new(move |sel, cq, mem| {
            fn word(mem: &MockMemorySpace, addr: u64, word: u64) -> u32 {
                let mut b = [0u8; 8];
                mem.read(addr + word * 8u64, &mut b);
                npu40_n40::decode_wire_word(b).1
            }
            assert!(sel.cores[0] && sel.cores[5], "both clusters start together");
            let (bank_idx, eid) = queue_hook
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected expert dispatch");
            let want = &pack_hook[bank_idx][eid];
            let mut w0_addr = 0u64;
            for cl in 0usize..2usize {
                let boot = core_seq_to_imem_addr(cl * 5usize).unwrap();
                let ctrl_bank = u64::from((word(mem, boot, 6u64) >> 8) & 0xfu32);
                let ctrl = (ctrl_bank << 32) | u64::from(word(mem, boot, 1u64));
                for c in 0usize..4usize {
                    let gcore = cl * 4usize + c;
                    let lbank =
                        u64::from((word(mem, ctrl, 12u64 + 3u64 * c as u64) >> 8) & 0xfu32);
                    let local = (lbank << 32) | u64::from(word(mem, ctrl, 10u64 + 3u64 * c as u64));

                    let in_bank = u64::from((word(mem, local, 13u64) >> 8) & 0xfu32);
                    let in_at = (in_bank << 32) | u64::from(word(mem, local, 9u64));
                    assert_eq!(
                        in_at, in_phy,
                        "poll={poll} bank={bank_idx} eid={eid} gcore={gcore} input addr"
                    );

                    let out_bank = u64::from(word(mem, local, 18u64) & 0xfu32);
                    let out_at = (out_bank << 32) | u64::from(word(mem, local, 15u64));
                    let want_out = out_phy + (gcore as u64) * ((N / 512usize) as u64) * 128u64;
                    assert_eq!(
                        out_at, want_out,
                        "poll={poll} bank={bank_idx} eid={eid} gcore={gcore} output addr"
                    );

                    for b in 0usize..4usize {
                        let i = b as u64;
                        let wbank = u64::from((word(mem, local, 20u64 + 2u64 * i) >> 8) & 0xfu32);
                        let waddr = (wbank << 32) | u64::from(word(mem, local, 19u64 + 2u64 * i));
                        if cl == 0usize && c == 0usize && b == 0usize {
                            w0_addr = waddr;
                        }
                        let mut got = vec![0u8; want.weg[b].len()];
                        mem.read(waddr, &mut got);
                        assert_eq!(
                            got, want.weg[b],
                            "poll={poll} bank={bank_idx} eid={eid} gcore={gcore} weg bank {b} at 0x{waddr:010x}"
                        );
                    }
                    let pbank = u64::from((word(mem, local, 28u64) >> 8) & 0xfu32);
                    let paddr = (pbank << 32) | u64::from(word(mem, local, 27u64));
                    let mut got_p = vec![0u8; want.prm.len()];
                    mem.read(paddr, &mut got_p);
                    assert_eq!(
                        got_p, want.prm,
                        "poll={poll} bank={bank_idx} eid={eid} gcore={gcore} prm at 0x{paddr:010x}"
                    );
                }
            }
            occ_hook
                .lock()
                .unwrap()
                .entry((bank_idx, w0_addr))
                .or_default()
                .insert(eid);
            checked_hook.fetch_add(1usize, Ordering::Relaxed);
            gemm_hook(sel, cq, mem);
        }));

        // 1. Decode path (`forward_token_with_pool`) across 15 tokens.
        let mut routed = Vec::new();
        for t in 0usize..n_tokens {
            layer.router.route_into(&xn_raw_tokens[t], &mut routed);
            assert_eq!(
                [routed[0].0, routed[1].0],
                [t % num_experts, (t + 1usize) % num_experts]
            );
            {
                let mut q = expected_queue.lock().unwrap();
                for &(eid, _) in &routed {
                    q.push_back((0usize, eid));
                }
                for &(eid, _) in &routed {
                    q.push_back((1usize, eid));
                }
            }
            let mut got = vec![0.0f32; N];
            layer
                .forward_token_with_pool::<false>(
                    &xn_raw_tokens[t],
                    &xn_rot_tokens[t],
                    64usize,
                    &PackBackend::Mock,
                    Some(&dev),
                    Some(&mut io),
                    1000u32,
                    &mut sc,
                    &mut got,
                    &mut 0u64,
                    None,
                    Some(&mut pool),
                )
                .unwrap();
            assert!(expected_queue.lock().unwrap().is_empty());
            for (i, (&g, &w)) in got.iter().zip(&want_tokens[t]).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "poll={poll} token {t}[{i}]: {g} != {w}"
                );
            }
        }

        // 2. Multi-round prompt block path (`forward_block`) across 10 rows (3 rounds on 2 slots).
        let blk_rows = 10usize;
        let blk_raw: Vec<f32> = xn_raw_tokens[..blk_rows]
            .iter()
            .flat_map(|v| v.iter().copied())
            .collect();
        let blk_rot: Vec<f32> = xn_rot_tokens[..blk_rows]
            .iter()
            .flat_map(|v| v.iter().copied())
            .collect();
        let mut counts = vec![0usize; num_experts];
        for r in 0usize..blk_rows {
            layer.router.route_into(&xn_raw_tokens[r], &mut routed);
            for &(eid, _) in &routed {
                counts[eid] += 1usize;
            }
        }
        let mut order: Vec<usize> = (0usize..num_experts)
            .filter(|&e| counts[e] > 0usize)
            .collect();
        order.sort_by_key(|&e| !placement.is_fixed(e));
        order.sort_by_key(|&e| !placement.is_fixed(e) && !pool.is_resident(0usize, e));
        {
            let mut q = expected_queue.lock().unwrap();
            for &eid in &order {
                for _ in 0usize..counts[eid] {
                    q.push_back((0usize, eid));
                    q.push_back((1usize, eid));
                }
            }
        }
        let mut blk_got = vec![0.0f32; blk_rows * N];
        layer
            .forward_block::<false>(
                blk_rows,
                0usize,
                &blk_raw,
                &blk_rot,
                64usize,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000u32,
                &mut sc,
                &mut blk_got,
                &mut 0u64,
                None,
                Some(&mut pool),
            )
            .unwrap();
        assert!(expected_queue.lock().unwrap().is_empty());
        for r in 0usize..blk_rows {
            for (i, (&g, &w)) in blk_got[r * N..(r + 1usize) * N]
                .iter()
                .zip(&want_tokens[r])
                .enumerate()
            {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "poll={poll} block row {r}[{i}]: {g} != {w}"
                );
            }
        }

        let want_dispatches = (n_tokens + blk_rows) * top_k * 2usize;
        assert_eq!(dispatches_checked.load(Ordering::Relaxed), want_dispatches);
        if !all_streamed {
            for group in layer.up_bank.groups.iter().chain(&layer.down_bank.groups) {
                let holders = device_experts(group).frames.holders();
                assert!(matches!(
                    holders,
                    [
                        Some(ResidentProgram::Pool(_)),
                        Some(ResidentProgram::Fixed(0))
                    ]
                ));
            }
        }
        let occ = addr_occupants.lock().unwrap();
        for bank_idx in (0usize..2usize).filter(|_| all_streamed) {
            let slot_sets: Vec<&BTreeSet<usize>> = occ
                .iter()
                .filter(|&(&(b, _), _)| b == bank_idx)
                .map(|(_, s)| s)
                .collect();
            assert_eq!(
                slot_sets.len(),
                pool_slots,
                "poll={poll} bank={bank_idx}: expected exactly {pool_slots} pool slot addresses"
            );
            assert!(
                slot_sets.iter().all(|s| s.len() >= 2usize),
                "poll={poll} bank={bank_idx}: every pool slot must be reused across multiple experts: {slot_sets:?}"
            );
            let all_seen: BTreeSet<usize> =
                slot_sets.iter().flat_map(|s| s.iter().copied()).collect();
            assert_eq!(all_seen.len(), num_experts);
        }

        layer.shutdown().unwrap();
        pool.shutdown().unwrap();
        io.shutdown().unwrap();
        drop(layer);
        drop(pool);
        drop(io);
        dev.unlock_cores(CoreSelection::all()).unwrap();
        assert_eq!(mock.active_ddr_allocations(), 0usize);
    }
}

#[test]
fn expert_budget_plan_caps_pool_slabs_at_bank_limit_and_alloc_error_suggests_lowering() {
    let num_experts = 5usize;
    let top_k = 3usize;
    let router_w = lcg_f32_vec(num_experts * N, 0x6200u64, 0.25f32);
    let up_norms: Vec<f32> = (0usize..num_experts).map(|e| 700.0f32 + e as f32).collect();
    let (pack, dims) = single_group_layer_pack(
        ArchFamily::NemotronH,
        num_experts,
        top_k,
        0usize,
        &router_w,
        &up_norms,
    );
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let plan0 = MoeLayerPlan::read_relu2(&reader, 0usize, dims, &mut BTreeSet::new()).unwrap();
    let plans = vec![&plan0; 7_000usize];
    let budget_plan = ExpertBudgetPlan::plan(&plans, 4u64 * 4096u64).unwrap();
    let slots = budget_plan.pool_slots();
    assert!(slots > 0usize);
    let geom = budget_plan.slot_geom();
    let per_bank = geom.pool_bank_ddr_bytes(slots).unwrap();
    let max_bank_bytes = 4032u64 * 1024u64 * 1024u64;
    assert_eq!(BankAllocator::BANK_ALLOC_LIMIT, max_bank_bytes);
    for (b, &bytes) in per_bank.iter().enumerate() {
        assert!(
            bytes <= max_bank_bytes,
            "bank {b} slab {bytes} B exceeds 4032 MiB ({max_bank_bytes} B)"
        );
    }
    assert!(
        geom.pool_bank_ddr_bytes(slots + 1usize).is_err(),
        "expected next slot to exceed the 4032 MiB per-bank cap"
    );

    let mock = Arc::new(MockDevice::with_ddr_banks(1u32));
    let dev: Arc<dyn Npu40Device> = mock;
    let _hold = dev
        .alloc_ddr(BANK_STRIDE - 65_536u64, 12u8, Some(NPU40_DRAM_BASE))
        .unwrap();
    let mut alloc = BankAllocator::new(1usize);
    let err = ExpertStreamPool::new(dev, &mut alloc, 2usize, geom)
        .err()
        .expect("pool allocation on a full bank must fail")
        .to_string();
    assert!(err.contains("lower --expert-budget-mib"), "{err}");
}

#[test]
fn corrupted_streamed_expert_weights_refused_like_normal_load() {
    let pack = synthetic_moe_pack();
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let original = std::fs::read(&pack.0).unwrap();

    for entry in [
        "layer_01_moe_gate_up_g0_weg_b0",
        "layer_01_moe_gate_up_g0_prm",
    ] {
        let (start, end) = reader
            .entry_contiguous_range(entry)
            .unwrap_or_else(|| panic!("{entry} must be contiguous in synthetic_moe_pack"));
        assert!(end > start);
        let mut damaged_bytes = original.clone();
        damaged_bytes[start + (end - start) / 2] ^= 0x01;
        let damaged = TempPack(pack.0.with_extension(format!("corrupt.{entry}.n40pack")));
        std::fs::write(&damaged.0, &damaged_bytes).unwrap();

        let load = |budget: Option<u64>| {
            let mock = Arc::new(MockDevice::new());
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock));
            let res = PackLlmRunner::load(
                &damaged.0,
                PackLlmOptions {
                    backend: PackBackend::Mock,
                    max_seq_len: 16usize,
                    expert_budget_mib: budget,
                    ..PackLlmOptions::default()
                },
            );
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
            res.err()
                .unwrap_or_else(|| panic!("{entry} budget={budget:?}: damaged pack was accepted"))
        };

        let err_normal = load(None);
        let err_budget = load(Some(1u64));
        assert!(
            matches!(err_normal, ExtRuntimeError::Crc32Mismatch { .. }),
            "{entry} normal: {err_normal}"
        );
        assert!(
            matches!(err_budget, ExtRuntimeError::Crc32Mismatch { .. }),
            "{entry} budget: {err_budget}"
        );
        assert_eq!(err_budget.to_string(), err_normal.to_string(), "{entry}");
    }
}

#[test]
fn program_limit_is_a_whole_number_of_mib() {
    use super::frames::program_limit_from;
    for (raw, want) in [
        (None, None),
        (Some(""), None),
        (Some("0"), Some(0)),
        (Some("off"), Some(0)),
        (Some(" 96 "), Some(96 << 20)),
        (Some("-1"), Some(0)),
        (Some("2.5"), Some(0)),
    ] {
        assert_eq!(program_limit_from(raw), want, "{raw:?}");
    }
}

/// Builds a template from `k`, `n`, the weights, the parameters and the output scale.
type Gemm = fn(usize, usize, &[u8], &[u8], f32) -> Vec<u8>;

/// [`two_group_bank`] on a mock that computes from the relocated addresses.
struct FrameRig {
    audit: Arc<SlotAudit>,
    dev: Arc<dyn Npu40Device>,
    alloc: BankAllocator,
    io: SharedIoArena,
    bank: MoeExpertBank,
    x: Vec<f32>,
    /// The CPU simulator's output of every expert.
    want: Vec<Vec<f32>>,
}

impl FrameRig {
    fn new(gemm: Gemm) -> Self {
        let (meta, entries) = mixed_bank_with_template("", K, N, [8, 8], gemm);
        let pack = write_pack(&entries);
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let x: Vec<f32> = (0..K)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03)
            .collect();
        let mut sim = MoeExpertBank::load(
            &reader,
            plan(&reader, &meta, (K, N), 5).unwrap(),
            &PackBackend::CpuSim,
            None,
            &mut BankAllocator::new(4),
            None,
            true,
        )
        .unwrap();
        let want = run_all(&mut sim, &x, N, None, None);
        let audit = Arc::new(SlotAudit {
            device: MockDevice::with_strict_dma(),
            ..SlotAudit::default()
        });
        audit.device.set_compute_hook(weight_reading_gemm_hook());
        let dev: Arc<dyn Npu40Device> = audit.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
        let bank = MoeExpertBank::load(
            &reader,
            plan(&reader, &meta, (K, N), 5).unwrap(),
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        Self {
            audit,
            dev,
            alloc,
            io,
            bank,
            x,
            want,
        }
    }

    fn share_out(&mut self, limit: Option<u64>) -> Result<(usize, usize, u64)> {
        let groups = self.bank.groups.iter_mut();
        MoeLayerDispatch::share_out(groups, limit, &self.dev, &mut self.alloc)
    }

    /// At most `count` more frames for every group.
    fn add_frames(&mut self, count: u64) {
        for group in &mut self.bank.groups {
            let mut wish = group.frame_wish().unwrap();
            wish.frames = wish.frames.min(count);
            let bytes = group
                .add_frames(&wish, u64::MAX, &self.dev, &mut self.alloc)
                .unwrap();
            assert_ne!(bytes, 0);
        }
    }

    fn run(&mut self, expert: usize) -> Result<Vec<f32>> {
        let mut y = vec![f32::NAN; N];
        self.bank.dispatch_expert(
            expert,
            &self.x,
            Some(&self.dev),
            Some(&mut self.io),
            1000,
            &mut y,
            &mut 0,
            None,
        )?;
        Ok(y)
    }

    fn holders(&self, group: usize) -> Vec<Option<usize>> {
        let holders = device_experts(&self.bank.groups[group]).frames.holders();
        holders
            .iter()
            .map(|h| {
                h.map(|p| match p {
                    ResidentProgram::Fixed(slot) => slot,
                    ResidentProgram::Pool(_) => panic!("no pool here"),
                })
            })
            .collect()
    }

    /// Run `expert` and check its result, the program it ran from against full relocation for its
    /// frame, and that its program was uploaded exactly if the frame did not hold it.
    fn check(&mut self, expert: usize) {
        let (g, slot) = self.bank.expert_map[expert];
        let frames = self.holders(g).len();
        let held = self.holders(g)[slot % frames] == Some(slot);
        self.audit.events.lock().unwrap().clear();
        let y = self.run(expert).unwrap();
        assert_eq!(y, self.want[expert], "expert {expert}");
        assert_eq!(self.holders(g)[slot % frames], Some(slot));

        let group = &self.bank.groups[g];
        let store = device_experts(group);
        let (ddr, at) = store
            .frames
            .place(store.slabs.inst.as_ref(), &store.batched, slot % frames)
            .unwrap();
        let base = ddr.phy_addr() + at;
        store.prove_stores(&group.tmpl, slot, base).unwrap();
        let (in_phy, _) = self.io.phys();
        let events = self.audit.events.lock().unwrap();
        let writes: Vec<(u64, &[u8])> = events
            .iter()
            .filter_map(|ev| match ev {
                SlotEvent::Write { addr, bytes, .. } if *addr != in_phy => {
                    Some((*addr, bytes.as_slice()))
                }
                _ => None,
            })
            .collect();
        let uploads: Vec<u64> = writes
            .iter()
            .map(|w| w.0)
            .filter(|&addr| addr >= NPU40_DRAM_BASE)
            .collect();
        assert_eq!(uploads, if held { vec![] } else { vec![base] });
        for (addr, want) in program_writes(group, slot, base, self.io.phys()) {
            if addr < NPU40_DRAM_BASE {
                assert!(writes.contains(&(addr, &want)), "bootstrap of {expert}");
            } else {
                let mut got = vec![0; want.len()];
                self.dev.dma_read(addr, &mut got).unwrap();
                assert!(got == want, "program of {expert} at 0x{addr:x}");
            }
        }
    }

    fn finish(self) {
        let Self {
            audit,
            dev,
            alloc,
            mut io,
            mut bank,
            ..
        } = self;
        io.shutdown().unwrap();
        for group in &mut bank.groups {
            let ExpertStore::Device(store) = &mut group.store else {
                panic!("device store");
            };
            if let Some(pin) = store.program.as_mut().and_then(|p| p.inst.as_mut()) {
                pin.try_unpin().unwrap();
            }
        }
        drop((bank, io, alloc));
        dev.unlock_cores(CoreSelection::all()).unwrap();
        let stats = audit.device.stats();
        assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
        assert_eq!(audit.device.active_ddr_allocations(), 0);
    }
}

/// Groups `[4, 0, 2]` and `[3, 1]`: results and programs are the same with one frame per group,
/// with two, and with one per expert.
#[test]
fn experts_give_equal_results_with_no_some_and_all_programs_kept() {
    const ORDER: [usize; 16] = [4, 0, 2, 3, 1, 1, 4, 0, 2, 2, 0, 3, 4, 1, 0, 2];
    for (extra, frames, uploads) in [(0, [1, 1], 14), (1, [2, 2], 9), (9, [3, 2], 5)] {
        for poll in [false, true] {
            let mut rig = FrameRig::new(synthetic_global8_gemm);
            rig.io.set_done_poll(poll);
            if extra > 0 {
                rig.add_frames(extra);
            }
            assert_eq!([rig.holders(0).len(), rig.holders(1).len()], frames);
            let before = rig.io.counters().totals();
            for expert in ORDER {
                rig.check(expert);
            }
            let report = rig.io.counters().totals().since(before);
            assert_eq!(report.dispatches, ORDER.len() as u64);
            assert_eq!(report.expert_slot_uploads, Some(uploads), "{frames:?}");
            let kept = (frames[0] + frames[1]) as u64;
            assert_eq!(report.expert_programs_resident, Some(kept));
            assert_eq!(
                report.expert_program_resident_bytes,
                Some(kept * rig.bank.groups[0].tmpl.inst_bytes)
            );
            rig.finish();
        }
    }
}

#[test]
fn programs_take_only_the_room_that_is_left_and_the_limit_allows() {
    let run = |rig: &mut FrameRig| {
        for expert in [4, 0, 2, 3, 1, 4, 0] {
            rig.check(expert);
        }
    };
    let mut rig = FrameRig::new(synthetic_global8_gemm);
    let before = rig.alloc.total_allocated;
    assert_eq!(rig.share_out(Some(0)).unwrap(), (2, 5, 0));
    // One allocation unit is too little for a share of both groups, but enough for the last one.
    assert_eq!(rig.share_out(Some(65_536)).unwrap(), (3, 5, 65_536));
    assert_eq!(rig.alloc.total_allocated, before + 65_536);
    run(&mut rig);
    rig.finish();

    // Every bank is full.
    let mut rig = FrameRig::new(synthetic_global8_gemm);
    let full: Vec<_> = (0..4)
        .map(|bank| {
            let room = rig.alloc.room(bank);
            rig.alloc.alloc_spare(&rig.dev, bank, room).unwrap()
        })
        .collect();
    assert_eq!(rig.share_out(None).unwrap(), (2, 5, 0));
    run(&mut rig);
    drop(full);
    rig.finish();

    // The allocator has room, but the device refuses.
    let mut rig = FrameRig::new(synthetic_global8_gemm);
    let (before, room) = (rig.alloc.total_allocated, rig.alloc.room(3));
    rig.audit.fail_alloc.store(true, Ordering::Relaxed);
    assert_eq!(rig.share_out(None).unwrap(), (2, 5, 0));
    rig.audit.fail_alloc.store(false, Ordering::Relaxed);
    assert_eq!(rig.alloc.total_allocated, before);
    assert_eq!(rig.alloc.room(3), room);
    run(&mut rig);

    // No host memory for the rows: the card memory goes back.
    let left = rig.alloc.expert_program_bytes_left();
    assert!(rig.alloc.reserve_expert_program(left));
    assert_eq!(rig.share_out(None).unwrap(), (2, 5, 0));
    assert_eq!(rig.alloc.total_allocated, before);
    assert_eq!(rig.alloc.room(3), room);
    run(&mut rig);
    rig.finish();
}

#[test]
fn groups_without_a_proof_or_with_writable_programs_keep_one_slot() {
    let faulty = |k: usize, n: usize, w: &[u8], p: &[u8], scale: f32| {
        synthetic_global8_gemm_with_stream_fault(
            k,
            n,
            w,
            p,
            scale,
            SyntheticMoeStreamFault::ControllerStore,
        )
    };
    for gemm in [faulty, synthetic_global8_gemm_writing_slot] {
        let mut rig = FrameRig::new(gemm);
        let before = rig.alloc.total_allocated;
        assert_eq!(rig.share_out(None).unwrap(), (0, 0, 0));
        assert_eq!(rig.alloc.total_allocated, before);
        assert_eq!([rig.holders(0).len(), rig.holders(1).len()], [1, 1]);
        rig.finish();
    }
}

#[test]
fn a_program_that_differs_from_full_relocation_at_its_frame_is_refused() {
    let mut rig = FrameRig::new(synthetic_global8_gemm);
    OMIT_SLOT_EDIT.with(|omit| omit.set(true));
    let err = rig.share_out(None).unwrap_err().to_string();
    assert!(err.contains("differs from full relocation"), "{err}");
    rig.finish();
}

#[test]
fn a_failed_lending_relocation_preserves_the_original_slot_programs() {
    let (mut layer, audit, dev, mut io) =
        grouped_mock_layer_with(false, true, 4, Some(1), |_, _| {
            Box::new(|placed, _, _| {
                assert!(placed);
                OMIT_SLOT_EDIT.with(|omit| omit.set(true));
            })
        });
    assert_eq!(
        device_experts(&layer.up_bank.groups[0]).frames.holders(),
        [None]
    );
    assert!(
        device_experts(&layer.up_bank.groups[1])
            .frames
            .holders()
            .len()
            > 1
    );
    audit.device.set_compute_hook(computing_experts(
        &layer,
        &audit.device,
        io.phys(),
        Arc::default(),
    ));
    for eid in [0, 2, 4, 0] {
        layer
            .up_bank
            .dispatch_expert(
                eid,
                &[1.0; N],
                Some(&dev),
                Some(&mut io),
                1000,
                &mut [0.0; N],
                &mut 0,
                None,
            )
            .unwrap();
    }
    dev.unlock_cores(CoreSelection::all()).unwrap();
}

#[test]
fn a_pack_without_batch_slots_keeps_the_same_device_calls() {
    let run = |enable| {
        let mut rig = FrameRig::new(synthetic_global8_gemm);
        if enable {
            assert_eq!(rig.share_out(Some(1)).unwrap(), (2, 5, 0));
        }
        rig.audit.events.lock().unwrap().clear();
        for expert in [4, 0, 2, 3, 1, 1, 4, 0, 2] {
            assert_eq!(rig.run(expert).unwrap(), rig.want[expert]);
        }
        let events = std::mem::take(&mut *rig.audit.events.lock().unwrap());
        rig.finish();
        events
    };
    assert_eq!(run(false), run(true));
}

/// After a dispatch without confirmation nothing on the card is overwritten, whether the expert's
/// program was held or had just replaced another. If the card is not found idle afterwards either,
/// nothing is freed.
#[test]
fn an_unconfirmed_dispatch_keeps_every_program_in_place() {
    for (extra, failing, idle) in [(9, 0, false), (1, 2, false), (9, 0, true)] {
        let mut rig = FrameRig::new(synthetic_global8_gemm);
        rig.add_frames(extra);
        for expert in 0..5 {
            rig.check(expert);
        }
        rig.check(4);
        let mut holders = rig.holders(0);
        rig.audit.fail_wait.store(true, Ordering::Relaxed);
        let err = rig.run(failing).unwrap_err().to_string();
        assert!(err.contains("timed out"), "{err}");
        // Experts 0 and 2 are slots 1 and 2 of group 0.
        let slot = rig.bank.expert_map[failing].1;
        let frame = slot % holders.len();
        holders[frame] = None;
        assert_eq!(rig.holders(0), holders);
        assert_eq!(holders.iter().flatten().count(), holders.len() - 1);

        rig.audit.events.lock().unwrap().clear();
        for expert in 0..5 {
            let err = rig.run(expert).unwrap_err().to_string();
            assert!(err.contains("runner poisoned"), "{err}");
        }
        assert!(rig.audit.events.lock().unwrap().is_empty());
        assert_eq!(rig.holders(0), holders);
        let FrameRig {
            audit,
            dev,
            bank,
            mut io,
            ..
        } = rig;
        audit.fail_wait.store(!idle, Ordering::Relaxed);
        assert_eq!(io.confirm_idle(dev.as_ref(), 1000), idle);
        let held = audit.device.active_ddr_allocations();
        drop((bank, io));
        assert_eq!(
            audit.device.active_ddr_allocations(),
            if idle { 0 } else { held }
        );
        assert_eq!(audit.device.ddr_free_attempts() == 0, !idle);
        assert!(audit.events.lock().unwrap().is_empty());
    }
}

/// A failed upload empties its frame only.
#[test]
fn a_failed_replacement_empties_its_frame() {
    let mut rig = FrameRig::new(synthetic_global8_gemm);
    rig.add_frames(1);
    for expert in [4, 0] {
        rig.check(expert);
    }
    assert_eq!(rig.holders(0), [Some(0), Some(1)]);
    rig.audit.fail_upload.store(true, Ordering::Relaxed);
    let err = rig.run(2).unwrap_err().to_string();
    assert!(err.contains("instruction DMA"), "{err}");
    assert_eq!(rig.holders(0), [None, Some(1)]);
    let err = rig.run(0).unwrap_err().to_string();
    assert!(err.contains("runner poisoned"), "{err}");
}

/// A whole model gives the same logits and tokens with and without kept programs, and reports the
/// uploads that are left.
#[test]
fn a_model_with_kept_programs_matches_one_without() {
    const PROMPT: [u32; 5] = [2, 77, 130, 401, 9];
    let pack = tiny_minicpm5_chain_pack(false);
    let run = |limit: Option<u64>| {
        let mock = Arc::new(MockDevice::with_strict_dma());
        mock.set_compute_hook(weight_reading_gemm_hook());
        let mut runner = with_program_limit(limit, || load_pack_on_mock(&mock, &pack));
        let logits = runner.eval_prompt_logits(&PROMPT).unwrap();
        let report = runner.generate_ids(&PROMPT, 6, false).unwrap();
        runner.shutdown().unwrap();
        drop(runner);
        let stats = mock.stats();
        assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
        assert_eq!(mock.active_ddr_allocations(), 0);
        (logits, report)
    };
    let (want, without) = run(Some(0));
    let (got, with) = run(None);
    assert!(
        got.iter()
            .zip(&want)
            .all(|(g, w)| g.to_bits() == w.to_bits())
    );
    assert_eq!(with.generated_ids, without.generated_ids);
    let (with, without) = (with.dispatch.unwrap(), without.dispatch.unwrap());
    assert_eq!(with.decode.dispatches, without.decode.dispatches);
    assert!(with.decode.expert_slot_uploads < without.decode.expert_slot_uploads);
    assert!(with.decode.expert_programs_resident > without.decode.expert_programs_resident);
}
