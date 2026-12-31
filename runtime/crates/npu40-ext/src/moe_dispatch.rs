// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Mixture-of-experts layers whose experts run at run-time DDR offsets.
//!
//! A pack stores one compiled template `.n40` per group of equal-shaped experts, not one per
//! expert. Next to it are the experts' weights as one contiguous slab per DDR bank and their
//! requantization parameters as one slab in bank 0, both in the order of the group's `expert_ids`.
//! `layer_{l:02}_moe_meta.json` names the entries ([`MoeLayerMeta`]).
//!
//! For each token the host router picks the top-k experts. Once the DDR placement is known, the
//! runtime resolves each expert's program bytes. A group keeps a reusable host image and a DDR
//! instruction slot. An expert whose program is not in card memory gets it written into the host
//! image and uploaded before its dispatch through the shared I/O arena. Card memory that the model
//! leaves free holds more programs ([`frames`]).
//!
//! A template may also hold programs for 4 and 8 prompt rows ([`BATCH_WIDTHS`]). Each has its own
//! instruction slot ([`MoeLayerDispatch::place_row_batches`]) and runs the experts' weights from the
//! same slabs. [`MoeLayerDispatch::forward_block`] uses them if the runner has asked for it.
//!
//! Loading has three steps: [`MoeLayerPlan::read`] checks everything the metadata, the templates
//! and the entry sizes can show without touching the device, [`MoeLayerDispatch::load`] places the
//! layer, and [`MoeLayerDispatch::place_programs`] hands out the memory left after the whole model.
//! A runner reads the plans of all its layers before it opens the device.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::Arc;

use npu40_ioctl::{Npu40Device, DmaDirection};
use npu40_n40::{
    NPU40_DRAM_BASE, NPU40_MAX_DDR_BANKS, BlobKind, CoreMode, GemmInputLayout, GemmOutputLayout,
    N40Archive, RelocGroup,
};
use npu40_rt::{DdrAllocation, PinnedHostBuffer, imem_addr_to_core_seq};
use serde::{Deserialize, de::DeserializeOwned};

use crate::archive::{
    EntryKind, FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1, FEATURE_VARIANT_IO_V1,
    FEATURE_W6_PLANES_V1, N40PackArchive, validate_slot_activations, validate_subgraph_activations,
    validate_variant_io,
};
use crate::error::{ExtRuntimeError, Result, guard_staged_dma};
use crate::expert_cache::{ExpertSlotGeometry, ExpertStreamPool, HostExpertPayload};
use crate::pack_llm::{
    BANK_STRIDE, BankAllocator, BankWindow, CpuSimLinear, DynamicExpertCall,
    DynamicExpertChainCall, ExpertBatch, ExpertIo, ExpertSlotUpload, InputNorms, MAX_STREAM_BYTES,
    MlpGateUp, MoePrefillStats, PackBackend, ShardedProj, SharedIoArena, StagedInputKey,
    apply_prep_inplace_timed, apply_reloc_redirected, check_expert_dma_ranges,
    check_subgraph_decoded, check_subgraph_relocs, checked_arena_bytes, checked_dimension,
    dma_banks, expert_slot_addr, expert_stores_within_output,
    expert_stores_within_output_with_unknown_movi, extract_bootstrap_target_isa,
    fwht_blocks_inplace, has_proj_entry, load_sharded_proj, quantize_input_dynamic_a16_i32,
    quantize_input_dynamic_a16_w6_i32, read_host_f32, read_host_f32_opt, run_proj_rows,
    run_sharded_proj_timed, run_sharded_proj_timed_with_host, select_pack_exec_mode, split_rows,
    upload_ddr_init, validate_imem_boots_for_mode, validate_length, validate_proj_entry,
    validate_v8_variants_before_load,
};
use crate::pack_nemotron_h::timing::{Phase, PhaseTimer};

mod frames;
mod group_io;
use frames::ProgramFrames;
use group_io::ExpertLanes;

/// DDR banks an expert's weights may be spread over.
const MOE_DDR_BANKS: usize = 4;
/// Prompt block size in rows for multi-round MoE expert streaming.
pub(crate) const MOE_PREFILL_BLOCK_ROWS: usize = 64;
const SLAB_ALIGN: usize = 64;
/// Bank field of the first DDR bank in a DMA word; lower values are on-chip memory.
const FIRST_DDR_BANK: u8 = 8;
/// Bytes of requantization parameters per 64 output channels.
const PRM_TILE_BYTES: usize = 512;
/// Rows of the expert programs for several prompt rows.
const BATCH_WIDTHS: [usize; 2] = [4, 8];
/// Card memory that stays free beside the slots of these programs.
const BATCH_FREE_DDR: u64 = 128 * 1024 * 1024;

fn invalid(msg: String) -> ExtRuntimeError {
    ExtRuntimeError::Validation(msg)
}

/// Refusal of a pack entry the runner would otherwise ignore.
pub(crate) fn unused_entry(name: &str) -> ExtRuntimeError {
    invalid(format!(
        "{name}: this runtime does not use this entry; the pack may need a newer one"
    ))
}

fn check_host_tensor_meta(reader: &N40PackArchive, name: &str, shape: &[usize]) -> Result<()> {
    let entry = reader
        .manifest()
        .find_entry(name)
        .ok_or_else(|| ExtRuntimeError::EntryNotFound(name.to_owned()))?;
    if entry.kind != EntryKind::HostTensor {
        return Err(invalid(format!(
            "{name}: expected a host tensor, got {:?}",
            entry.kind
        )));
    }
    if !entry
        .shape
        .iter()
        .copied()
        .eq(shape.iter().map(|&d| d as u64))
    {
        return Err(invalid(format!(
            "{name}: tensor shape {:?}, expected {shape:?}",
            entry.shape
        )));
    }
    Ok(())
}

fn align_up_64(n: usize) -> usize {
    n.div_ceil(SLAB_ALIGN) * SLAB_ALIGN
}

/// `NPU40_MOE_CHAIN`: `0` (or `off`/`false`/`no`) turns MoE expert chains off for comparisons;
/// unset or `1` enables chains when the pack declares them.
fn moe_chain_enabled_from(raw: Option<&str>) -> bool {
    let Some(v) = raw.map(str::trim) else {
        return true;
    };
    match v.to_ascii_lowercase().as_str() {
        "" | "1" | "on" | "true" | "yes" => true,
        "0" | "off" | "false" | "no" => false,
        _ => {
            eprintln!("npu40-ext: NPU40_MOE_CHAIN={v:?} is not 0 or 1; using 1 (enabled)");
            true
        }
    }
}

fn moe_chain_enabled() -> bool {
    #[cfg(test)]
    if let Some(forced) = tests::forced_moe_chain() {
        return forced;
    }
    moe_chain_enabled_from(std::env::var("NPU40_MOE_CHAIN").ok().as_deref())
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + crate::portable_math::portable_exp_f32(-x))
}

// ============================================================================
// Pack metadata (`layer_{l:02}_moe_meta.json`)
// ============================================================================

/// Expert activation. Packs must declare the activation their model uses.
#[derive(Clone, Copy)]
enum MoeActivation {
    SwiGlu,
    /// `softcap(gate, gate_softcap) * sigmoid(gate) * softcap(up, up_softcap)` (Inkling-2-Mini).
    SwiGluSoftcap {
        gate_softcap: f32,
        up_softcap: f32,
    },
    Relu2,
    /// `g * sigmoid(GLU_ALPHA * g) * (u + 1)` with `g <= GLU_LIMIT` and `|u| <= GLU_LIMIT`
    /// (gpt-oss).
    ClampedGlu,
    /// `gelu_pytorch_tanh(gate) * up`, gate in the first half of `gate_up` (Gemma 4 MoE).
    GeluTanh,
}

const GLU_ALPHA: f32 = 1.702;
const GLU_LIMIT: f32 = 7.0;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum SwiGluMetadata {
    #[serde(rename = "swiglu", alias = "swi_glu")]
    SwiGlu {},
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum SwiGluSoftcapMetadata {
    #[serde(rename = "swiglu_softcap")]
    SwiGluSoftcap { gate_softcap: f32, up_softcap: f32 },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Relu2Metadata {
    Relu2 {},
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ClampedGluMetadata {
    ClampedGlu { alpha: f32, limit: f32 },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum GeluTanhTagged {
    GeluTanh {},
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
enum GeluTanhTag {
    GeluTanh,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum GeluTanhMetadata {
    Tagged(GeluTanhTagged),
    Bare(GeluTanhTag),
}

/// The activation block of a layer's metadata.
trait ActivationMetadata: DeserializeOwned {
    fn supported(&self) -> bool {
        true
    }

    fn matches(&self, expected: MoeActivation) -> bool {
        let _ = expected;
        self.supported()
    }
}

impl ActivationMetadata for SwiGluMetadata {}

impl ActivationMetadata for SwiGluSoftcapMetadata {
    fn matches(&self, expected: MoeActivation) -> bool {
        let Self::SwiGluSoftcap {
            gate_softcap,
            up_softcap,
        } = *self;
        match expected {
            MoeActivation::SwiGluSoftcap {
                gate_softcap: exp_gate,
                up_softcap: exp_up,
            } => {
                gate_softcap.is_finite()
                    && gate_softcap >= 0.0
                    && up_softcap.is_finite()
                    && up_softcap >= 0.0
                    && gate_softcap == exp_gate
                    && up_softcap == exp_up
            }
            _ => false,
        }
    }
}

impl ActivationMetadata for Relu2Metadata {}

impl ActivationMetadata for GeluTanhMetadata {
    fn supported(&self) -> bool {
        matches!(
            self,
            Self::Tagged(GeluTanhTagged::GeluTanh {}) | Self::Bare(GeluTanhTag::GeluTanh)
        )
    }
}

impl ActivationMetadata for ClampedGluMetadata {
    fn supported(&self) -> bool {
        let Self::ClampedGlu { alpha, limit } = self;
        (*alpha, *limit) == (GLU_ALPHA, GLU_LIMIT)
    }
}

impl MoeActivation {
    /// Inputs of an expert projection over `len` values. gpt-oss and Gemma 4 MoE packs may end
    /// them with zeros up to an even number of 64-input tiles, which W6 weights need.
    fn padded(self, len: usize) -> usize {
        match self {
            Self::ClampedGlu | Self::GeluTanh => len.next_multiple_of(128),
            Self::SwiGlu | Self::SwiGluSoftcap { .. } | Self::Relu2 => len,
        }
    }

    fn up_width(self, inter: usize) -> usize {
        match self {
            Self::SwiGlu | Self::SwiGluSoftcap { .. } | Self::ClampedGlu | Self::GeluTanh => {
                2 * inter
            }
            Self::Relu2 => inter,
        }
    }

    /// Write the activation of `up` to `dst`. `up` is scratch afterwards.
    fn apply(self, up: &mut [f32], dst: &mut [f32]) {
        match self {
            Self::SwiGlu => {
                let (gate, up) = up.split_at(dst.len());
                crate::host_simd::silu_mul_into(gate, up, dst);
            }
            Self::SwiGluSoftcap {
                gate_softcap,
                up_softcap,
            } => {
                let (gate, up) = up.split_at(dst.len());
                let softcap = |x: f32, cap: f32| {
                    if cap > 0.0 {
                        crate::portable_math::portable_tanh_f32(x / cap) * cap
                    } else {
                        x
                    }
                };
                for ((d, &g), &u) in dst.iter_mut().zip(gate).zip(up) {
                    *d = softcap(g, gate_softcap) * sigmoid_f32(g) * softcap(u, up_softcap);
                }
            }
            Self::Relu2 => {
                crate::host_simd::relu2_into(up, dst);
            }
            Self::ClampedGlu => {
                // `g * sigmoid(a * g) == silu(a * g) / a`.
                let (gate, up) = up.split_at_mut(dst.len());
                for g in &mut *gate {
                    *g = g.min(GLU_LIMIT) * GLU_ALPHA;
                }
                for u in &mut *up {
                    *u = (u.clamp(-GLU_LIMIT, GLU_LIMIT) + 1.0) / GLU_ALPHA;
                }
                crate::host_simd::silu_mul_into(gate, up, dst);
            }
            Self::GeluTanh => {
                let (gate, up) = up.split_at(dst.len());
                crate::host_simd::gelu_mul_into(gate, up, dst);
            }
        }
    }
}

/// Router scoring rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RouterScoring {
    /// Select by `sigmoid(logit) + bias`, weight by `sigmoid(logit)`.
    SigmoidWithBiasTopK,
    /// Softmax over all experts, select top-k, optional renormalization.
    SoftmaxTopK,
    /// Select by `logit + bias`, weight by the softmax over the selected ones (gpt-oss).
    BiasedTopKSoftmax,
    /// `RMSNorm(x, no_scale) * router.scale * H^-0.5`, linear proj, softmax over all experts,
    /// top-k, renorm to 1, multiply by `per_expert_scale` (Gemma 4 MoE).
    Gemma4SoftmaxTopK,
}

trait ScoringMetadata: DeserializeOwned {
    fn matches(&self, expected: RouterScoring) -> bool;
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SigmoidWithBiasScoring {
    SigmoidWithBiasTopK,
}

impl ScoringMetadata for SigmoidWithBiasScoring {
    fn matches(&self, expected: RouterScoring) -> bool {
        expected == RouterScoring::SigmoidWithBiasTopK
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SoftmaxTopKScoring {
    SoftmaxTopK,
}

impl ScoringMetadata for SoftmaxTopKScoring {
    fn matches(&self, expected: RouterScoring) -> bool {
        expected == RouterScoring::SoftmaxTopK
    }
}

#[derive(Debug, Clone, Deserialize)]
enum Gemma4SoftmaxTopKScoring {
    #[serde(rename = "gemma4_softmax_topk")]
    Gemma4SoftmaxTopK,
}

impl ScoringMetadata for Gemma4SoftmaxTopKScoring {
    fn matches(&self, expected: RouterScoring) -> bool {
        expected == RouterScoring::Gemma4SoftmaxTopK
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
enum AnyRouterScoring {
    SigmoidWithBiasTopK,
    SoftmaxTopK,
}

impl ScoringMetadata for AnyRouterScoring {
    fn matches(&self, expected: RouterScoring) -> bool {
        matches!(
            (self, expected),
            (
                Self::SigmoidWithBiasTopK,
                RouterScoring::SigmoidWithBiasTopK
            ) | (
                Self::SoftmaxTopK,
                RouterScoring::SoftmaxTopK | RouterScoring::BiasedTopKSoftmax
            )
        )
    }
}

#[derive(Clone, Copy)]
struct MoeLayerPolicy {
    activation: MoeActivation,
    scoring: RouterScoring,
    allow_shared_gate: bool,
    strict_host_tensors: bool,
    rms_norm_eps: f32,
}

/// Chain template entry inside a group of `layer_{l:02}_moe_meta.json`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoeChainMeta {
    experts: usize,
    template_n40: String,
}

/// Experts of one projection that share a width and a template.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoeGroupMeta {
    /// Weight width: 2, 4, 6 (W4 and W2 planes) or 8 bits.
    bits: u8,
    template_n40: String,
    /// Expert held by each slot of the slabs.
    expert_ids: Vec<usize>,
    /// Weight slab entry of each bank (`null` for a bank the template does not use).
    weg_entries: [Option<String>; MOE_DDR_BANKS],
    weg_per_expert_bytes: [usize; MOE_DDR_BANKS],
    prm_entry: String,
    prm_per_expert_bytes: usize,
    /// `f32` output scales, `out_scales_per_expert` per slot.
    out_scales_entry: String,
    out_scales_per_expert: usize,
    /// One `f32` per slot: the largest weight-row norm, which bounds the 16-bit input scale.
    max_w_l2_entry: String,
    /// Optional chain templates for running `N >= 2` experts of this group in one dispatch.
    #[serde(default)]
    chains: Vec<MoeChainMeta>,
}

/// One projection (`k` inputs, `n` outputs) of every expert.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoeBankMeta {
    k: usize,
    n: usize,
    groups: Vec<MoeGroupMeta>,
}

/// Contents of `layer_{l:02}_moe_meta.json`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoeLayerMeta<A = SwiGluMetadata, S = SigmoidWithBiasScoring> {
    version: u32,
    num_experts: usize,
    top_k: usize,
    moe_intermediate_size: usize,
    shared_intermediate_size: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    scoring: S,
    activation: A,
    up_bank: MoeBankMeta,
    down_bank: MoeBankMeta,
}

/// Sizes the model config gives for its MoE layers, which the layer metadata must repeat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MoeDims {
    pub(crate) hidden: usize,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) inter: usize,
    pub(crate) shared_inter: usize,
}

// ============================================================================
// Host router
// ============================================================================

/// Host router: `hidden[H]` to the top-k `(expert id, weight)` pairs.
#[derive(Debug, Clone)]
struct MoeRouter {
    /// Row-major `[num_experts, hidden_size]`.
    weight: Vec<f32>,
    /// Added to the scores for the selection only (`SigmoidWithBiasTopK`).
    bias: Option<Vec<f32>>,
    /// Gemma 4 `router.scale` (`[hidden_size]`), applied after parameterless RMSNorm and `H^-0.5`.
    input_scale: Option<Vec<f32>>,
    /// Gemma 4 `router.per_expert_scale` (`[num_experts]`), applied after top-k renormalization.
    per_expert_scale: Option<Vec<f32>>,
    rms_norm_eps: f32,
    hidden_size: usize,
    num_experts: usize,
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    scoring: RouterScoring,
}

impl MoeRouter {
    #[cfg(test)]
    fn new(
        name: &str,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        dims: MoeDims,
        routed_scaling_factor: f32,
        norm_topk_prob: bool,
    ) -> Result<Self> {
        Self::with_scoring(
            name,
            weight,
            bias,
            dims,
            routed_scaling_factor,
            norm_topk_prob,
            RouterScoring::SigmoidWithBiasTopK,
        )
    }

    fn with_scoring(
        name: &str,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        dims: MoeDims,
        routed_scaling_factor: f32,
        norm_topk_prob: bool,
        scoring: RouterScoring,
    ) -> Result<Self> {
        if scoring == RouterScoring::Gemma4SoftmaxTopK {
            return Err(invalid(format!(
                "{name}: gemma4_softmax_topk routing requires router_scale and per_expert_scale"
            )));
        }
        let MoeDims {
            hidden,
            num_experts,
            top_k,
            ..
        } = dims;
        if hidden == 0 || num_experts == 0 || top_k == 0 || top_k > num_experts {
            return Err(invalid(format!(
                "{name}: invalid router dimensions (hidden {hidden}, experts {num_experts}, top-k {top_k})"
            )));
        }
        if !(routed_scaling_factor.is_finite() && routed_scaling_factor > 0.0) {
            return Err(invalid(format!(
                "{name}: routed_scaling_factor {routed_scaling_factor} must be finite and positive"
            )));
        }
        let expected = checked_dimension(num_experts.checked_mul(hidden), name)?;
        validate_length(name, "element", weight.len(), expected)?;
        if let Some(ref b) = bias {
            if scoring == RouterScoring::SoftmaxTopK {
                return Err(invalid(format!(
                    "{name}: softmax_top_k routing does not use a router bias"
                )));
            }
            validate_length(&format!("{name} bias"), "element", b.len(), num_experts)?;
        }
        Ok(Self {
            weight,
            bias,
            input_scale: None,
            per_expert_scale: None,
            rms_norm_eps: 0.0,
            hidden_size: hidden,
            num_experts,
            top_k,
            routed_scaling_factor,
            norm_topk_prob,
            scoring,
        })
    }

    fn new_gemma4(
        name: &str,
        weight: Vec<f32>,
        input_scale: Vec<f32>,
        per_expert_scale: Vec<f32>,
        rms_norm_eps: f32,
        dims: MoeDims,
    ) -> Result<Self> {
        let MoeDims {
            hidden,
            num_experts,
            top_k,
            ..
        } = dims;
        if hidden == 0 || num_experts == 0 || top_k == 0 || top_k > num_experts {
            return Err(invalid(format!(
                "{name}: invalid router dimensions (hidden {hidden}, experts {num_experts}, top-k {top_k})"
            )));
        }
        if !(rms_norm_eps.is_finite() && rms_norm_eps > 0.0) {
            return Err(invalid(format!(
                "{name}: rms_norm_eps {rms_norm_eps} must be finite and positive"
            )));
        }
        let expected = checked_dimension(num_experts.checked_mul(hidden), name)?;
        validate_length(name, "element", weight.len(), expected)?;
        validate_length(
            &name.replace("_router_w", "_router_scale"),
            "element",
            input_scale.len(),
            hidden,
        )?;
        validate_length(
            &name.replace("_router_w", "_per_expert_scale"),
            "element",
            per_expert_scale.len(),
            num_experts,
        )?;
        Ok(Self {
            weight,
            bias: None,
            input_scale: Some(input_scale),
            per_expert_scale: Some(per_expert_scale),
            rms_norm_eps,
            hidden_size: hidden,
            num_experts,
            top_k,
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            scoring: RouterScoring::Gemma4SoftmaxTopK,
        })
    }

    /// Strict total order on `(expert_id, selection_score)`: higher score first, then lower id.
    /// Any NaN ranks below every number (including `-inf`), and NaN scores tie among themselves
    /// regardless of sign or payload.
    #[inline]
    fn rank_cmp(a: (usize, f32), b: (usize, f32)) -> std::cmp::Ordering {
        match (a.1.is_nan(), b.1.is_nan()) {
            (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
            (true, true) => a.0.cmp(&b.0),
            (false, true) => std::cmp::Ordering::Less,
            (true, false) => std::cmp::Ordering::Greater,
        }
    }

    #[inline]
    fn canonical_weight(w: f32) -> f32 {
        if w.is_nan() { f32::NAN } else { w }
    }

    fn score_rows(&self, x_h: &[f32], first_e: usize, dst: &mut [(f32, f32)]) {
        let h = self.hidden_size;
        let bias = self.bias.as_deref();
        let rows = &self.weight[first_e * h..(first_e + dst.len()) * h];
        let mut i = 0usize;
        while i + 4 <= dst.len() {
            let b0 = i * h;
            let dots = crate::host_simd::dot4_f32(
                x_h,
                &rows[b0..b0 + h],
                &rows[b0 + h..b0 + 2 * h],
                &rows[b0 + 2 * h..b0 + 3 * h],
                &rows[b0 + 3 * h..b0 + 4 * h],
            );
            for j in 0..4 {
                dst[i + j] = match self.scoring {
                    RouterScoring::SoftmaxTopK | RouterScoring::Gemma4SoftmaxTopK => (dots[j], 0.0),
                    RouterScoring::SigmoidWithBiasTopK => {
                        let e = first_e + i + j;
                        let s = sigmoid_f32(dots[j]);
                        let sel = s + bias.map_or(0.0, |b| b[e]);
                        (sel, s)
                    }
                    RouterScoring::BiasedTopKSoftmax => {
                        let e = first_e + i + j;
                        (dots[j] + bias.map_or(0.0, |b| b[e]), 0.0)
                    }
                };
            }
            i += 4;
        }
        while i < dst.len() {
            let row = &rows[i * h..(i + 1) * h];
            let dot = crate::host_simd::dot_f32(x_h, row);
            dst[i] = match self.scoring {
                RouterScoring::SoftmaxTopK | RouterScoring::Gemma4SoftmaxTopK => (dot, 0.0),
                RouterScoring::SigmoidWithBiasTopK => {
                    let e = first_e + i;
                    let s = sigmoid_f32(dot);
                    let sel = s + bias.map_or(0.0, |b| b[e]);
                    (sel, s)
                }
                RouterScoring::BiasedTopKSoftmax => {
                    let e = first_e + i;
                    (dot + bias.map_or(0.0, |b| b[e]), 0.0)
                }
            };
            i += 1;
        }
    }

    /// Write the selected `(expert id, weight)` pairs for `x[H]` to `out`, best first, reusing
    /// caller-owned scratch buffers. Equal scores go to the lower expert id.
    #[cfg(test)]
    fn route_into_with_scratch(
        &self,
        x: &[f32],
        scores: &mut Vec<(f32, f32)>,
        top: &mut Vec<(usize, f32, f32)>,
        out: &mut Vec<(usize, f32)>,
    ) {
        let mut router_norm = Vec::new();
        let mut router_logits = Vec::new();
        self.route_into_with_buffers_threads(
            x,
            scores,
            top,
            &mut router_norm,
            &mut router_logits,
            out,
            crate::host_simd::host_thread_cap(),
        );
    }

    fn route_into_with_buffers(
        &self,
        x: &[f32],
        scores: &mut Vec<(f32, f32)>,
        top: &mut Vec<(usize, f32, f32)>,
        router_norm: &mut Vec<f32>,
        router_logits: &mut Vec<f32>,
        out: &mut Vec<(usize, f32)>,
    ) {
        self.route_into_with_buffers_threads(
            x,
            scores,
            top,
            router_norm,
            router_logits,
            out,
            crate::host_simd::host_thread_cap(),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn route_into_with_buffers_threads(
        &self,
        x: &[f32],
        scores: &mut Vec<(f32, f32)>,
        top: &mut Vec<(usize, f32, f32)>,
        router_norm: &mut Vec<f32>,
        router_logits: &mut Vec<f32>,
        out: &mut Vec<(usize, f32)>,
        max_threads: usize,
    ) {
        let h = self.hidden_size;
        let n = self.num_experts;
        let k = self.top_k;
        let x_h: &[f32] = if self.scoring == RouterScoring::Gemma4SoftmaxTopK {
            router_norm.resize(h, 0.0);
            let scale = self
                .input_scale
                .as_deref()
                .expect("Gemma4SoftmaxTopK router requires input_scale");
            let inv_sqrt_h = (h as f32).sqrt().recip();
            crate::host_simd::rms_norm_scaled_into(
                &x[..h],
                scale,
                self.rms_norm_eps,
                inv_sqrt_h,
                router_norm.as_mut_slice(),
            );
            router_norm.as_slice()
        } else {
            &x[..h]
        };
        scores.resize(n, (0.0, 0.0));

        // Parallelize across experts when the router GEMV is large enough to amortize waking the
        // host pool. Every row's dot product is independent, so thread count never changes a bit.
        let n_threads = max_threads.clamp(1, 32).min(n);
        if n_threads > 1 && n.saturating_mul(h) >= 65_536 {
            let per = n.div_ceil(n_threads);
            let mut chunk_lens = [0usize; 32];
            let mut starts = [0usize; 32];
            let mut chunks = 0usize;
            let mut offset = 0usize;
            while offset < n {
                let len = per.min(n - offset);
                starts[chunks] = offset;
                chunk_lens[chunks] = len;
                chunks += 1;
                offset += len;
            }
            let starts = &starts[..chunks];
            crate::host_simd::parallel_for_chunks_mut(
                scores.as_mut_slice(),
                &chunk_lens[..chunks],
                n_threads,
                |ci, dst_chunk| {
                    self.score_rows(x_h, starts[ci], dst_chunk);
                },
            );
        } else {
            self.score_rows(x_h, 0, scores.as_mut_slice());
        }

        if self.scoring == RouterScoring::SoftmaxTopK {
            let mut max_l = f32::NEG_INFINITY;
            for &(l, _) in scores.iter() {
                if l > max_l {
                    max_l = l;
                }
            }
            let mut sum_exp = 0.0f64;
            for slot in scores.iter_mut() {
                let ex = crate::portable_math::portable_exp_f32(slot.0 - max_l);
                sum_exp += f64::from(ex);
                slot.0 = ex;
            }
            let inv_sum = (sum_exp.max(1e-20)).recip() as f32;
            for slot in scores.iter_mut() {
                let p = slot.0 * inv_sum;
                *slot = (p, p);
            }
        } else if self.scoring == RouterScoring::Gemma4SoftmaxTopK {
            router_logits.resize(n, 0.0);
            let mut max_l = f32::NEG_INFINITY;
            for (dst_l, &(l, _)) in router_logits.iter_mut().zip(scores.iter()) {
                *dst_l = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let sum_exp = crate::host_simd::softmax_exp_sum_inplace(router_logits, max_l);
            let inv_sum = (sum_exp.max(1e-20)).recip() as f32;
            crate::host_simd::scale_inplace(router_logits, inv_sum);
            for (slot, &p) in scores.iter_mut().zip(router_logits.iter()) {
                *slot = (p, p);
            }
        }

        // Maintain the exact top-k sorted by `rank_cmp` without sorting all `num_experts` rows.
        // Because `rank_cmp` is a strict total order on `(e, sel)` (ranking any NaN below `-inf`
        // and breaking ties by lower `e`), the retained prefix is bit-for-bit identical to sorting
        // all `n` entries and truncating to `k`, including for equal scores, `-0.0` vs `+0.0`,
        // `±inf`, and any NaN sign or payload.
        top.clear();
        for (e, &(sel, s)) in scores.iter().enumerate() {
            let cand = (e, sel);
            if top.len() == k {
                let worst = top[k - 1];
                if Self::rank_cmp(cand, (worst.0, worst.1)).is_ge() {
                    continue;
                }
                let pos =
                    top.partition_point(|&(pe, psel, _)| Self::rank_cmp((pe, psel), cand).is_lt());
                top.pop();
                top.insert(pos, (e, sel, s));
            } else {
                let pos =
                    top.partition_point(|&(pe, psel, _)| Self::rank_cmp((pe, psel), cand).is_lt());
                top.insert(pos, (e, sel, s));
            }
        }

        if self.scoring == RouterScoring::BiasedTopKSoftmax {
            let best = top.first().map_or(0.0, |s| s.1);
            for (_, sel, w) in top.iter_mut() {
                *w = crate::portable_math::portable_exp_f32(*sel - best);
            }
        }

        let denom: f32 = if self.norm_topk_prob {
            top.iter().map(|&(_, _, w)| w).sum::<f32>().max(1e-20)
        } else {
            1.0
        };
        out.clear();
        if let Some(pes) = self.per_expert_scale.as_deref() {
            for &(eid, _, w) in top.as_slice() {
                out.push((eid, Self::canonical_weight((w / denom) * pes[eid])));
            }
        } else {
            for &(eid, _, w) in top.as_slice() {
                out.push((
                    eid,
                    Self::canonical_weight((w / denom) * self.routed_scaling_factor),
                ));
            }
        }
    }

    /// Write the selected `(expert id, weight)` pairs for `x[H]` to `out`, best first. Equal
    /// scores go to the lower expert id.
    #[cfg(test)]
    fn route_into(&self, x: &[f32], out: &mut Vec<(usize, f32)>) {
        let mut scores = Vec::with_capacity(self.num_experts);
        let mut top = Vec::with_capacity(self.top_k);
        self.route_into_with_scratch(x, &mut scores, &mut top, out);
    }

    #[cfg(test)]
    fn route_into_with_threads(&self, x: &[f32], out: &mut Vec<(usize, f32)>, max_threads: usize) {
        let mut scores = Vec::with_capacity(self.num_experts);
        let mut top = Vec::with_capacity(self.top_k);
        let mut router_norm = Vec::new();
        let mut router_logits = Vec::new();
        self.route_into_with_buffers_threads(
            x,
            &mut scores,
            &mut top,
            &mut router_norm,
            &mut router_logits,
            out,
            max_threads,
        );
    }
}

// ============================================================================
// Host-side plans, checked before any device memory is allocated
// ============================================================================

struct TemplateInstBlob {
    compiled_addr: u64,
    slot_offset: u64,
    raw: Vec<u8>,
    reloc: Option<RelocGroup>,
}

struct TemplateBootBlob {
    core_seq: usize,
    raw: Vec<u8>,
    reloc: Option<RelocGroup>,
}

/// The parts of a group's template `.n40` that a dispatch needs.
struct ExpertTemplate {
    name: String,
    exec_mode: CoreMode,
    k: usize,
    n: usize,
    in_is_16: bool,
    out_is_16: bool,
    w6: bool,
    /// Set for a program for several prompt rows. `in_bytes` and `out_bytes` then cover all rows.
    batch: Option<ExpertBatch>,
    row_split: Option<split_rows::Geometry>,
    in_bytes: usize,
    out_bytes: usize,
    in_scale: f32,
    in_compiled: u64,
    out_compiled: u64,
    weg_compiled: [Option<u64>; MOE_DDR_BANKS],
    weg_bytes: [usize; MOE_DDR_BANKS],
    weg_region_sizes: [u64; MOE_DDR_BANKS],
    prm_compiled: u64,
    prm_bytes: u64,
    prm_region_size: u64,
    inst_blobs: Vec<TemplateInstBlob>,
    /// Bytes of the group's instruction slot (`0` when the template keeps no code in DDR).
    inst_bytes: u64,
    boot_blobs: Vec<TemplateBootBlob>,
}

fn collect_template_blobs(
    name: &str,
    archive: &N40Archive,
    bundle: &npu40_n40::SubgraphBundle,
    exec_mode: CoreMode,
    variant: Option<u32>,
) -> Result<(Vec<TemplateInstBlob>, u64, Vec<TemplateBootBlob>)> {
    let find_reloc = |blob: &npu40_n40::BlobDesc, target_addr: u64| -> Option<RelocGroup> {
        blob.inline_reloc.clone().or_else(|| {
            bundle
                .reloc_groups
                .iter()
                .find(|rg| rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr))
                .cloned()
        })
    };
    let mut inst_blobs: Vec<TemplateInstBlob> = Vec::new();
    let mut boot_blobs: Vec<TemplateBootBlob> = Vec::new();
    let mut inst_bytes = 0u64;
    let one_row_blobs = bundle
        .instruction_blobs
        .iter()
        .filter(|b| variant.is_some_and(|vid| b.variant_id.is_none_or(|bvid| bvid == vid)));
    for blob in bundle.static_blobs.iter().chain(one_row_blobs) {
        let raw = archive.blob_bytes(blob);
        for target_addr in blob.addrs_for_mode(exec_mode) {
            if blob.kind == BlobKind::Instruction && target_addr >= NPU40_DRAM_BASE {
                inst_blobs.push(TemplateInstBlob {
                    compiled_addr: target_addr,
                    slot_offset: inst_bytes,
                    raw: raw.to_vec(),
                    reloc: find_reloc(blob, target_addr),
                });
                inst_bytes += align_up_64(raw.len()) as u64;
            } else if blob.kind == BlobKind::ImemBootstrap && target_addr < NPU40_DRAM_BASE {
                let core_seq = imem_addr_to_core_seq(target_addr).ok_or_else(|| {
                    invalid(format!(
                        "{name}: unrecognized IMEM bootstrap address 0x{target_addr:010x}"
                    ))
                })?;
                if boot_blobs.iter().any(|b| b.core_seq == core_seq) {
                    return Err(invalid(format!(
                        "{name}: duplicate IMEM bootstrap for core seq {core_seq}"
                    )));
                }
                let mut raw = raw.to_vec();
                if raw.len() == 128 && raw[72..].iter().all(|&b| b == 0) {
                    raw.truncate(72);
                }
                boot_blobs.push(TemplateBootBlob {
                    core_seq,
                    raw,
                    reloc: find_reloc(blob, target_addr),
                });
            }
        }
    }
    boot_blobs.sort_by_key(|b| b.core_seq);
    check_bootstrap_lengths(name, &boot_blobs)?;
    Ok((inst_blobs, inst_bytes, boot_blobs))
}

/// Refuse a bootstrap that is longer than the memory of a core below its doorbell, or loads more.
fn check_bootstrap_lengths(name: &str, boot_blobs: &[TemplateBootBlob]) -> Result<()> {
    for boot in boot_blobs {
        let len = boot.raw.len() as u64;
        let loaded = extract_bootstrap_target_isa(&boot.raw).map_or(0, |(_, len)| len);
        if len.max(loaded) > MAX_STREAM_BYTES {
            return Err(invalid(format!(
                "{name}: a bootstrap of {len} B that loads {loaded} B exceeds the core's memory"
            )));
        }
    }
    Ok(())
}

/// Extend each stream with zeros to the length its bootstrap loads, so that the load stays inside
/// the program's own slot. Returns the size of the slot.
fn pad_to_bootstrap_loads(
    name: &str,
    inst_blobs: &mut [TemplateInstBlob],
    boot_blobs: &[TemplateBootBlob],
) -> Result<u64> {
    check_bootstrap_lengths(name, boot_blobs)?;
    for boot in boot_blobs {
        let (addr, len) = extract_bootstrap_target_isa(&boot.raw)
            .ok_or_else(|| invalid(format!("{name}: missing expert bootstrap load")))?;
        let target = inst_blobs
            .iter_mut()
            .find(|b| b.compiled_addr == addr)
            .ok_or_else(|| invalid(format!("{name}: unknown expert bootstrap target {addr:#x}")))?;
        if len > target.raw.len().next_multiple_of(4096) as u64 {
            return Err(invalid(format!(
                "{name}: bootstrap load of {len} B exceeds the padded instruction bytes"
            )));
        }
        let len = target.raw.len().max(len as usize);
        target.raw.resize(len, 0);
    }
    let mut inst_bytes = 0;
    for blob in inst_blobs {
        blob.slot_offset = inst_bytes;
        inst_bytes += align_up_64(blob.raw.len()) as u64;
    }
    Ok(inst_bytes)
}

fn check_template_relocations(
    name: &str,
    sources: &[u64],
    inst_blobs: &[TemplateInstBlob],
    boot_blobs: &[TemplateBootBlob],
) -> Result<()> {
    let mut unpatched: BTreeSet<u64> = sources.iter().copied().collect();
    if unpatched.len() != sources.len() {
        return Err(invalid(format!(
            "{name}: two of the input, output, weight, parameter and instruction addresses are equal"
        )));
    }
    let blobs = inst_blobs
        .iter()
        .map(|b| (&b.raw, &b.reloc))
        .chain(boot_blobs.iter().map(|b| (&b.raw, &b.reloc)));
    for (raw, reloc) in blobs {
        let words = raw.as_chunks::<8>().0;
        // Patched words: the address words, then the source and destination bank fields.
        let mut patched: [BTreeSet<u32>; 3] = Default::default();
        for patch in reloc.iter().flat_map(|rg| &rg.patches) {
            let base = patch.base_addr;
            if base < NPU40_DRAM_BASE || !sources.contains(&base) {
                return Err(invalid(format!(
                    "{name}: relocation base 0x{base:010x} is not an input, output, weight, parameter or instruction address"
                )));
            }
            let [address, source_bank, dest_bank] = &patch.offset_lists;
            if address.is_empty() || (source_bank.is_empty() && dest_bank.is_empty()) {
                return Err(invalid(format!(
                    "{name}: relocation of 0x{base:010x} patches only its address or only its bank"
                )));
            }
            for (seen, list) in patched.iter_mut().zip(&patch.offset_lists) {
                for &w in list {
                    if w as usize >= words.len() {
                        return Err(invalid(format!(
                            "{name}: relocation of word {w} is past the end of a {}-word stream",
                            words.len()
                        )));
                    }
                    if !seen.insert(w) {
                        return Err(invalid(format!("{name}: word {w} is relocated twice")));
                    }
                }
            }
            unpatched.remove(&base);
        }
        for (w, word) in words.iter().enumerate() {
            let [lo, hi] = [0, 4]
                .map(|at| u32::from_le_bytes([word[at], word[at + 1], word[at + 2], word[at + 3]]));
            let Some((src, dst)) = dma_banks(hi, lo) else {
                continue;
            };
            let w = w as u32;
            if (src >= FIRST_DDR_BANK && !patched[1].contains(&w))
                || (dst >= FIRST_DDR_BANK && !patched[2].contains(&w))
            {
                return Err(invalid(format!(
                    "{name}: DMA word {w} uses a DDR address that is not relocated"
                )));
            }
        }
    }
    if let Some(addr) = unpatched.first() {
        return Err(invalid(format!(
            "{name}: no stream relocates address 0x{addr:010x}"
        )));
    }
    Ok(())
}

fn relocate_inst_blobs(
    inst_blobs: &[TemplateInstBlob],
    image: &mut [u8],
    redirects: &[(u64, u64)],
) -> Result<()> {
    for blob in inst_blobs.iter().filter(|b| !b.raw.is_empty()) {
        let at = blob.slot_offset as usize;
        let bytes = &mut image[at..at + blob.raw.len()];
        bytes.copy_from_slice(&blob.raw);
        relocate_blob(bytes, &blob.reloc, redirects)?;
    }
    Ok(())
}

fn blobs_write_to_slot(inst_blobs: &[TemplateInstBlob], boot_blobs: &[TemplateBootBlob]) -> bool {
    inst_blobs
        .iter()
        .map(|b| &b.reloc)
        .chain(boot_blobs.iter().map(|b| &b.reloc))
        .filter_map(Option::as_ref)
        .flat_map(|reloc| &reloc.patches)
        .any(|patch| {
            !patch.offset_lists[2].is_empty()
                && inst_blobs
                    .iter()
                    .any(|b| b.compiled_addr == patch.base_addr)
        })
}

impl ExpertTemplate {
    /// The one-row program and the programs for [`BATCH_WIDTHS`] rows, if the template has them.
    #[allow(clippy::type_complexity)]
    fn read(
        reader: &N40PackArchive,
        meta: &MoeGroupMeta,
        k: usize,
        n: usize,
    ) -> Result<(Self, [Option<Box<Self>>; 2])> {
        let name = meta.template_n40.as_str();
        let raw = reader.read_entry(name)?;
        let archive = N40Archive::parse(&raw)?;
        archive.verify_checksums()?;
        validate_variant_io(
            name,
            &archive,
            reader.has_required_feature(FEATURE_VARIANT_IO_V1),
        )?;
        validate_subgraph_activations(
            name,
            &archive,
            reader.has_required_feature(FEATURE_A16_S8S8_V1),
            reader.has_required_feature(FEATURE_BATCHED_GEMM_V1),
            reader.has_required_feature(FEATURE_W6_PLANES_V1),
        )?;
        let bundle = archive
            .bundles
            .first()
            .ok_or_else(|| invalid(format!("{name}: empty bundle")))?;
        let exec_mode = select_pack_exec_mode(&archive);
        // The rules for every subgraph, then the ones for experts in `check_relocations`.
        check_subgraph_relocs(name, &archive, exec_mode)?;
        check_subgraph_decoded(name, &archive, exec_mode)?;
        let in_is_16 = archive.graph.in_act_bits == 16;
        let out_is_16 = archive.graph.out_act_bits == 16;
        let w6 = archive.graph.w6_planes.is_some();
        if w6 && !in_is_16 {
            return Err(invalid(format!("{name}: W6 template needs 16-bit inputs")));
        }

        let in_desc = bundle
            .inputs
            .first()
            .ok_or_else(|| invalid(format!("{name}: no inputs")))?;
        let out_desc = bundle
            .outputs
            .first()
            .ok_or_else(|| invalid(format!("{name}: no outputs")))?;
        let k_dev = if w6 { 2 * k } else { k };
        for (what, desc, want) in [("input", in_desc, k_dev), ("output", out_desc, n)] {
            if desc.checked_logical_elements() != Some(want)
                || desc.checked_padded_elements().is_none_or(|p| p < want)
            {
                return Err(invalid(format!(
                    "{name}: template {what} shape {:?} does not hold {want} elements",
                    desc.logical_shape
                )));
            }
        }
        let in_bytes = if in_is_16 {
            in_desc
                .padded_elements()
                .max(k.div_ceil(64) * 128 * if w6 { 2 } else { 1 })
        } else {
            in_desc.logical_elements().max(k)
        };
        let out_bytes = if out_is_16 {
            out_desc.padded_elements().max(n.div_ceil(64) * 128)
        } else {
            out_desc.logical_elements().max(n)
        };
        let in_compiled = in_desc.addr_for_mode(exec_mode).unwrap_or(NPU40_DRAM_BASE);
        let out_compiled = out_desc.addr_for_mode(exec_mode).unwrap_or(NPU40_DRAM_BASE);

        let variant = if bundle.instruction_blobs.is_empty() {
            None
        } else if bundle.variant_tables.is_empty() {
            Some(0)
        } else {
            let v = archive.select_variant(exec_mode, 1, 0).ok_or_else(|| {
                invalid(format!("{name}: no one-row variant for mode {exec_mode:?}"))
            })?;
            Some(v.variant_idx)
        };
        let has_batches = archive.graph.gemm_variants.as_ref().is_some_and(|gv| {
            gv.variants
                .iter()
                .any(|v| BATCH_WIDTHS.contains(&v.rows) && v.io_addrs.is_some())
        });
        let (in_row_bytes, out_row_bytes) = if has_batches {
            (in_desc.padded_elements(), out_desc.padded_elements())
        } else {
            (in_bytes, out_bytes)
        };
        let validated = validate_v8_variants_before_load(
            name,
            &archive,
            bundle,
            exec_mode,
            variant,
            in_compiled,
            out_compiled,
            in_row_bytes,
            out_row_bytes,
        )?;
        let decode_mode = validated.decode_mode;
        if decode_mode != exec_mode {
            return Err(invalid(format!(
                "{name}: expert templates must decode in {exec_mode:?}, got {decode_mode:?}"
            )));
        }

        // Compiled bases of the weights in each bank and of the parameters. One slab redirect
        // covers one blob, so a second blob in a bank could not be relocated.
        let mut weg_compiled: [Option<u64>; MOE_DDR_BANKS] = [None; MOE_DDR_BANKS];
        let mut prm_compiled: Option<u64> = None;
        for blob in &bundle.static_blobs {
            let Some(addr) = blob
                .addr_for_mode(exec_mode)
                .filter(|&a| a >= NPU40_DRAM_BASE)
            else {
                continue;
            };
            match blob.kind {
                BlobKind::Weights => {
                    let bank = ((addr - NPU40_DRAM_BASE) / BANK_STRIDE) as usize;
                    let slot = weg_compiled
                        .get_mut(bank)
                        .filter(|slot| slot.is_none())
                        .ok_or_else(|| {
                            invalid(format!(
                                "{name}: more than one weight blob in bank {bank}, or a bank past {MOE_DDR_BANKS}"
                            ))
                        })?;
                    *slot = Some(addr);
                    let want = meta.weg_per_expert_bytes[bank];
                    if blob.data_len != want || meta.weg_entries[bank].is_none() {
                        return Err(invalid(format!(
                            "{name}: template holds {} weight bytes in bank {bank}, the metadata {want} per expert",
                            blob.data_len
                        )));
                    }
                }
                BlobKind::Descriptor => {
                    if prm_compiled.replace(addr).is_some() {
                        return Err(invalid(format!("{name}: more than one parameter blob")));
                    }
                    if blob.data_len != meta.prm_per_expert_bytes {
                        return Err(invalid(format!(
                            "{name}: template holds {} parameter bytes, the metadata {} per expert",
                            blob.data_len, meta.prm_per_expert_bytes
                        )));
                    }
                }
                _ => {}
            }
        }
        for (bank, addr) in weg_compiled.iter().enumerate() {
            if addr.is_none()
                && (meta.weg_entries[bank].is_some() || meta.weg_per_expert_bytes[bank] != 0)
            {
                return Err(invalid(format!(
                    "{name}: the metadata has weights in bank {bank}, the template none"
                )));
            }
        }
        let prm_compiled =
            prm_compiled.ok_or_else(|| invalid(format!("{name}: no parameter blob")))?;

        let (inst_blobs, inst_bytes, boot_blobs) =
            collect_template_blobs(name, &archive, bundle, exec_mode, variant)?;
        let region_size = |addr: u64, fallback: usize| -> u64 {
            inst_blobs
                .iter()
                .filter_map(|b| b.reloc.as_ref())
                .flat_map(|rg| &rg.regions)
                .find(|r| r.addr == addr && r.size > 0)
                .map_or(align_up_64(fallback) as u64, |r| r.size)
        };
        let weg_region_sizes = std::array::from_fn(|b| {
            weg_compiled[b].map_or(0, |addr| region_size(addr, meta.weg_per_expert_bytes[b]))
        });
        let prm_region_size = region_size(prm_compiled, meta.prm_per_expert_bytes);

        let program = |batch: Option<ExpertBatch>,
                       row_split,
                       (in_compiled, out_compiled): (u64, u64),
                       (in_bytes, out_bytes): (usize, usize),
                       (inst_blobs, inst_bytes, boot_blobs): (
            Vec<TemplateInstBlob>,
            u64,
            Vec<TemplateBootBlob>,
        )|
         -> Result<Self> {
            let tmpl = Self {
                name: name.to_owned(),
                exec_mode,
                k,
                n,
                in_is_16,
                out_is_16,
                w6,
                batch,
                row_split,
                in_bytes,
                out_bytes,
                in_scale: in_desc.scales.first().copied().unwrap_or(1.0),
                in_compiled,
                out_compiled,
                weg_compiled,
                weg_bytes: meta.weg_per_expert_bytes,
                weg_region_sizes,
                prm_compiled,
                prm_bytes: meta.prm_per_expert_bytes as u64,
                prm_region_size,
                inst_blobs,
                inst_bytes,
                boot_blobs,
            };
            tmpl.check_relocations()?;
            let boots: Vec<(usize, Vec<u8>)> = tmpl
                .boot_blobs
                .iter()
                .map(|b| (b.core_seq, b.raw.clone()))
                .collect();
            validate_imem_boots_for_mode(name, exec_mode, &boots)?;
            Ok(tmpl)
        };
        let decode = program(
            None,
            None,
            (in_compiled, out_compiled),
            (in_bytes, out_bytes),
            (inst_blobs, inst_bytes, boot_blobs),
        )?;

        let mut batched = [None, None];
        if has_batches && let Some(gv) = &archive.graph.gemm_variants {
            let mode_name = match exec_mode {
                CoreMode::Single => "single",
                CoreMode::Global4 => "global4",
                CoreMode::Global8 => "global8",
                _ => {
                    return Err(invalid(format!(
                        "{name}: unsupported expert execution mode {exec_mode:?}"
                    )));
                }
            };
            for (rows, slot) in BATCH_WIDTHS.into_iter().zip(&mut batched) {
                let Some(v) = gv.variants.iter().find(|v| v.rows == rows) else {
                    continue;
                };
                if v.input_layout != GemmInputLayout::PlanarTileMajor
                    || v.output_layout != GemmOutputLayout::PlanarPerOcTile
                    || v.core_mode.as_deref().is_some_and(|mode| mode != mode_name)
                    || !in_row_bytes.is_multiple_of(if in_is_16 { 128 } else { 64 })
                    || !out_row_bytes.is_multiple_of(if out_is_16 { 128 } else { 64 })
                {
                    return Err(invalid(format!(
                        "{name}: unsupported M{rows} expert layout or mode"
                    )));
                }
                let [input, output] = v
                    .io_addrs
                    .ok_or_else(|| invalid(format!("{name}: M{rows} expert needs io_addrs")))?;
                let (mut inst_blobs, _, boot_blobs) =
                    collect_template_blobs(name, &archive, bundle, exec_mode, Some(v.id))?;
                let inst_bytes = pad_to_bootstrap_loads(name, &mut inst_blobs, &boot_blobs)?;
                let tmpl = program(
                    Some(ExpertBatch {
                        rows,
                        k_super_lim: v.k_super_lim.unwrap_or(gv.k_super_lim),
                    }),
                    validated.split(v.id),
                    (input, output),
                    (
                        checked_dimension(rows.checked_mul(in_row_bytes), name)?,
                        checked_dimension(rows.checked_mul(out_row_bytes), name)?,
                    ),
                    (inst_blobs, inst_bytes, boot_blobs),
                )?;
                tmpl.check_dma_ranges(&meta.weg_per_expert_bytes)?;
                *slot = Some(Box::new(tmpl));
            }
        }
        Ok((decode, batched))
    }

    /// Input, output, weights, parameters and code as `(compiled base, placed base, bytes)`, all
    /// placed at their compiled addresses.
    fn dma_regions(&self, weg_bytes: &[usize; MOE_DDR_BANKS]) -> Vec<(u64, u64, u64)> {
        let region = |base: u64, size: usize| (base, base, size as u64);
        let mut regions = vec![
            region(self.in_compiled, self.in_bytes),
            region(self.out_compiled, self.out_bytes),
            (self.prm_compiled, self.prm_compiled, self.prm_bytes),
        ];
        regions.extend(
            self.weg_compiled
                .iter()
                .zip(weg_bytes)
                .filter_map(|(addr, &len)| addr.map(|base| region(base, len))),
        );
        regions.extend(
            self.inst_blobs
                .iter()
                .map(|b| region(b.compiled_addr, b.raw.len())),
        );
        regions
    }

    /// Refuse a program whose DMA leaves the regions of [`Self::dma_regions`], stores anywhere but
    /// in its output, or may change the instructions of a core.
    fn check_dma_ranges(&self, weg_bytes: &[usize; MOE_DDR_BANKS]) -> Result<()> {
        let regions = self.dma_regions(weg_bytes);
        let global = matches!(self.exec_mode, CoreMode::Global4 | CoreMode::Global8);
        let streams = self.inst_blobs.iter().map(|b| (&b.raw, &b.reloc, false));
        let boots = self.boot_blobs.iter().map(|b| (&b.raw, &b.reloc, true));
        for (raw, reloc, bootstrap) in streams.chain(boots) {
            check_expert_dma_ranges(
                &self.name,
                raw,
                bootstrap,
                global,
                reloc.as_ref(),
                &regions,
                self.out_compiled,
            )?;
        }
        self.prove_input_reuse(&[], self.out_compiled)
            .map_err(|reason| invalid(format!("{}: {reason}", self.name)))
    }

    /// Refuse a template that a dispatch could not move completely. A compiled address left in a
    /// relocated stream reads or writes whatever memory is there, so:
    ///
    /// - the addresses [`Self::redirects`] moves are distinct, and each is patched somewhere;
    /// - a patch moves one of those addresses, and patches both the address word and the bank
    ///   field of the DMA word that uses it;
    /// - every DMA word with a DDR side has its bank field patched;
    /// - no word is patched twice, and none lies past the end of its stream.
    ///
    /// [`check_subgraph_relocs`] runs first and follows the registers: a patch on a word that is not
    /// an address, or an address loaded a second time without a patch, is refused there.
    fn check_relocations(&self) -> Result<()> {
        let sources: Vec<u64> = self
            .redirects(0, 0, &[Some(0); MOE_DDR_BANKS], 0, 0)
            .iter()
            .map(|&(src, _)| src)
            .collect();
        check_template_relocations(&self.name, &sources, &self.inst_blobs, &self.boot_blobs)
    }

    /// `(compiled base, run-time base)` pairs, matched in this order.
    fn redirects(
        &self,
        in_phy: u64,
        out_phy: u64,
        weg: &[Option<u64>; MOE_DDR_BANKS],
        prm: u64,
        inst_base: u64,
    ) -> Vec<(u64, u64)> {
        let mut r = Vec::with_capacity(3 + MOE_DDR_BANKS + self.inst_blobs.len());
        r.push((self.in_compiled, in_phy));
        r.push((self.out_compiled, out_phy));
        for (compiled, placed) in self.weg_compiled.iter().zip(weg) {
            if let (Some(c), Some(p)) = (compiled, placed) {
                r.push((*c, *p));
            }
        }
        r.push((self.prm_compiled, prm));
        for ib in &self.inst_blobs {
            r.push((ib.compiled_addr, inst_base + ib.slot_offset));
        }
        r
    }

    fn relocate_instructions(&self, image: &mut [u8], redirects: &[(u64, u64)]) -> Result<()> {
        relocate_inst_blobs(&self.inst_blobs, image, redirects)
    }

    fn writes_to_slot(&self) -> bool {
        blobs_write_to_slot(&self.inst_blobs, &self.boot_blobs)
    }

    /// Prove that the program at this placement can preserve a staged input. An empty redirect
    /// list checks the compiled placement.
    fn prove_input_reuse(
        &self,
        redirects: &[(u64, u64)],
        out_base: u64,
    ) -> std::result::Result<(), String> {
        let out_end = out_base
            .checked_add(self.out_bytes as u64)
            .ok_or_else(|| "output extent overflows".to_owned())?;
        let relocate = |code: &mut Cow<'_, [u8]>, reloc: &Option<RelocGroup>| {
            if !redirects.is_empty() && reloc.is_some() {
                relocate_blob(code.to_mut(), reloc, redirects).map_err(|err| err.to_string())?;
            }
            Ok::<(), String>(())
        };
        let mut boots = Vec::with_capacity(self.boot_blobs.len());
        for blob in &self.boot_blobs {
            let mut code = Cow::Borrowed(blob.raw.as_slice());
            relocate(&mut code, &blob.reloc)?;
            boots.push(code);
        }
        let mut streams = Vec::with_capacity(self.inst_blobs.len());
        for blob in &self.inst_blobs {
            let mut code = Cow::Borrowed(blob.raw.as_slice());
            relocate(&mut code, &blob.reloc)?;
            let addr = redirects
                .iter()
                .find_map(|&(src, dst)| (src == blob.compiled_addr).then_some(dst))
                .unwrap_or(blob.compiled_addr);
            streams.push((addr, code));
        }
        let global = matches!(self.exec_mode, CoreMode::Global4 | CoreMode::Global8);
        let prm_base = redirects
            .iter()
            .find_map(|&(src, dst)| (src == self.prm_compiled).then_some(dst))
            .unwrap_or(self.prm_compiled);
        let params = (prm_base, prm_base.saturating_add(self.prm_bytes));
        if let Some(geom) = self.row_split {
            let placed = |base| {
                redirects
                    .iter()
                    .find_map(|&(src, dst)| (src == base).then_some(dst))
                    .unwrap_or(base)
            };
            let mut data = vec![params];
            for (&addr, len) in self.weg_compiled.iter().zip(self.weg_bytes) {
                if let Some(addr) = addr {
                    let start = placed(addr);
                    let end = start
                        .checked_add(len as u64)
                        .ok_or("weight extent overflows")?;
                    data.push((start, end));
                }
            }
            let boots: Vec<_> = self
                .boot_blobs
                .iter()
                .map(|b| b.core_seq)
                .zip(boots)
                .collect();
            geom.check_program(
                &self.name,
                &boots,
                &streams,
                (placed(self.in_compiled), out_base),
                &data,
            )
            .map_err(|err| err.to_string())
        } else {
            expert_stores_within_output(&boots, &streams, global, params, (out_base, out_end))
        }
    }
}

/// Checked chain template `.n40` running `experts` slots of one group in a single dispatch.
/// Input reuse is never enabled for chains.
struct ChainTemplate {
    name: String,
    experts: usize,
    shared_input: bool,
    exec_mode: CoreMode,
    k: usize,
    n: usize,
    in_is_16: bool,
    out_is_16: bool,
    w6: bool,
    in_bytes: usize,
    out_bytes: usize,
    in_stride: usize,
    out_stride: usize,
    total_in_bytes: usize,
    total_out_bytes: usize,
    in_scale: f32,
    in_compiled: u64,
    out_compiled: u64,
    per_slot_in_relocs: bool,
    per_slot_out_relocs: bool,
    weg_compiled: Vec<[Option<u64>; MOE_DDR_BANKS]>,
    prm_compiled: Vec<u64>,
    prm_span: u64,
    inst_blobs: Vec<TemplateInstBlob>,
    inst_bytes: u64,
    boot_blobs: Vec<TemplateBootBlob>,
}

impl ChainTemplate {
    fn read(
        reader: &N40PackArchive,
        meta: &MoeGroupMeta,
        single: &ExpertTemplate,
        chain: &MoeChainMeta,
        shared_input: bool,
    ) -> Result<Self> {
        let name = chain.template_n40.as_str();
        let experts = chain.experts;
        if experts < 2 {
            return Err(invalid(format!(
                "{name}: chain must hold at least 2 experts, got {experts}"
            )));
        }
        let raw = reader.read_entry(name)?;
        let archive = N40Archive::parse(&raw)?;
        archive.verify_checksums()?;
        validate_variant_io(
            name,
            &archive,
            reader.has_required_feature(FEATURE_VARIANT_IO_V1),
        )?;
        validate_slot_activations(
            name,
            &archive,
            reader.has_required_feature(FEATURE_A16_S8S8_V1),
            reader.has_required_feature(FEATURE_BATCHED_GEMM_V1),
            reader.has_required_feature(FEATURE_W6_PLANES_V1),
            experts,
        )?;
        let bundle = archive
            .bundles
            .first()
            .ok_or_else(|| invalid(format!("{name}: empty bundle")))?;
        let exec_mode = select_pack_exec_mode(&archive);
        if exec_mode != single.exec_mode {
            return Err(invalid(format!(
                "{name}: chain mode {exec_mode:?} does not match template mode {:?}",
                single.exec_mode
            )));
        }
        check_subgraph_relocs(name, &archive, exec_mode)?;
        check_subgraph_decoded(name, &archive, exec_mode)?;
        let in_is_16 = archive.graph.in_act_bits == 16;
        let out_is_16 = archive.graph.out_act_bits == 16;
        let w6 = archive.graph.w6_planes.is_some();
        if (in_is_16, out_is_16, w6) != (single.in_is_16, single.out_is_16, single.w6) {
            return Err(invalid(format!(
                "{name}: chain activation/W6 widths ({in_is_16}, {out_is_16}, {w6}) do not match single template"
            )));
        }

        let in_desc = bundle
            .inputs
            .first()
            .ok_or_else(|| invalid(format!("{name}: no inputs")))?;
        let out_desc = bundle
            .outputs
            .first()
            .ok_or_else(|| invalid(format!("{name}: no outputs")))?;
        let in_scale = in_desc.scales.first().copied().unwrap_or(1.0);
        if in_scale.to_bits() != single.in_scale.to_bits() {
            return Err(invalid(format!(
                "{name}: chain input scale {in_scale} does not match single template {}",
                single.in_scale
            )));
        }
        let in_bytes = single.in_bytes;
        let out_bytes = single.out_bytes;
        let in_stride = align_up_64(in_bytes);
        let out_stride = align_up_64(out_bytes);
        let total_in_bytes = if shared_input {
            in_bytes
        } else {
            checked_dimension(experts.checked_mul(in_stride), name)?
        };
        let total_out_bytes = checked_dimension(experts.checked_mul(out_stride), name)?;
        let in_compiled = in_desc.addr_for_mode(exec_mode).unwrap_or(NPU40_DRAM_BASE);
        let out_compiled = out_desc.addr_for_mode(exec_mode).unwrap_or(NPU40_DRAM_BASE);
        let k_dev = if w6 { 2 * single.k } else { single.k };
        let chain_k_dev = checked_dimension(experts.checked_mul(k_dev), name)?;
        let chain_n = checked_dimension(experts.checked_mul(single.n), name)?;

        let expected_kind = if shared_input { "up" } else { "down" };
        let prov_kind = archive
            .graph
            .raw_provenance
            .get("chain_kind")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                invalid(format!(
                    "{name}: chain template missing provenance.chain_kind"
                ))
            })?;
        if prov_kind != expected_kind {
            return Err(invalid(format!(
                "{name}: provenance.chain_kind is {prov_kind:?}, expected {expected_kind:?}"
            )));
        }
        let prov_experts = archive
            .graph
            .raw_provenance
            .get("chain_experts")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                invalid(format!(
                    "{name}: chain template missing provenance.chain_experts"
                ))
            })?;
        if prov_experts != experts as u64 {
            return Err(invalid(format!(
                "{name}: provenance.chain_experts is {prov_experts}, expected {experts}"
            )));
        }

        let in_ok = if shared_input {
            bundle.inputs.len() == 1
                && in_desc.checked_logical_elements() == Some(k_dev)
                && in_desc
                    .checked_padded_elements()
                    .is_some_and(|p| p >= k_dev)
        } else if bundle.inputs.len() == 1 {
            in_desc.checked_logical_elements() == Some(chain_k_dev)
                && in_desc
                    .checked_padded_elements()
                    .is_some_and(|p| p >= chain_k_dev)
        } else {
            bundle.inputs.len() == experts
                && bundle.inputs.iter().enumerate().all(|(j, d)| {
                    d.checked_logical_elements() == Some(k_dev)
                        && d.checked_padded_elements().is_some_and(|p| p >= k_dev)
                        && in_compiled
                            .checked_add((j * in_stride) as u64)
                            .is_some_and(|want| d.addr_for_mode(exec_mode) == Some(want))
                })
        };
        if !in_ok {
            return Err(invalid(format!(
                "{name}: chain input descriptors do not match {experts} slots of {k_dev} elements"
            )));
        }
        let out_ok = if bundle.outputs.len() == 1 {
            out_desc.checked_logical_elements() == Some(chain_n)
                && out_desc
                    .checked_padded_elements()
                    .is_some_and(|p| p >= chain_n)
        } else {
            bundle.outputs.len() == experts
                && bundle.outputs.iter().enumerate().all(|(j, d)| {
                    d.checked_logical_elements() == Some(single.n)
                        && d.checked_padded_elements().is_some_and(|p| p >= single.n)
                        && out_compiled
                            .checked_add((j * out_stride) as u64)
                            .is_some_and(|want| d.addr_for_mode(exec_mode) == Some(want))
                })
        };
        if !out_ok {
            return Err(invalid(format!(
                "{name}: chain output descriptors do not match {experts} slots of {} elements",
                single.n
            )));
        }

        let variant = if bundle.instruction_blobs.is_empty() {
            None
        } else if bundle.variant_tables.is_empty() {
            Some(0)
        } else {
            let v = archive.select_variant(exec_mode, 1, 0).ok_or_else(|| {
                invalid(format!("{name}: no one-row variant for mode {exec_mode:?}"))
            })?;
            Some(v.variant_idx)
        };
        let decode_mode = validate_v8_variants_before_load(
            name,
            &archive,
            bundle,
            exec_mode,
            variant,
            in_compiled,
            out_compiled,
            total_in_bytes,
            total_out_bytes,
        )?
        .decode_mode;
        if decode_mode != exec_mode {
            return Err(invalid(format!(
                "{name}: chain templates must decode in {exec_mode:?}, got {decode_mode:?}"
            )));
        }

        let (inst_blobs, inst_bytes, boot_blobs) =
            collect_template_blobs(name, &archive, bundle, exec_mode, variant)?;

        let mut weg_blobs: [Vec<(u64, usize)>; MOE_DDR_BANKS] = Default::default();
        let mut prm_blobs: Vec<(u64, usize)> = Vec::new();
        for blob in &bundle.static_blobs {
            let Some(addr) = blob
                .addr_for_mode(exec_mode)
                .filter(|&a| a >= NPU40_DRAM_BASE)
            else {
                continue;
            };
            match blob.kind {
                BlobKind::Weights => {
                    let bank = ((addr - NPU40_DRAM_BASE) / BANK_STRIDE) as usize;
                    let list = weg_blobs.get_mut(bank).ok_or_else(|| {
                        invalid(format!(
                            "{name}: weight blob in bank {bank} past {MOE_DDR_BANKS}"
                        ))
                    })?;
                    list.push((addr, blob.data_len));
                }
                BlobKind::Descriptor => prm_blobs.push((addr, blob.data_len)),
                _ => {}
            }
        }
        // Programs carry the parameters' region kind, so skip the addresses they load from.
        let program_addrs: BTreeSet<u64> = inst_blobs.iter().map(|b| b.compiled_addr).collect();
        let region_base = |kind: u32, bank_filter: Option<usize>, stride: u64| -> Option<u64> {
            let mut addrs: Vec<u64> = inst_blobs
                .iter()
                .filter_map(|b| b.reloc.as_ref())
                .flat_map(|rg| &rg.regions)
                .filter(|r| {
                    r.kind == kind
                        && r.addr >= NPU40_DRAM_BASE
                        && !program_addrs.contains(&r.addr)
                        && bank_filter.is_none_or(|b| {
                            ((r.addr - NPU40_DRAM_BASE) / BANK_STRIDE) as usize == b
                        })
                })
                .map(|r| r.addr)
                .collect();
            addrs.sort_unstable();
            addrs.dedup();
            if addrs.len() == experts
                && addrs.iter().enumerate().all(|(j, &a)| {
                    addrs[0]
                        .checked_add((j as u64).saturating_mul(stride))
                        .is_some_and(|want| a == want)
                })
            {
                Some(addrs[0])
            } else {
                None
            }
        };
        let mut weg_bases: [Option<u64>; MOE_DDR_BANKS] = [None; MOE_DDR_BANKS];
        for (bank, blobs) in weg_blobs.iter_mut().enumerate() {
            blobs.sort_unstable();
            if single.weg_compiled[bank].is_none() {
                if !blobs.is_empty() {
                    return Err(invalid(format!(
                        "{name}: chain has weights in bank {bank}, the single template none"
                    )));
                }
                continue;
            }
            let w_b = single.weg_region_sizes[bank];
            let per = meta.weg_per_expert_bytes[bank];
            let w_b_usize = usize::try_from(w_b)
                .map_err(|_| invalid(format!("{name}: bank {bank} region size overflows")))?;
            let want_per = checked_dimension(experts.checked_mul(per), name)?;
            let want_reg = checked_dimension(experts.checked_mul(w_b_usize), name)?;
            let base = match blobs.as_slice() {
                [(base, len)]
                    if *len == want_per
                        || *len == want_reg
                        || *len == per
                        || *len == w_b_usize =>
                {
                    *base
                }
                many if many.len() == experts
                    && many.iter().enumerate().all(|(j, &(addr, len))| {
                        many[0]
                            .0
                            .checked_add((j as u64).saturating_mul(w_b))
                            .is_some_and(|want| addr == want)
                            && (len == per || len == w_b_usize)
                    }) =>
                {
                    many[0].0
                }
                [] => region_base(5, Some(bank), w_b).ok_or_else(|| {
                    invalid(format!(
                        "{name}: chain bank {bank} missing {experts} weight regions of stride {w_b} B"
                    ))
                })?,
                _ => {
                    return Err(invalid(format!(
                        "{name}: chain bank {bank} weight blobs do not match {experts} slots of {per} B (region {w_b} B)"
                    )));
                }
            };
            let span = (experts as u64)
                .checked_mul(w_b)
                .ok_or_else(|| invalid(format!("{name}: bank {bank} weight span overflows")))?;
            let rel = base - NPU40_DRAM_BASE;
            if rel / BANK_STRIDE != bank as u64 || rel % BANK_STRIDE + span > BANK_STRIDE {
                return Err(invalid(format!(
                    "{name}: bank {bank} chain weight regions cross a 4 GiB bank boundary"
                )));
            }
            weg_bases[bank] = Some(base);
        }

        prm_blobs.sort_unstable();
        let p_sz = single.prm_region_size;
        let prm_per = meta.prm_per_expert_bytes;
        let p_usize = usize::try_from(p_sz)
            .map_err(|_| invalid(format!("{name}: parameter region size overflows")))?;
        let want_prm_per = checked_dimension(experts.checked_mul(prm_per), name)?;
        let want_prm_reg = checked_dimension(experts.checked_mul(p_usize), name)?;
        let prm_base = match prm_blobs.as_slice() {
            [(base, len)]
                if *len == want_prm_per
                    || *len == want_prm_reg
                    || *len == prm_per
                    || *len == p_usize =>
            {
                *base
            }
            many if many.len() == experts
                && many.iter().enumerate().all(|(j, &(addr, len))| {
                    many[0]
                        .0
                        .checked_add((j as u64).saturating_mul(p_sz))
                        .is_some_and(|want| addr == want)
                        && (len == prm_per || len == p_usize)
                }) =>
            {
                many[0].0
            }
            [] => region_base(6, None, p_sz).ok_or_else(|| {
                invalid(format!(
                    "{name}: chain missing {experts} parameter regions of stride {p_sz} B"
                ))
            })?,
            _ => {
                return Err(invalid(format!(
                    "{name}: chain parameter blobs do not match {experts} slots of {prm_per} B (region {p_sz} B)"
                )));
            }
        };
        let prm_span = (experts as u64)
            .checked_mul(p_sz)
            .ok_or_else(|| invalid(format!("{name}: parameter span overflows")))?;
        if (prm_base - NPU40_DRAM_BASE) % BANK_STRIDE + prm_span > BANK_STRIDE {
            return Err(invalid(format!(
                "{name}: chain parameter regions cross a 4 GiB bank boundary"
            )));
        }

        let mut weg_compiled = Vec::with_capacity(experts);
        let mut prm_compiled = Vec::with_capacity(experts);
        for j in 0..experts {
            let j_u64 = j as u64;
            weg_compiled.push(std::array::from_fn(|b| {
                weg_bases[b].map(|base| base + j_u64 * single.weg_region_sizes[b])
            }));
            prm_compiled.push(prm_base + j_u64 * p_sz);
        }

        let all_patch_bases: BTreeSet<u64> = inst_blobs
            .iter()
            .map(|b| &b.reloc)
            .chain(boot_blobs.iter().map(|b| &b.reloc))
            .flatten()
            .flat_map(|rg| rg.patches.iter().map(|p| p.base_addr))
            .collect();
        let per_slot_in_relocs = !shared_input
            && (1..experts).any(|j| {
                in_compiled
                    .checked_add((j * in_stride) as u64)
                    .is_some_and(|a| all_patch_bases.contains(&a))
            });
        let per_slot_out_relocs = (1..experts).any(|j| {
            out_compiled
                .checked_add((j * out_stride) as u64)
                .is_some_and(|a| all_patch_bases.contains(&a))
        });

        let tmpl = Self {
            name: name.to_owned(),
            experts,
            shared_input,
            exec_mode,
            k: single.k,
            n: single.n,
            in_is_16,
            out_is_16,
            w6,
            in_bytes,
            out_bytes,
            in_stride,
            out_stride,
            total_in_bytes,
            total_out_bytes,
            in_scale,
            in_compiled,
            out_compiled,
            per_slot_in_relocs,
            per_slot_out_relocs,
            weg_compiled,
            prm_compiled,
            prm_span,
            inst_blobs,
            inst_bytes,
            boot_blobs,
        };
        tmpl.check_relocations()?;
        let boots: Vec<(usize, Vec<u8>)> = tmpl
            .boot_blobs
            .iter()
            .map(|b| (b.core_seq, b.raw.clone()))
            .collect();
        validate_imem_boots_for_mode(name, exec_mode, &boots)?;
        tmpl.check_compiled_stores()?;
        Ok(tmpl)
    }

    /// Refuse the chain template unless every DDR store at its compiled placement lies inside
    /// `out_compiled .. out_compiled + total_out_bytes` and every code load/on-chip DMA passes
    /// [`expert_stores_within_output`].
    fn check_compiled_stores(&self) -> Result<()> {
        let out_end = self
            .out_compiled
            .checked_add(self.total_out_bytes as u64)
            .ok_or_else(|| invalid(format!("{}: output extent overflows", self.name)))?;
        let boots: Vec<Cow<'_, [u8]>> = self
            .boot_blobs
            .iter()
            .map(|b| Cow::Borrowed(b.raw.as_slice()))
            .collect();
        let streams: Vec<(u64, Cow<'_, [u8]>)> = self
            .inst_blobs
            .iter()
            .map(|b| (b.compiled_addr, Cow::Borrowed(b.raw.as_slice())))
            .collect();
        let global = matches!(self.exec_mode, CoreMode::Global4 | CoreMode::Global8);
        let prm_base = self.prm_compiled[0];
        let params = (prm_base, prm_base.saturating_add(self.prm_span));
        expert_stores_within_output(
            &boots,
            &streams,
            global,
            params,
            (self.out_compiled, out_end),
        )
        .map_err(|reason| invalid(format!("{}: {reason}", self.name)))
    }

    /// Refuse the chain template at its run-time device placement unless every DDR store lies
    /// inside `io_phy.1 .. io_phy.1 + total_out_bytes` for every bank and every slot combination
    /// in `(0..slots)^N`.
    ///
    /// Why one symbolic relocated trace covers all `slots^N` combinations strictly:
    /// 1. `io_phy` (`in_phy`, `out_phy`) and `inst_base` are fixed for this loaded group.
    /// 2. Every weight slab `slabs.weg[b]` and the parameter slab `slabs.prm` lie inside a single
    ///    4 GiB DDR bank across all `0..slots` (verified below), so the relocated DMA bank fields
    ///    (`L1`/`L2`) are identical for every slot tuple in `(0..slots)^N`.
    /// 3. Changing the `N` chosen slab slots only alters the 32-bit `MOVI` (`L0`) immediates
    ///    patched against `weg_compiled` or `prm_compiled`. Abstracting every such `MOVI` word to
    ///    unknown (`None`) during the trace over the relocated bytes proves that no branch,
    ///    on-chip DMA, code load, or DDR store extent depends on any slot's weight or parameter
    ///    address, so every slot combination executes the exact same store extents inside
    ///    `out_phy .. out_phy + total_out_bytes`.
    fn check_relocated_stores(
        &self,
        slabs: &ExpertSlabs,
        inst_base: u64,
        slots: usize,
        io_phy: (u64, u64),
    ) -> Result<()> {
        if slots == 0 {
            return Err(invalid(format!("{}: group has no expert slots", self.name)));
        }
        let check_single_bank = |label: &str, base: u64, stride: u64| -> Result<()> {
            let span = (slots as u64)
                .checked_mul(stride)
                .filter(|&s| s > 0)
                .ok_or_else(|| invalid(format!("{}: {label} slab span overflows", self.name)))?;
            let rel = base
                .checked_sub(NPU40_DRAM_BASE)
                .ok_or_else(|| invalid(format!("{}: {label} slab below DRAM base", self.name)))?;
            if (rel % BANK_STRIDE)
                .checked_add(span)
                .is_none_or(|end| end > BANK_STRIDE)
            {
                return Err(invalid(format!(
                    "{}: {label} slab crosses a 4 GiB DDR bank boundary",
                    self.name
                )));
            }
            Ok(())
        };
        for (bank, (alloc, &stride)) in slabs.weg.iter().zip(&slabs.weg_strides).enumerate() {
            if let Some(alloc) = alloc {
                check_single_bank(&format!("weight bank {bank}"), alloc.phy_addr(), stride)?;
            }
        }
        check_single_bank(
            "parameter",
            slabs.prm.as_ref().expect("fixed prm slab").phy_addr(),
            slabs.prm_stride,
        )?;

        let out_base = io_phy.1;
        let out_end = out_base
            .checked_add(self.total_out_bytes as u64)
            .ok_or_else(|| invalid(format!("{}: relocated output extent overflows", self.name)))?;
        let zero_slots = vec![0usize; self.experts];
        let redirects = slabs.chain_redirects(self, &zero_slots, inst_base, io_phy);

        let mut slot_bases: BTreeSet<u64> = self.prm_compiled.iter().copied().collect();
        for weg in &self.weg_compiled {
            slot_bases.extend(weg.iter().flatten().copied());
        }
        let unknown_l0_for = |reloc: &Option<RelocGroup>| -> Vec<u32> {
            let mut sites: Vec<u32> = reloc
                .iter()
                .flat_map(|rg| &rg.patches)
                .filter(|p| slot_bases.contains(&p.base_addr))
                .flat_map(|p| p.offset_lists[0].iter().copied())
                .collect();
            sites.sort_unstable();
            sites.dedup();
            sites
        };

        let mut boots = Vec::with_capacity(self.boot_blobs.len());
        let mut boot_unknown_vecs = Vec::with_capacity(self.boot_blobs.len());
        for blob in &self.boot_blobs {
            let mut code = blob.raw.clone();
            relocate_blob(&mut code, &blob.reloc, &redirects)?;
            boots.push(Cow::Owned(code));
            boot_unknown_vecs.push(unknown_l0_for(&blob.reloc));
        }
        let mut streams = Vec::with_capacity(self.inst_blobs.len());
        let mut stream_unknown_vecs = Vec::with_capacity(self.inst_blobs.len());
        for blob in &self.inst_blobs {
            let mut code = blob.raw.clone();
            relocate_blob(&mut code, &blob.reloc, &redirects)?;
            streams.push((inst_base + blob.slot_offset, Cow::Owned(code)));
            stream_unknown_vecs.push(unknown_l0_for(&blob.reloc));
        }
        let boot_unknown: Vec<&[u32]> = boot_unknown_vecs.iter().map(Vec::as_slice).collect();
        let stream_unknown: Vec<&[u32]> = stream_unknown_vecs.iter().map(Vec::as_slice).collect();
        let global = matches!(self.exec_mode, CoreMode::Global4 | CoreMode::Global8);
        expert_stores_within_output_with_unknown_movi(
            &boots,
            &streams,
            global,
            (0, 0),
            (out_base, out_end),
            &boot_unknown,
            &stream_unknown,
        )
        .map_err(|reason| invalid(format!("{}: relocated placement: {reason}", self.name)))
    }

    fn redirects(
        &self,
        in_phy: u64,
        out_phy: u64,
        weg_slots: &[[Option<u64>; MOE_DDR_BANKS]],
        prm_slots: &[u64],
        inst_base: u64,
    ) -> Vec<(u64, u64)> {
        debug_assert_eq!(weg_slots.len(), self.experts);
        debug_assert_eq!(prm_slots.len(), self.experts);
        let mut r =
            Vec::with_capacity(2 + self.experts * (1 + MOE_DDR_BANKS) + self.inst_blobs.len());
        if self.per_slot_in_relocs {
            for j in 0..self.experts {
                let off = (j * self.in_stride) as u64;
                r.push((self.in_compiled + off, in_phy + off));
            }
        } else {
            r.push((self.in_compiled, in_phy));
        }
        if self.per_slot_out_relocs {
            for j in 0..self.experts {
                let off = (j * self.out_stride) as u64;
                r.push((self.out_compiled + off, out_phy + off));
            }
        } else {
            r.push((self.out_compiled, out_phy));
        }
        for (((weg_c, weg_p), &prm_c), &prm_p) in self
            .weg_compiled
            .iter()
            .zip(weg_slots)
            .zip(&self.prm_compiled)
            .zip(prm_slots)
        {
            for (compiled, placed) in weg_c.iter().zip(weg_p) {
                if let (Some(c), Some(p)) = (compiled, placed) {
                    r.push((*c, *p));
                }
            }
            r.push((prm_c, prm_p));
        }
        for ib in &self.inst_blobs {
            r.push((ib.compiled_addr, inst_base + ib.slot_offset));
        }
        r
    }

    fn check_relocations(&self) -> Result<()> {
        let dummy_weg = vec![[Some(0u64); MOE_DDR_BANKS]; self.experts];
        let dummy_prm = vec![0u64; self.experts];
        let sources: Vec<u64> = self
            .redirects(0, 0, &dummy_weg, &dummy_prm, 0)
            .into_iter()
            .map(|(src, _)| src)
            .collect();
        check_template_relocations(&self.name, &sources, &self.inst_blobs, &self.boot_blobs)
    }

    fn relocate_instructions(&self, image: &mut [u8], redirects: &[(u64, u64)]) -> Result<()> {
        relocate_inst_blobs(&self.inst_blobs, image, redirects)
    }

    fn writes_to_slot(&self) -> bool {
        blobs_write_to_slot(&self.inst_blobs, &self.boot_blobs)
    }
}

/// One group, checked against its template and the sizes of its slab entries.
struct GroupPlan {
    meta: MoeGroupMeta,
    tmpl: ExpertTemplate,
    /// Programs for [`BATCH_WIDTHS`] rows.
    batched: [Option<Box<ExpertTemplate>>; 2],
    shared_input: bool,
    /// Chain templates sorted descending by `experts` (e.g. 4, then 2).
    chains: Vec<ChainTemplate>,
    out_scales: Vec<f32>,
    max_w_l2: Vec<f32>,
}

impl GroupPlan {
    fn read(
        reader: &N40PackArchive,
        meta: MoeGroupMeta,
        k: usize,
        n: usize,
        shared_input: bool,
        strict_host_tensors: bool,
    ) -> Result<Self> {
        let name = meta.template_n40.clone();
        let slots = meta.expert_ids.len();
        if slots == 0 {
            return Err(invalid(format!("{name}: group has no experts")));
        }
        let (tmpl, batched) = ExpertTemplate::read(reader, &meta, k, n)?;

        if !matches!(meta.bits, 2 | 4 | 6 | 8) || (meta.bits == 6) != tmpl.w6 {
            return Err(invalid(format!(
                "{name}: {} bit weights do not match the template (W6 planes: {})",
                meta.bits, tmpl.w6
            )));
        }
        let weights: usize = meta.weg_per_expert_bytes.iter().sum();
        let want = checked_dimension(
            k.div_ceil(64)
                .checked_mul(n.div_ceil(64))
                .and_then(|tiles| tiles.checked_mul(512 * usize::from(meta.bits))),
            &name,
        )?;
        validate_length(&name, "weight byte", weights, want)?;
        let want = n.div_ceil(64) * PRM_TILE_BYTES;
        if meta.prm_per_expert_bytes < want {
            return Err(invalid(format!(
                "{name}: {} parameter bytes per expert, need {want} for {n} outputs",
                meta.prm_per_expert_bytes
            )));
        }

        let slabs = meta
            .weg_entries
            .iter()
            .zip(meta.weg_per_expert_bytes)
            .filter_map(|(entry, per)| entry.as_ref().map(|e| (e, per)))
            .chain([(&meta.prm_entry, meta.prm_per_expert_bytes)]);
        for (entry, per) in slabs {
            let raw_len = reader
                .manifest()
                .find_entry(entry)
                .ok_or_else(|| ExtRuntimeError::EntryNotFound(entry.clone()))?
                .raw_len;
            let want = checked_dimension(slots.checked_mul(per), entry)?;
            validate_length(
                entry,
                "byte",
                usize::try_from(raw_len).unwrap_or(usize::MAX),
                want,
            )?;
        }

        if meta.out_scales_per_expert != 1 && meta.out_scales_per_expert != n {
            return Err(invalid(format!(
                "{name}: {} output scales per expert, expected 1 or {n}",
                meta.out_scales_per_expert
            )));
        }
        let scales = |entry: &str, per: usize| -> Result<Vec<f32>> {
            let want = checked_dimension(slots.checked_mul(per), entry)?;
            if strict_host_tensors {
                check_host_tensor_meta(reader, entry, &[want])?;
            }
            let v = read_host_f32(reader, entry)?;
            validate_length(entry, "element", v.len(), want)?;
            if v.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(invalid(format!(
                    "{entry}: values must be finite and not negative"
                )));
            }
            Ok(v)
        };
        let out_scales = scales(&meta.out_scales_entry, meta.out_scales_per_expert)?;
        let max_w_l2 = scales(&meta.max_w_l2_entry, 1)?;
        // 0 would turn off the guard that keeps the accumulator from overflowing.
        if tmpl.in_is_16 && max_w_l2.contains(&0.0) {
            return Err(invalid(format!(
                "{}: weight norms must be positive",
                meta.max_w_l2_entry
            )));
        }
        let mut chains = Vec::new();
        if moe_chain_enabled() {
            let mut seen_chain_lens = BTreeSet::new();
            chains.reserve(meta.chains.len());
            for chain in &meta.chains {
                if !seen_chain_lens.insert(chain.experts) {
                    return Err(invalid(format!(
                        "{name}: duplicate chain length {}",
                        chain.experts
                    )));
                }
                chains.push(ChainTemplate::read(
                    reader,
                    &meta,
                    &tmpl,
                    chain,
                    shared_input,
                )?);
            }
            chains.sort_by_key(|c| std::cmp::Reverse(c.experts));
        }
        Ok(Self {
            meta,
            tmpl,
            batched,
            shared_input,
            chains,
            out_scales,
            max_w_l2,
        })
    }
}

struct BankPlan {
    groups: Vec<GroupPlan>,
    /// `(group, slot)` of each expert.
    expert_map: Vec<(usize, usize)>,
}

impl BankPlan {
    #[cfg(test)]
    fn read(
        reader: &N40PackArchive,
        what: &str,
        meta: MoeBankMeta,
        dims: (usize, usize),
        num_experts: usize,
        shared_input: bool,
    ) -> Result<Self> {
        Self::read_inner(reader, what, meta, dims, num_experts, shared_input, false)
    }

    fn read_inner(
        reader: &N40PackArchive,
        what: &str,
        meta: MoeBankMeta,
        (k, n): (usize, usize),
        num_experts: usize,
        shared_input: bool,
        strict_host_tensors: bool,
    ) -> Result<Self> {
        if (meta.k, meta.n) != (k, n) {
            return Err(invalid(format!(
                "{what}: dimensions ({}, {}), expected ({k}, {n})",
                meta.k, meta.n
            )));
        }
        let mut map: Vec<Option<(usize, usize)>> = vec![None; num_experts];
        for (g, group) in meta.groups.iter().enumerate() {
            for (slot, &eid) in group.expert_ids.iter().enumerate() {
                let entry = map.get_mut(eid).ok_or_else(|| {
                    invalid(format!("{what}: expert {eid} of {num_experts} experts"))
                })?;
                if entry.replace((g, slot)).is_some() {
                    return Err(invalid(format!("{what}: expert {eid} is listed twice")));
                }
            }
        }
        let expert_map = map
            .into_iter()
            .enumerate()
            .map(|(eid, e)| e.ok_or_else(|| invalid(format!("{what}: expert {eid} is missing"))))
            .collect::<Result<_>>()?;
        let groups = meta
            .groups
            .into_iter()
            .map(|g| GroupPlan::read(reader, g, k, n, shared_input, strict_host_tensors))
            .collect::<Result<_>>()?;
        Ok(Self { groups, expert_map })
    }
}

/// Biases of the up and the down projection, row-major by expert. The host adds them.
struct ExpertBias {
    up: Vec<f32>,
    down: Vec<f32>,
}

impl ExpertBias {
    fn read(reader: &N40PackArchive, names: &[String; 2], dims: MoeDims) -> Result<Self> {
        let read = |name: &str, width: usize| {
            check_host_tensor_meta(reader, name, &[dims.num_experts, width])?;
            let data = read_host_f32(reader, name)?;
            let len = checked_dimension(dims.num_experts.checked_mul(width), name)?;
            validate_length(name, "element", data.len(), len)?;
            Ok::<_, ExtRuntimeError>(data)
        };
        Ok(Self {
            up: read(&names[0], MoeActivation::ClampedGlu.up_width(dims.inter))?,
            down: read(&names[1], dims.hidden)?,
        })
    }
}

/// One MoE layer read and checked on the host. See [`MoeLayerDispatch::load`].
pub(crate) struct MoeLayerPlan {
    prefix: String,
    dims: MoeDims,
    router: MoeRouter,
    activation: MoeActivation,
    bias: Option<ExpertBias>,
    shared_down_smooth_inv: Option<Vec<f32>>,
    shared_gate: Option<Vec<f32>>,
    up: BankPlan,
    down: BankPlan,
}

impl MoeLayerPlan {
    /// Read and check layer `layer_idx`. Touches no device; weight and parameter slabs are
    /// checked by size only and read when the layer is placed.
    pub(crate) fn read(reader: &N40PackArchive, layer_idx: usize, dims: MoeDims) -> Result<Self> {
        Self::read_with_policy::<SwiGluMetadata, SigmoidWithBiasScoring>(
            reader,
            layer_idx,
            dims,
            MoeLayerPolicy {
                activation: MoeActivation::SwiGlu,
                scoring: RouterScoring::SigmoidWithBiasTopK,
                allow_shared_gate: false,
                strict_host_tensors: false,
                rms_norm_eps: 0.0,
            },
            &mut BTreeSet::new(),
        )
    }

    /// Strict SwiGLU + `sigmoid_with_bias_top_k` MoE layer (GLM-4.7-Flash): checks host tensor
    /// kind and shape, requires `moe_router_bias`, and records every read entry in `used_entries`.
    pub(crate) fn read_sigmoid_strict<'a>(
        reader: &'a N40PackArchive,
        layer_idx: usize,
        dims: MoeDims,
        used_entries: &mut BTreeSet<&'a str>,
    ) -> Result<Self> {
        Self::read_with_policy::<SwiGluMetadata, SigmoidWithBiasScoring>(
            reader,
            layer_idx,
            dims,
            MoeLayerPolicy {
                activation: MoeActivation::SwiGlu,
                scoring: RouterScoring::SigmoidWithBiasTopK,
                allow_shared_gate: false,
                strict_host_tensors: true,
                rms_norm_eps: 0.0,
            },
            used_entries,
        )
    }

    pub(crate) fn read_relu2<'a>(
        reader: &'a N40PackArchive,
        layer_idx: usize,
        dims: MoeDims,
        used_entries: &mut BTreeSet<&'a str>,
    ) -> Result<Self> {
        Self::read_with_policy::<Relu2Metadata, SigmoidWithBiasScoring>(
            reader,
            layer_idx,
            dims,
            MoeLayerPolicy {
                activation: MoeActivation::Relu2,
                scoring: RouterScoring::SigmoidWithBiasTopK,
                allow_shared_gate: false,
                strict_host_tensors: false,
                rms_norm_eps: 0.0,
            },
            used_entries,
        )
    }

    /// Read and check a SwiGLU MoE layer with `softmax_top_k` routing and an optional scalar
    /// `shared_expert_gate` (Qwen4-MoE).
    pub(crate) fn read_softmax_gated<'a>(
        reader: &'a N40PackArchive,
        layer_idx: usize,
        dims: MoeDims,
        used_entries: &mut BTreeSet<&'a str>,
    ) -> Result<Self> {
        Self::read_with_policy::<SwiGluMetadata, SoftmaxTopKScoring>(
            reader,
            layer_idx,
            dims,
            MoeLayerPolicy {
                activation: MoeActivation::SwiGlu,
                scoring: RouterScoring::SoftmaxTopK,
                allow_shared_gate: true,
                strict_host_tensors: false,
                rms_norm_eps: 0.0,
            },
            used_entries,
        )
    }

    /// Strict SwiGLU + `softmax_top_k` MoE layer without a shared expert (Qwen3-MoE): checks host
    /// tensor kind and shape, refuses router/expert biases and shared experts, and records every
    /// read entry in `used_entries`.
    pub(crate) fn read_softmax_strict<'a>(
        reader: &'a N40PackArchive,
        layer_idx: usize,
        dims: MoeDims,
        used_entries: &mut BTreeSet<&'a str>,
    ) -> Result<Self> {
        Self::read_with_policy::<SwiGluMetadata, SoftmaxTopKScoring>(
            reader,
            layer_idx,
            dims,
            MoeLayerPolicy {
                activation: MoeActivation::SwiGlu,
                scoring: RouterScoring::SoftmaxTopK,
                allow_shared_gate: false,
                strict_host_tensors: true,
                rms_norm_eps: 0.0,
            },
            used_entries,
        )
    }

    /// A gpt-oss layer: experts with biases, no shared expert.
    pub(crate) fn read_clamped_glu<'a>(
        reader: &'a N40PackArchive,
        layer_idx: usize,
        dims: MoeDims,
        used_entries: &mut BTreeSet<&'a str>,
    ) -> Result<Self> {
        Self::read_with_policy::<ClampedGluMetadata, AnyRouterScoring>(
            reader,
            layer_idx,
            dims,
            MoeLayerPolicy {
                activation: MoeActivation::ClampedGlu,
                scoring: RouterScoring::BiasedTopKSoftmax,
                allow_shared_gate: false,
                strict_host_tensors: true,
                rms_norm_eps: 0.0,
            },
            used_entries,
        )
    }

    /// A Gemma 4 MoE layer: GELU-tanh experts without biases or a shared expert, and Gemma 4's
    /// RMSNorm + `router_scale` + `per_expert_scale` softmax router.
    pub(crate) fn read_gemma4<'a>(
        reader: &'a N40PackArchive,
        layer_idx: usize,
        dims: MoeDims,
        rms_norm_eps: f32,
        used_entries: &mut BTreeSet<&'a str>,
    ) -> Result<Self> {
        Self::read_with_policy::<GeluTanhMetadata, Gemma4SoftmaxTopKScoring>(
            reader,
            layer_idx,
            dims,
            MoeLayerPolicy {
                activation: MoeActivation::GeluTanh,
                scoring: RouterScoring::Gemma4SoftmaxTopK,
                allow_shared_gate: false,
                strict_host_tensors: true,
                rms_norm_eps,
            },
            used_entries,
        )
    }

    /// Strict softcapped SwiGLU + `sigmoid_with_bias_top_k` MoE layer without a shared expert
    /// (Inkling-2-Mini).
    pub(crate) fn read_swiglu_softcap<'a>(
        reader: &'a N40PackArchive,
        layer_idx: usize,
        dims: MoeDims,
        gate_softcap: f32,
        up_softcap: f32,
        used_entries: &mut BTreeSet<&'a str>,
    ) -> Result<Self> {
        Self::read_with_policy::<SwiGluSoftcapMetadata, SigmoidWithBiasScoring>(
            reader,
            layer_idx,
            dims,
            MoeLayerPolicy {
                activation: MoeActivation::SwiGluSoftcap {
                    gate_softcap,
                    up_softcap,
                },
                scoring: RouterScoring::SigmoidWithBiasTopK,
                allow_shared_gate: false,
                strict_host_tensors: true,
                rms_norm_eps: 0.0,
            },
            used_entries,
        )
    }

    fn read_with_policy<'a, A: ActivationMetadata, S: ScoringMetadata>(
        reader: &'a N40PackArchive,
        layer_idx: usize,
        dims: MoeDims,
        policy: MoeLayerPolicy,
        used_entries: &mut BTreeSet<&'a str>,
    ) -> Result<Self> {
        let prefix = format!("layer_{layer_idx:02}");
        let meta_name = format!("{prefix}_moe_meta.json");
        let meta: MoeLayerMeta<A, S> = serde_json::from_slice(&reader.read_entry(&meta_name)?)
            .map_err(|e| invalid(format!("{meta_name}: {e}")))?;
        if meta.version != 1 {
            return Err(invalid(format!(
                "{meta_name}: unsupported version {}",
                meta.version
            )));
        }
        if !meta.scoring.matches(policy.scoring) || !meta.activation.matches(policy.activation) {
            return Err(invalid(format!(
                "{meta_name}: this scoring rule or activation is not supported for the model"
            )));
        }
        // gpt-oss and Gemma 4 MoE softmax rules have no further global scale, and their top-k
        // probabilities always normalize to 1 (Gemma 4 scales each expert via `per_expert_scale`).
        if matches!(
            policy.scoring,
            RouterScoring::BiasedTopKSoftmax | RouterScoring::Gemma4SoftmaxTopK
        ) && (meta.routed_scaling_factor != 1.0 || !meta.norm_topk_prob)
        {
            return Err(invalid(format!(
                "{meta_name}: routed_scaling_factor {} or norm_topk_prob {} is not supported for the model",
                meta.routed_scaling_factor, meta.norm_topk_prob
            )));
        }
        let got = MoeDims {
            hidden: dims.hidden,
            num_experts: meta.num_experts,
            top_k: meta.top_k,
            inter: meta.moe_intermediate_size,
            shared_inter: meta.shared_intermediate_size,
        };
        if got != dims {
            return Err(invalid(format!(
                "{meta_name}: {got:?} does not match the model config {dims:?}"
            )));
        }

        let router_name = format!("{prefix}_moe_router_w");
        let router_bias_name = format!("{prefix}_moe_router_bias");
        let router_scale_name = format!("{prefix}_moe_router_scale");
        let per_expert_scale_name = format!("{prefix}_moe_per_expert_scale");
        if policy.strict_host_tensors {
            check_host_tensor_meta(reader, &router_name, &[dims.num_experts, dims.hidden])?;
        }
        let router = if policy.scoring == RouterScoring::Gemma4SoftmaxTopK {
            check_host_tensor_meta(reader, &router_scale_name, &[dims.hidden])?;
            check_host_tensor_meta(reader, &per_expert_scale_name, &[dims.num_experts])?;
            MoeRouter::new_gemma4(
                &router_name,
                read_host_f32(reader, &router_name)?,
                read_host_f32(reader, &router_scale_name)?,
                read_host_f32(reader, &per_expert_scale_name)?,
                policy.rms_norm_eps,
                dims,
            )?
        } else {
            let router_bias = match policy.scoring {
                RouterScoring::SigmoidWithBiasTopK if policy.strict_host_tensors => {
                    check_host_tensor_meta(reader, &router_bias_name, &[dims.num_experts])?;
                    Some(
                        read_host_f32_opt(reader, &router_bias_name)?.ok_or_else(|| {
                            ExtRuntimeError::EntryNotFound(router_bias_name.clone())
                        })?,
                    )
                }
                RouterScoring::SigmoidWithBiasTopK => read_host_f32_opt(reader, &router_bias_name)?,
                RouterScoring::BiasedTopKSoftmax => {
                    if policy.strict_host_tensors {
                        check_host_tensor_meta(reader, &router_bias_name, &[dims.num_experts])?;
                    }
                    Some(
                        read_host_f32_opt(reader, &router_bias_name)?.ok_or_else(|| {
                            ExtRuntimeError::EntryNotFound(router_bias_name.clone())
                        })?,
                    )
                }
                RouterScoring::SoftmaxTopK => None,
                RouterScoring::Gemma4SoftmaxTopK => unreachable!(),
            };
            MoeRouter::with_scoring(
                &router_name,
                read_host_f32(reader, &router_name)?,
                router_bias,
                dims,
                meta.routed_scaling_factor,
                meta.norm_topk_prob,
                policy.scoring,
            )?
        };

        let bias_names = ["gate_up", "down"].map(|p| format!("{prefix}_moe_{p}_bias"));
        let has_bias = matches!(policy.activation, MoeActivation::ClampedGlu);
        let bias = if has_bias {
            Some(ExpertBias::read(reader, &bias_names, dims)?)
        } else {
            None
        };

        let groups = || meta.up_bank.groups.iter().chain(&meta.down_bank.groups);
        let mut used: BTreeSet<&str> = groups()
            .flat_map(|g| {
                g.weg_entries
                    .iter()
                    .flatten()
                    .chain([
                        &g.template_n40,
                        &g.prm_entry,
                        &g.out_scales_entry,
                        &g.max_w_l2_entry,
                    ])
                    .chain(g.chains.iter().map(|c| &c.template_n40))
            })
            .chain([&meta_name, &router_name])
            .map(String::as_str)
            .collect();
        if matches!(
            policy.scoring,
            RouterScoring::SigmoidWithBiasTopK | RouterScoring::BiasedTopKSoftmax
        ) {
            used.insert(router_bias_name.as_str());
        }
        if policy.scoring == RouterScoring::Gemma4SoftmaxTopK {
            used.insert(router_scale_name.as_str());
            used.insert(per_expert_scale_name.as_str());
        }
        if has_bias {
            used.extend(bias_names.iter().map(String::as_str));
        }
        let moe_prefix = format!("{prefix}_moe_");
        if let Some(entry) = reader
            .manifest()
            .entries
            .iter()
            .find(|e| e.name.starts_with(&moe_prefix) && !used.contains(e.name.as_str()))
        {
            return Err(unused_entry(&entry.name));
        }
        used_entries.extend(
            used.into_iter()
                .filter_map(|name| reader.manifest().find_entry(name).map(|e| e.name.as_str())),
        );

        let (h, si) = (dims.hidden, dims.shared_inter);
        let fused = format!("{prefix}_shared_gate_up_proj");
        let gate = format!("{prefix}_shared_gate_proj");
        let up = format!("{prefix}_shared_up_proj");
        let down = format!("{prefix}_shared_down_proj");
        match policy.activation {
            MoeActivation::SwiGlu if si > 0 => {
                if has_proj_entry(reader, &fused) {
                    used_entries.extend(validate_proj_entry(reader, &fused, h, 2 * si)?);
                } else {
                    used_entries.extend(validate_proj_entry(reader, &gate, h, si)?);
                    used_entries.extend(validate_proj_entry(reader, &up, h, si)?);
                }
                used_entries.extend(validate_proj_entry(reader, &down, si, h)?);
            }
            MoeActivation::Relu2 if si > 0 => {
                if let Some(unused) = [&fused, &gate]
                    .into_iter()
                    .find(|n| has_proj_entry(reader, n))
                {
                    return Err(unused_entry(unused));
                }
                used_entries.extend(validate_proj_entry(reader, &up, h, si)?);
                used_entries.extend(validate_proj_entry(reader, &down, si, h)?);
            }
            _ => {
                if let Some(unused) = [&fused, &gate, &up, &down]
                    .into_iter()
                    .find(|n| has_proj_entry(reader, n))
                {
                    return Err(unused_entry(unused));
                }
            }
        }
        let smooth = format!("{prefix}_shared_down_in_smooth_inv");
        let shared_down_smooth_inv = if reader.manifest().find_entry(&smooth).is_some() {
            if si == 0 {
                return Err(unused_entry(&smooth));
            }
            if policy.strict_host_tensors {
                check_host_tensor_meta(reader, &smooth, &[si])?;
            }
            let s = read_host_f32(reader, &smooth)?;
            validate_length(&smooth, "element", s.len(), si)?;
            if let Some(entry) = reader.manifest().find_entry(&smooth) {
                used_entries.insert(entry.name.as_str());
            }
            Some(s)
        } else {
            None
        };
        let shared_gate_name = format!("{prefix}_shared_expert_gate");
        let shared_gate = if policy.allow_shared_gate {
            let data = read_host_f32_opt(reader, &shared_gate_name)?;
            if let Some(ref g) = data {
                if si == 0 {
                    return Err(unused_entry(&shared_gate_name));
                }
                validate_length(&shared_gate_name, "element", g.len(), h)?;
                if let Some(entry) = reader.manifest().find_entry(&shared_gate_name) {
                    used_entries.insert(entry.name.as_str());
                }
            }
            data
        } else {
            None
        };

        let inputs = |bank: &MoeBankMeta, len: usize| {
            let padded = policy.activation.padded(len);
            if bank.k == padded { padded } else { len }
        };
        let (up_k, down_k) = (
            inputs(&meta.up_bank, h),
            inputs(&meta.down_bank, dims.inter),
        );
        let up = BankPlan::read_inner(
            reader,
            &format!("{meta_name} up_bank"),
            meta.up_bank,
            (up_k, policy.activation.up_width(dims.inter)),
            dims.num_experts,
            true,
            policy.strict_host_tensors,
        )?;
        let down = BankPlan::read_inner(
            reader,
            &format!("{meta_name} down_bank"),
            meta.down_bank,
            (down_k, h),
            dims.num_experts,
            false,
            policy.strict_host_tensors,
        )?;
        Ok(Self {
            prefix,
            dims,
            router,
            activation: policy.activation,
            bias,
            shared_down_smooth_inv,
            shared_gate,
            up,
            down,
        })
    }

    /// Whether `suffix` of `layer_{l:02}_{suffix}` can belong to a MoE layer. [`Self::read`] checks
    /// the `moe_` entries against the names the metadata lists.
    pub(crate) fn reads_entry(suffix: &str) -> bool {
        matches!(
            suffix,
            "shared_gate_up_proj"
                | "shared_gate_proj"
                | "shared_up_proj"
                | "shared_down_proj"
                | "shared_down_in_smooth_inv"
        ) || suffix.starts_with("moe_")
    }

    /// `(routed_scaling_factor, norm_topk_prob)` of the router.
    pub(crate) fn routing(&self) -> (f32, bool) {
        (
            self.router.routed_scaling_factor,
            self.router.norm_topk_prob,
        )
    }

    /// Largest `(input, output)` transfer of any expert, row batch or chain dispatch.
    pub(crate) fn max_io_bytes(&self) -> (usize, usize) {
        let groups = || self.up.groups.iter().chain(&self.down.groups);
        let max_in = groups()
            .flat_map(|g| {
                std::iter::once(g.tmpl.in_bytes)
                    .chain(g.batched.iter().flatten().map(|t| t.in_bytes))
                    .chain(g.chains.iter().map(|c| c.total_in_bytes))
            })
            .max()
            .unwrap_or(0);
        let max_out = groups()
            .flat_map(|g| {
                std::iter::once(g.tmpl.out_bytes)
                    .chain(g.batched.iter().flatten().map(|t| t.out_bytes))
                    .chain(g.chains.iter().map(|c| c.total_out_bytes))
            })
            .max()
            .unwrap_or(0);
        (max_in, max_out)
    }
}

/// Chain template entry names listed in `layer_*_moe_meta.json` that must not be read when
/// `NPU40_MOE_CHAIN=0`. Returns an empty set when chains are enabled.
pub(crate) fn disabled_chain_entries(reader: &N40PackArchive) -> BTreeSet<String> {
    if moe_chain_enabled() {
        return BTreeSet::new();
    }
    #[derive(Deserialize)]
    struct ChainEntryGroup {
        #[serde(default)]
        chains: Vec<MoeChainMeta>,
    }
    #[derive(Deserialize)]
    struct ChainEntryBank {
        groups: Vec<ChainEntryGroup>,
    }
    #[derive(Deserialize)]
    struct ChainEntryMeta {
        up_bank: ChainEntryBank,
        down_bank: ChainEntryBank,
    }
    let mut skipped = BTreeSet::new();
    for entry in &reader.manifest().entries {
        if !(entry.name.starts_with("layer_") && entry.name.ends_with("_moe_meta.json")) {
            continue;
        }
        let Ok(raw) = reader.read_entry(&entry.name) else {
            continue;
        };
        let Ok(meta) = serde_json::from_slice::<ChainEntryMeta>(&raw) else {
            continue;
        };
        for group in meta.up_bank.groups.iter().chain(&meta.down_bank.groups) {
            for chain in &group.chains {
                skipped.insert(chain.template_n40.clone());
            }
        }
    }
    skipped
}

/// Expand `(base_max_in, base_max_out)` for any MoE chain templates declared in
/// `layer_*_moe_meta.json`. Packs without `"chains"`, or runs with `NPU40_MOE_CHAIN=0`, keep
/// `(base_max_in, base_max_out)` unchanged.
pub(crate) fn pack_moe_chain_arena_requirements(
    reader: &N40PackArchive,
    base_max_in: usize,
    base_max_out: usize,
) -> Result<(usize, usize)> {
    if !moe_chain_enabled() {
        return Ok((base_max_in, base_max_out));
    }
    #[derive(Deserialize)]
    struct ChainArenaGroup {
        bits: u8,
        #[serde(default)]
        chains: Vec<MoeChainMeta>,
    }
    #[derive(Deserialize)]
    struct ChainArenaBank {
        k: usize,
        n: usize,
        groups: Vec<ChainArenaGroup>,
    }
    #[derive(Deserialize)]
    struct ChainArenaMeta {
        up_bank: ChainArenaBank,
        down_bank: ChainArenaBank,
    }

    let a16_scale = if reader.has_required_feature(FEATURE_A16_S8S8_V1) {
        2
    } else {
        1
    };
    let mut max_in = base_max_in;
    let mut max_out = base_max_out;
    for entry in &reader.manifest().entries {
        if !(entry.name.starts_with("layer_") && entry.name.ends_with("_moe_meta.json")) {
            continue;
        }
        let Ok(raw) = reader.read_entry(&entry.name) else {
            continue;
        };
        let Ok(meta) = serde_json::from_slice::<ChainArenaMeta>(&raw) else {
            continue;
        };
        for (bank, shared_input) in [(&meta.up_bank, true), (&meta.down_bank, false)] {
            for group in &bank.groups {
                let max_n = group.chains.iter().map(|c| c.experts).max().unwrap_or(0);
                if max_n < 2 {
                    continue;
                }
                let w6_scale = if group.bits == 6 { 2 } else { 1 };
                let in_elems = if a16_scale == 2 {
                    align_up_64(bank.k)
                } else {
                    bank.k
                };
                let out_elems = if a16_scale == 2 {
                    align_up_64(bank.n)
                } else {
                    bank.n
                };
                let in_one = checked_arena_bytes(in_elems, a16_scale * w6_scale, &entry.name)?;
                let out_one = checked_arena_bytes(out_elems, a16_scale, &entry.name)?;
                let in_total = if shared_input {
                    in_one
                } else {
                    checked_dimension(max_n.checked_mul(align_up_64(in_one)), &entry.name)?
                };
                let out_total =
                    checked_dimension(max_n.checked_mul(align_up_64(out_one)), &entry.name)?;
                max_in = max_in.max(in_total);
                max_out = max_out.max(out_total);
            }
        }
    }
    Ok((max_in, max_out))
}

// ============================================================================
// Expert DDR budget planner
// ============================================================================

/// Per-layer fixed vs streamed placement for every expert `0..num_experts`.
#[derive(Debug, Clone)]
pub(crate) struct LayerExpertPlacement {
    fixed: Vec<bool>,
}

impl LayerExpertPlacement {
    pub(crate) fn is_fixed(&self, expert_id: usize) -> bool {
        self.fixed.get(expert_id).copied().unwrap_or(true)
    }

    #[cfg(test)]
    pub(crate) fn all_streamed(num_experts: usize) -> Self {
        Self {
            fixed: vec![false; num_experts],
        }
    }
}

/// Global DDR placement plan across all MoE layers under `--expert-budget-mib`.
#[derive(Debug, Clone)]
pub(crate) struct ExpertBudgetPlan {
    layers: Vec<LayerExpertPlacement>,
    pool_slots: usize,
    slot_geom: ExpertSlotGeometry,
}

impl ExpertBudgetPlan {
    pub(crate) fn plan(plans: &[&MoeLayerPlan], budget_mib: u64) -> Result<Self> {
        if budget_mib == 0 {
            return Err(invalid("expert-budget-mib must be > 0".into()));
        }
        let budget_bytes = budget_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| invalid("expert-budget-mib overflows u64 bytes".into()))?;
        Self::plan_bytes(plans, budget_bytes)
    }

    pub(crate) fn plan_bytes(plans: &[&MoeLayerPlan], budget_bytes: u64) -> Result<Self> {
        if budget_bytes == 0 {
            return Err(invalid("expert budget bytes must be > 0".into()));
        }
        if plans.is_empty() {
            return Ok(Self {
                layers: Vec::new(),
                pool_slots: 0,
                slot_geom: ExpertSlotGeometry::default(),
            });
        }

        // A group whose slab would not fit in one bank cannot be fixed as a whole: `None`, use the pool.
        let total_all_fixed = plans
            .iter()
            .flat_map(|plan| plan.up.groups.iter().chain(&plan.down.groups))
            .try_fold(0u64, |total, g| {
                total.checked_add(group_fixed_ddr(g, g.meta.expert_ids.len()).ok()?)
            });
        if total_all_fixed.is_some_and(|total| total <= budget_bytes) {
            return Ok(Self {
                layers: plans
                    .iter()
                    .map(|p| LayerExpertPlacement {
                        fixed: vec![true; p.dims.num_experts],
                    })
                    .collect(),
                pool_slots: 0,
                slot_geom: ExpertSlotGeometry::default(),
            });
        }

        let slot_geom = geom_for_streamed(plans, None);
        let one_slot_ddr = slot_geom.pool_ddr_bytes(1)?;
        if one_slot_ddr == 0 {
            return Err(invalid(
                "MoE pack has zero-byte expert slot geometry".into(),
            ));
        }

        let max_top_k = plans.iter().map(|p| p.dims.top_k).max().unwrap_or(1).max(1);
        let min_pool_ddr = slot_geom.pool_ddr_bytes(max_top_k)?;
        if budget_bytes < min_pool_ddr {
            return Err(invalid(format!(
                "expert budget ({budget_bytes} B) cannot hold the minimum {max_top_k} streaming slot(s) ({min_pool_ddr} B)"
            )));
        }

        // When all experts do not fit in the budget, nothing is fixed; the entire budget becomes
        // pool slots (capped at the total number of experts across all MoE layers).
        let placements: Vec<LayerExpertPlacement> = plans
            .iter()
            .map(|p| LayerExpertPlacement {
                fixed: vec![false; p.dims.num_experts],
            })
            .collect();
        let total_experts: usize = plans.iter().map(|p| p.dims.num_experts).sum();
        let mut lo = max_top_k;
        let mut hi = total_experts.max(max_top_k);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if slot_geom
                .pool_ddr_bytes(mid)
                .is_ok_and(|bytes| bytes <= budget_bytes)
            {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let pool_slots = lo;

        Ok(Self {
            layers: placements,
            pool_slots,
            slot_geom,
        })
    }

    pub(crate) fn layer(&self, idx: usize) -> &LayerExpertPlacement {
        &self.layers[idx]
    }

    pub(crate) fn pool_slots(&self) -> usize {
        self.pool_slots
    }

    pub(crate) fn slot_geom(&self) -> ExpertSlotGeometry {
        self.slot_geom
    }

    /// Fixed load-time prefill order across all MoE layers: expert 0 of every layer, then
    /// expert 1 of every layer, and so on until `pool_slots` slots are filled.
    pub(crate) fn prefill_order(&self) -> Vec<(usize, usize)> {
        if self.pool_slots == 0 {
            return Vec::new();
        }
        let max_experts = self.layers.iter().map(|l| l.fixed.len()).max().unwrap_or(0);
        let mut order = Vec::with_capacity(self.pool_slots);
        for eid in 0..max_experts {
            for (layer_idx, placement) in self.layers.iter().enumerate() {
                if eid < placement.fixed.len() && !placement.is_fixed(eid) {
                    order.push((layer_idx, eid));
                    if order.len() == self.pool_slots {
                        return order;
                    }
                }
            }
        }
        order
    }
}

fn group_fixed_ddr(group: &GroupPlan, fixed_count: usize) -> Result<u64> {
    if fixed_count == 0 {
        return Ok(0);
    }
    let c = fixed_count as u64;
    let mut total = 0u64;
    for (b, entry) in group.meta.weg_entries.iter().enumerate() {
        if entry.is_some() {
            let stride = align_up_64(group.meta.weg_per_expert_bytes[b]) as u64;
            let raw = stride
                .checked_mul(c)
                .ok_or_else(|| invalid("MoE fixed slab size overflow".into()))?;
            total = total
                .checked_add(BankAllocator::aligned_span(raw)?)
                .ok_or_else(|| invalid("MoE fixed DDR total overflow".into()))?;
        }
    }
    let prm_stride = align_up_64(group.meta.prm_per_expert_bytes) as u64;
    let prm_raw = prm_stride
        .checked_mul(c)
        .ok_or_else(|| invalid("MoE fixed PRM slab size overflow".into()))?;
    total = total
        .checked_add(BankAllocator::aligned_span(prm_raw)?)
        .ok_or_else(|| invalid("MoE fixed DDR total overflow".into()))?;
    Ok(total)
}

pub(crate) fn geom_for_streamed(
    plans: &[&MoeLayerPlan],
    placements: Option<&[LayerExpertPlacement]>,
) -> ExpertSlotGeometry {
    let mut geom = ExpertSlotGeometry::default();
    for (li, plan) in plans.iter().enumerate() {
        for eid in 0..plan.dims.num_experts {
            if placements.is_some_and(|p| p[li].is_fixed(eid)) {
                continue;
            }
            let (ug, _) = plan.up.expert_map[eid];
            let umeta = &plan.up.groups[ug].meta;
            for (b, entry) in umeta.weg_entries.iter().enumerate() {
                if entry.is_some() {
                    let s = align_up_64(umeta.weg_per_expert_bytes[b]) as u64;
                    geom.up_weg_strides[b] = geom.up_weg_strides[b].max(s);
                }
            }
            geom.up_prm_stride = geom
                .up_prm_stride
                .max(align_up_64(umeta.prm_per_expert_bytes) as u64);

            let (dg, _) = plan.down.expert_map[eid];
            let dmeta = &plan.down.groups[dg].meta;
            for (b, entry) in dmeta.weg_entries.iter().enumerate() {
                if entry.is_some() {
                    let s = align_up_64(dmeta.weg_per_expert_bytes[b]) as u64;
                    geom.down_weg_strides[b] = geom.down_weg_strides[b].max(s);
                }
            }
            geom.down_prm_stride = geom
                .down_prm_stride
                .max(align_up_64(dmeta.prm_per_expert_bytes) as u64);
        }
    }
    geom
}

// ============================================================================
// Loaded experts
// ============================================================================

/// Device placement of one group.
struct ExpertSlabs {
    weg: [Option<DdrAllocation>; MOE_DDR_BANKS],
    weg_strides: [u64; MOE_DDR_BANKS],
    prm: Option<DdrAllocation>,
    prm_stride: u64,
    inst: Option<DdrAllocation>,
}

impl ExpertSlabs {
    /// Weight address of `slot` in every bank the group uses.
    fn weg_addrs(&self, slot: usize) -> [Option<u64>; MOE_DDR_BANKS] {
        std::array::from_fn(|b| {
            self.weg[b]
                .as_ref()
                .map(|s| s.phy_addr() + slot as u64 * self.weg_strides[b])
        })
    }

    fn prm_addr(&self, slot: usize) -> u64 {
        self.prm.as_ref().expect("fixed prm slab").phy_addr() + slot as u64 * self.prm_stride
    }

    /// Address of the group's instruction slot (`0` without one).
    fn inst_addr(&self) -> u64 {
        self.inst.as_ref().map_or(0, DdrAllocation::phy_addr)
    }

    fn redirects(
        &self,
        tmpl: &ExpertTemplate,
        slot: usize,
        inst_base: u64,
        (in_phy, out_phy): (u64, u64),
    ) -> Vec<(u64, u64)> {
        tmpl.redirects(
            in_phy,
            out_phy,
            &self.weg_addrs(slot),
            self.prm_addr(slot),
            inst_base,
        )
    }

    fn chain_redirects(
        &self,
        tmpl: &ChainTemplate,
        slots: &[usize],
        inst_base: u64,
        (in_phy, out_phy): (u64, u64),
    ) -> Vec<(u64, u64)> {
        let weg_slots: Vec<[Option<u64>; MOE_DDR_BANKS]> =
            slots.iter().map(|&s| self.weg_addrs(s)).collect();
        let prm_slots: Vec<u64> = slots.iter().map(|&s| self.prm_addr(s)).collect();
        tmpl.redirects(in_phy, out_phy, &weg_slots, &prm_slots, inst_base)
    }
}

fn relocate_blob(
    raw: &mut [u8],
    reloc: &Option<RelocGroup>,
    redirects: &[(u64, u64)],
) -> Result<()> {
    if let Some(group) = reloc {
        const NO_WINDOWS: [Option<BankWindow>; NPU40_MAX_DDR_BANKS] = [None; NPU40_MAX_DDR_BANKS];
        apply_reloc_redirected(raw, group, &NO_WINDOWS, redirects)?;
    }
    Ok(())
}

/// Byte positions that can change with the expert and their final values in each slab row.
#[derive(Default)]
struct ProgramEdits {
    offsets: Vec<usize>,
    values: Vec<u8>,
}

impl ProgramEdits {
    fn add_slot_sites(
        &mut self,
        weg: &[Option<u64>; MOE_DDR_BANKS],
        prm: u64,
        group: &Option<RelocGroup>,
        blob_at: usize,
    ) {
        for patch in group.iter().flat_map(|g| &g.patches) {
            // Relocation edits the low four bytes of each listed word.
            let base = patch.base_addr;
            if base == prm || weg.contains(&Some(base)) {
                for &word in patch.offset_lists.iter().flatten() {
                    let at = blob_at + word as usize * 8;
                    self.offsets.extend(at..at + 4);
                }
            }
        }
    }

    fn add_sites(&mut self, tmpl: &ExpertTemplate, group: &Option<RelocGroup>, blob_at: usize) {
        self.add_slot_sites(&tmpl.weg_compiled, tmpl.prm_compiled, group, blob_at);
    }

    /// Add the words that name one of the program's own instruction streams.
    fn add_own_sites(&mut self, tmpl: &ExpertTemplate, group: &Option<RelocGroup>, blob_at: usize) {
        for patch in group.iter().flat_map(|g| &g.patches) {
            let own = |b: &TemplateInstBlob| b.compiled_addr == patch.base_addr;
            if tmpl.inst_blobs.iter().any(own) {
                for &word in patch.offset_lists.iter().flatten() {
                    let at = blob_at + word as usize * 8;
                    self.offsets.extend(at..at + 4);
                }
            }
        }
    }

    fn reserve(&mut self, experts: usize) {
        self.offsets.sort_unstable();
        self.offsets.dedup();
        self.values.reserve_exact(self.offsets.len() * experts);
    }

    fn record(&mut self, relocated: &[u8]) {
        self.values
            .extend(self.offsets.iter().map(|&i| relocated[i]));
    }

    fn discard_constant_bytes(&mut self) {
        let width = self.offsets.len();
        if width == 0 {
            return;
        }
        // Keep the same positions in every row so switching experts restores bytes whose new
        // value equals the initial image as well as writing the new expert's changes.
        let columns: Vec<usize> = (0..width)
            .filter(|&i| {
                let first = self.values[i];
                self.values[i..].iter().step_by(width).any(|&b| b != first)
            })
            .collect();
        let mut to = 0;
        for row in (0..self.values.len()).step_by(width) {
            for &column in &columns {
                self.values[to] = self.values[row + column];
                to += 1;
            }
        }
        self.values.truncate(to);
        let width = columns.len();
        for (to, from) in columns.into_iter().enumerate() {
            self.offsets[to] = self.offsets[from];
        }
        self.offsets.truncate(width);
    }

    fn apply(&self, expert: usize, image: &mut [u8]) {
        let width = self.offsets.len();
        let values = &self.values[expert * width..][..width];
        for (&at, &value) in self.offsets.iter().zip(values) {
            image[at] = value;
        }
    }
}

/// One host image per group. The pinned DDR payload includes any internal alignment gaps;
/// the bootstraps are separate because other projections also use IMEM between expert calls.
struct CachedExpertProgram {
    lanes: ExpertLanes,
    inst: Option<PinnedHostBuffer>,
    inst_edits: ProgramEdits,
    boots: Vec<(usize, Vec<u8>)>,
    boot_edits: Vec<ProgramEdits>,
}

impl CachedExpertProgram {
    #[allow(clippy::too_many_arguments)]
    fn load(
        tmpl: &ExpertTemplate,
        slabs: &ExpertSlabs,
        inst_slot: Option<&DdrAllocation>,
        slots: usize,
        io: &SharedIoArena,
        dev: &Arc<dyn Npu40Device>,
        alloc: &mut BankAllocator,
        lanes: ExpertLanes,
    ) -> Result<Option<Self>> {
        const MAX_IMAGE_BYTES: usize = 1024 * 1024;
        let inst_len = tmpl
            .inst_blobs
            .iter()
            .rfind(|b| !b.raw.is_empty())
            .map_or(0, |b| b.slot_offset as usize + b.raw.len());
        let boot_len = tmpl.boot_blobs.iter().map(|b| b.raw.len()).sum::<usize>();
        if inst_len > io.expert_slot_dma_limit() || inst_len + boot_len > MAX_IMAGE_BYTES {
            return Ok(None);
        }
        let (inst_edits, boot_edits) = Self::sites(tmpl, false, lanes);
        let sites = Self::site_capacity(&inst_edits, &boot_edits);
        // Include the working images, pin alignment, and the column indices used during
        // compaction. Packs with larger programs can keep using the blob uploader.
        let bytes = sites
            .checked_mul(slots + 2 * size_of::<usize>())
            .and_then(|size| size.checked_add(2 * (inst_len + boot_len) + 4096));
        if !bytes.is_some_and(|bytes| alloc.reserve_expert_program(bytes)) {
            return Ok(None);
        }
        let keep = alloc.keep_switch();
        let inst = if let Some(slot) = inst_slot {
            let addr = expert_slot_addr(slot, 0, inst_len)?;
            let mut pin = PinnedHostBuffer::new_split_or_retain(
                dev.clone(),
                inst_len,
                DmaDirection::ToDevice,
                1,
            )
            .map_err(|boxed| boxed.1)?
            .with_keep_switch(keep.clone());
            // Blob-by-blob writes left the gaps untouched. Read them once so a combined DMA
            // preserves any device padding bytes.
            let payload_bytes: usize = tmpl.inst_blobs.iter().map(|b| b.raw.len()).sum();
            if payload_bytes < inst_len {
                guard_staged_dma(&keep, || {
                    dev.dma_read(addr, pin.as_mut_slice()).map_err(|e| {
                        e.with_context(format!("{}: reading DDR slot padding", tmpl.name))
                    })
                })?;
            }
            Some(pin)
        } else {
            None
        };

        let boots = tmpl
            .boot_blobs
            .iter()
            .map(|b| (b.core_seq, b.raw.clone()))
            .collect();
        let mut program = Self {
            lanes,
            inst,
            inst_edits,
            boots,
            boot_edits,
        };
        let bases = vec![inst_slot.map_or(0, DdrAllocation::phy_addr); slots];
        program.record(tmpl, slabs, &bases, io.phys())?;
        Ok(Some(program))
    }

    /// The bytes of the program and of each bootstrap that differ between experts. `own_address`
    /// adds those that name the program's own address.
    fn sites(
        tmpl: &ExpertTemplate,
        own_address: bool,
        lanes: ExpertLanes,
    ) -> (ProgramEdits, Vec<ProgramEdits>) {
        let add = |edits: &mut ProgramEdits, reloc: &Option<RelocGroup>, at: usize| {
            edits.add_sites(tmpl, reloc, at);
            if lanes.enabled() {
                edits.add_slot_sites(
                    &[Some(tmpl.in_compiled); MOE_DDR_BANKS],
                    tmpl.out_compiled,
                    reloc,
                    at,
                );
            }
            if own_address {
                edits.add_own_sites(tmpl, reloc, at);
            }
        };
        let mut inst = ProgramEdits::default();
        for blob in &tmpl.inst_blobs {
            add(&mut inst, &blob.reloc, blob.slot_offset as usize);
        }
        let boots = tmpl
            .boot_blobs
            .iter()
            .map(|blob| {
                let mut edits = ProgramEdits::default();
                add(&mut edits, &blob.reloc, 0);
                edits
            })
            .collect();
        (inst, boots)
    }

    fn site_capacity(inst: &ProgramEdits, boots: &[ProgramEdits]) -> usize {
        let boots: usize = boots.iter().map(|e| e.offsets.capacity()).sum();
        inst.offsets.capacity() + boots
    }

    /// Move the program of expert slot `i` to `bases[i]`. Returns `false`, with nothing changed,
    /// if the rows for that exceed the host memory for programs.
    fn move_to(
        &mut self,
        tmpl: &ExpertTemplate,
        slabs: &ExpertSlabs,
        bases: &[u64],
        io_phy: (u64, u64),
        alloc: &mut BankAllocator,
    ) -> Result<bool> {
        let (inst_edits, boot_edits) = Self::sites(tmpl, true, self.lanes);
        let Some(bytes) = Self::site_capacity(&inst_edits, &boot_edits)
            .checked_mul(bases.len() + 2 * size_of::<usize>())
            .filter(|&bytes| bytes <= alloc.expert_program_bytes_left())
        else {
            return Ok(false);
        };
        let original_inst = self.inst.as_ref().map(|pin| pin.as_slice().to_vec());
        let original_boots = self.boots.clone();
        let original_inst_edits = std::mem::replace(&mut self.inst_edits, inst_edits);
        let original_boot_edits = std::mem::replace(&mut self.boot_edits, boot_edits);
        if let Err(err) = self.record(tmpl, slabs, bases, io_phy) {
            if let Some((pin, original)) = self.inst.as_mut().zip(original_inst) {
                pin.as_mut_slice().copy_from_slice(&original);
            }
            self.boots = original_boots;
            self.inst_edits = original_inst_edits;
            self.boot_edits = original_boot_edits;
            return Err(err);
        }
        alloc.reserve_expert_program(bytes);
        Ok(true)
    }

    /// Fill the edit tables, one row per expert slot, with slot `i`'s instructions at `bases[i]`,
    /// and compare every row with full relocation.
    fn record(
        &mut self,
        tmpl: &ExpertTemplate,
        slabs: &ExpertSlabs,
        bases: &[u64],
        io_phy: (u64, u64),
    ) -> Result<()> {
        self.inst_edits.reserve(bases.len());
        for edits in &mut self.boot_edits {
            edits.reserve(bases.len());
        }
        // Start both images with the same DDR padding. Full relocation overwrites the blobs.
        let mut scratch = self
            .inst
            .as_ref()
            .map_or_else(Vec::new, |pin| pin.as_slice().to_vec());
        let mut scratch_boots: Vec<_> = self.boots.iter().map(|(_, b)| b.clone()).collect();
        for (slot, &base) in bases.iter().enumerate() {
            let redirects = slabs.redirects(tmpl, slot, base, self.lanes.phys(io_phy, slot));
            tmpl.relocate_instructions(&mut scratch, &redirects)?;
            if slot == 0
                && let Some(pin) = &mut self.inst
            {
                pin.as_mut_slice().copy_from_slice(&scratch);
            }
            self.inst_edits.record(&scratch);
            for (((b, (_, boot)), bytes), edits) in tmpl
                .boot_blobs
                .iter()
                .zip(&mut self.boots)
                .zip(&mut scratch_boots)
                .zip(&mut self.boot_edits)
            {
                if slot != 0 && edits.offsets.is_empty() {
                    continue;
                }
                bytes.copy_from_slice(&b.raw);
                relocate_blob(bytes, &b.reloc, &redirects)?;
                if slot == 0 {
                    boot.copy_from_slice(bytes);
                }
                edits.record(bytes);
            }
        }
        self.inst_edits.discard_constant_bytes();
        for edits in &mut self.boot_edits {
            edits.discard_constant_bytes();
        }
        #[cfg(test)]
        tests::omit_slot_edit_if_requested(&mut self.inst_edits);
        self.verify(tmpl, slabs, bases, io_phy, &mut scratch, &mut scratch_boots)
    }

    /// Replay the compacted rows against freshly relocated copies, using one scratch image.
    fn verify(
        &mut self,
        tmpl: &ExpertTemplate,
        slabs: &ExpertSlabs,
        bases: &[u64],
        io_phy: (u64, u64),
        expected_inst: &mut [u8],
        expected_boots: &mut [Vec<u8>],
    ) -> Result<()> {
        for (slot, &inst_base) in bases.iter().enumerate() {
            self.stage(slot);
            let placed = self.lanes.phys(io_phy, slot);
            let redirects = slabs.redirects(tmpl, slot, inst_base, placed);
            if self.lanes.enabled() {
                tmpl.prove_input_reuse(&redirects, placed.1)
                    .map_err(|reason| invalid(format!("{}: slot {slot}: {reason}", tmpl.name)))?;
            }
            tmpl.relocate_instructions(expected_inst, &redirects)?;
            if self
                .inst
                .as_ref()
                .is_some_and(|pin| pin.as_slice() != expected_inst)
            {
                return Err(invalid(format!(
                    "{}: cached instruction image differs from full relocation for expert slot {slot} at 0x{inst_base:010x}",
                    tmpl.name
                )));
            }
            for ((blob, (core, boot)), expected) in tmpl
                .boot_blobs
                .iter()
                .zip(&self.boots)
                .zip(expected_boots.iter_mut())
            {
                expected.copy_from_slice(&blob.raw);
                relocate_blob(expected, &blob.reloc, &redirects)?;
                if boot != expected {
                    return Err(invalid(format!(
                        "{}: cached bootstrap for core {core} differs from full relocation for expert slot {slot} at 0x{inst_base:010x}",
                        tmpl.name
                    )));
                }
            }
        }
        self.stage(0);
        Ok(())
    }

    fn stage(&mut self, expert: usize) {
        if let Some(pin) = &mut self.inst {
            self.inst_edits.apply(expert, pin.as_mut_slice());
        }
        self.stage_boots(expert);
    }

    /// The bootstraps alone, for a program that is in card memory already.
    fn stage_boots(&mut self, expert: usize) {
        for ((_, boot), edits) in self.boots.iter_mut().zip(&self.boot_edits) {
            edits.apply(expert, boot);
        }
    }
}

/// One cached host image per chain template: each chain slot `j` holds its own disjoint byte
/// edit table indexed by the group's expert slab slot `0..slots`.
struct CachedChainProgram {
    inst: Option<PinnedHostBuffer>,
    inst_edits: Vec<ProgramEdits>,
    boots: Vec<(usize, Vec<u8>)>,
    boot_edits: Vec<Vec<ProgramEdits>>,
}

impl CachedChainProgram {
    fn load(
        tmpl: &ChainTemplate,
        slabs: &ExpertSlabs,
        chain_inst: Option<&DdrAllocation>,
        slots: usize,
        io: &SharedIoArena,
        dev: &Arc<dyn Npu40Device>,
        alloc: &mut BankAllocator,
    ) -> Result<Option<Self>> {
        const MAX_IMAGE_BYTES: usize = 1024 * 1024;
        let inst_len = tmpl
            .inst_blobs
            .iter()
            .rfind(|b| !b.raw.is_empty())
            .map_or(0, |b| b.slot_offset as usize + b.raw.len());
        let boot_len = tmpl.boot_blobs.iter().map(|b| b.raw.len()).sum::<usize>();
        if inst_len > io.expert_slot_dma_limit() || inst_len + boot_len > MAX_IMAGE_BYTES {
            return Ok(None);
        }
        let n = tmpl.experts;
        let mut inst_edits: Vec<ProgramEdits> = (0..n).map(|_| ProgramEdits::default()).collect();
        let mut boot_edits: Vec<Vec<ProgramEdits>> = (0..n)
            .map(|_| {
                (0..tmpl.boot_blobs.len())
                    .map(|_| ProgramEdits::default())
                    .collect()
            })
            .collect();
        for (((edits, slot_boots), weg), &prm) in inst_edits
            .iter_mut()
            .zip(&mut boot_edits)
            .zip(&tmpl.weg_compiled)
            .zip(&tmpl.prm_compiled)
        {
            for blob in &tmpl.inst_blobs {
                edits.add_slot_sites(weg, prm, &blob.reloc, blob.slot_offset as usize);
            }
            for (b_edits, blob) in slot_boots.iter_mut().zip(&tmpl.boot_blobs) {
                b_edits.add_slot_sites(weg, prm, &blob.reloc, 0);
            }
        }
        let mut seen_inst = BTreeSet::new();
        for edits in &mut inst_edits {
            edits.offsets.sort_unstable();
            edits.offsets.dedup();
            if edits.offsets.iter().any(|&off| !seen_inst.insert(off)) {
                return Ok(None);
            }
        }
        for bi in 0..tmpl.boot_blobs.len() {
            let mut seen_boot = BTreeSet::new();
            for slot_boots in &mut boot_edits {
                let edits = &mut slot_boots[bi];
                edits.offsets.sort_unstable();
                edits.offsets.dedup();
                if edits.offsets.iter().any(|&off| !seen_boot.insert(off)) {
                    return Ok(None);
                }
            }
        }

        let sites: usize = inst_edits
            .iter()
            .map(|e| e.offsets.len())
            .chain(boot_edits.iter().flatten().map(|e| e.offsets.len()))
            .sum();
        let bytes = sites
            .checked_mul(slots + 2 * size_of::<usize>())
            .and_then(|size| size.checked_add(2 * (inst_len + boot_len) + 4096));
        if !bytes.is_some_and(|bytes| alloc.reserve_expert_program(bytes)) {
            return Ok(None);
        }
        for edits in &mut inst_edits {
            edits.values.reserve_exact(edits.offsets.len() * slots);
        }
        for edits in boot_edits.iter_mut().flatten() {
            edits.values.reserve_exact(edits.offsets.len() * slots);
        }

        let keep = alloc.keep_switch();
        let chain_inst_addr = chain_inst.map_or(0, DdrAllocation::phy_addr);
        let mut inst = if let Some(slot_ddr) = chain_inst {
            let addr = expert_slot_addr(slot_ddr, 0, inst_len)?;
            let mut pin = PinnedHostBuffer::new_split_or_retain(
                dev.clone(),
                inst_len,
                DmaDirection::ToDevice,
                1,
            )
            .map_err(|boxed| boxed.1)?
            .with_keep_switch(keep.clone());
            let payload_bytes: usize = tmpl.inst_blobs.iter().map(|b| b.raw.len()).sum();
            if payload_bytes < inst_len {
                guard_staged_dma(&keep, || {
                    dev.dma_read(addr, pin.as_mut_slice()).map_err(|e| {
                        e.with_context(format!("{}: reading DDR chain slot padding", tmpl.name))
                    })
                })?;
            }
            Some(pin)
        } else {
            None
        };

        let mut scratch = inst
            .as_ref()
            .map_or_else(Vec::new, |pin| pin.as_slice().to_vec());
        let mut boots: Vec<_> = tmpl
            .boot_blobs
            .iter()
            .map(|b| (b.core_seq, b.raw.clone()))
            .collect();
        let mut scratch_boots: Vec<_> = boots.iter().map(|(_, b)| b.clone()).collect();
        let io_phy = io.phys();
        let mut same_slots = vec![0usize; n];
        for slot in 0..slots {
            same_slots.fill(slot);
            let redirects = slabs.chain_redirects(tmpl, &same_slots, chain_inst_addr, io_phy);
            tmpl.relocate_instructions(&mut scratch, &redirects)?;
            if slot == 0
                && let Some(pin) = &mut inst
            {
                pin.as_mut_slice().copy_from_slice(&scratch);
            }
            for edits in &mut inst_edits {
                edits.record(&scratch);
            }
            for (bi, ((b, (_, boot)), bytes)) in tmpl
                .boot_blobs
                .iter()
                .zip(&mut boots)
                .zip(&mut scratch_boots)
                .enumerate()
            {
                if slot != 0 && boot_edits.iter().all(|be| be[bi].offsets.is_empty()) {
                    continue;
                }
                bytes.copy_from_slice(&b.raw);
                relocate_blob(bytes, &b.reloc, &redirects)?;
                if slot == 0 {
                    boot.copy_from_slice(bytes);
                }
                for slot_boots in &mut boot_edits {
                    slot_boots[bi].record(bytes);
                }
            }
        }
        for edits in &mut inst_edits {
            edits.discard_constant_bytes();
        }
        for edits in boot_edits.iter_mut().flatten() {
            edits.discard_constant_bytes();
        }
        let mut program = Self {
            inst,
            inst_edits,
            boots,
            boot_edits,
        };
        program.verify(
            tmpl,
            slabs,
            chain_inst_addr,
            slots,
            io_phy,
            &mut scratch,
            &mut scratch_boots,
        )?;
        Ok(Some(program))
    }

    #[allow(clippy::too_many_arguments)]
    fn verify(
        &mut self,
        tmpl: &ChainTemplate,
        slabs: &ExpertSlabs,
        chain_inst_addr: u64,
        slots: usize,
        io_phy: (u64, u64),
        expected_inst: &mut [u8],
        expected_boots: &mut [Vec<u8>],
    ) -> Result<()> {
        let n = tmpl.experts;
        let mut combo = vec![0usize; n];
        for slot in 0..slots {
            for (j, dst) in combo.iter_mut().enumerate() {
                *dst = (slot + j) % slots;
            }
            self.stage(&combo);
            let redirects = slabs.chain_redirects(tmpl, &combo, chain_inst_addr, io_phy);
            tmpl.relocate_instructions(expected_inst, &redirects)?;
            if self
                .inst
                .as_ref()
                .is_some_and(|pin| pin.as_slice() != expected_inst)
            {
                return Err(invalid(format!(
                    "{}: cached chain instruction image differs from full relocation for slots {combo:?}",
                    tmpl.name
                )));
            }
            for ((blob, (core, boot)), expected) in tmpl
                .boot_blobs
                .iter()
                .zip(&self.boots)
                .zip(expected_boots.iter_mut())
            {
                expected.copy_from_slice(&blob.raw);
                relocate_blob(expected, &blob.reloc, &redirects)?;
                if boot != expected {
                    return Err(invalid(format!(
                        "{}: cached chain bootstrap for core {core} differs from full relocation for slots {combo:?}",
                        tmpl.name
                    )));
                }
            }
        }
        combo.fill(0);
        self.stage(&combo);
        Ok(())
    }

    fn stage(&mut self, slots: &[usize]) {
        if let Some(pin) = &mut self.inst {
            let image = pin.as_mut_slice();
            for (&slot, edits) in slots.iter().zip(&self.inst_edits) {
                edits.apply(slot, image);
            }
        }
        for (&slot, slot_boots) in slots.iter().zip(&self.boot_edits) {
            for ((_, boot), edits) in self.boots.iter_mut().zip(slot_boots) {
                edits.apply(slot, boot);
            }
        }
    }
}

struct DeviceChain {
    tmpl: ChainTemplate,
    inst: Option<DdrAllocation>,
    program: Option<CachedChainProgram>,
    slot_read_only: bool,
    resident: Option<Vec<usize>>,
}

/// A group's program for several prompt rows and its own instruction slot in card memory.
struct ExpertBatchSlot {
    inst: Option<DdrAllocation>,
    program: Option<CachedExpertProgram>,
    slot_read_only: bool,
    program_bytes: u64,
    /// The expert whose program the slot and the staged bootstraps hold.
    resident: Option<usize>,
}

impl ExpertBatchSlot {
    fn take_resident(&mut self, io: &SharedIoArena) -> Option<usize> {
        let previous = self.resident.take();
        if previous.is_some() && self.program_bytes != 0 {
            io.counters().expert_program_taken(self.program_bytes);
        }
        previous
    }
}

fn missing_batch_slot(tmpl: &ExpertTemplate) -> ExtRuntimeError {
    invalid(format!(
        "{}: batched expert program slot is not loaded",
        tmpl.name
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResidentProgram {
    Fixed(usize),
    Pool(usize),
}

#[derive(Clone, Copy)]
enum BankKind {
    Up,
    Down,
}

/// Borrowed weight slices per DDR bank and the parameter slice of one streamed expert.
type HostExpertRef<'a> = ([Option<&'a [u8]>; MOE_DDR_BANKS], &'a [u8]);

/// Fallback heap-owned weight and parameter slices for one streamed expert (used only when an
/// archive entry is compressed or non-contiguous in the memory-mapped file).
struct HostBankExpert {
    weg: [Option<Vec<u8>>; MOE_DDR_BANKS],
    prm: Vec<u8>,
}

/// Host-memory backing for streamed experts in one group.
///
/// For standard uncompressed `.n40pack` archives, bytes are sliced directly from the memory-mapped
/// archive without holding a second copy in host RAM.
enum HostExpertBacking {
    None,
    Mmap {
        archive: Arc<N40PackArchive>,
        slots: usize,
        weg_ranges: [Option<(usize, usize)>; MOE_DDR_BANKS],
        weg_per_expert: [usize; MOE_DDR_BANKS],
        prm_range: (usize, usize),
        prm_per_expert: usize,
    },
    Owned(Vec<Option<HostBankExpert>>),
}

struct DeviceExperts {
    slabs: ExpertSlabs,
    program: Option<CachedExpertProgram>,
    slot_read_only: bool,
    /// With grouped transfers, check streamed programs at dispatch, where they get their final
    /// addresses.
    check_pool_stores: bool,
    reusable_inputs: Vec<bool>,
    /// Where the group's programs are in card memory. A frame is filled only after both the upload
    /// and the dispatch have completed successfully.
    frames: ProgramFrames,
    /// Input and output addresses the group's programs are relocated for.
    io_phy: (u64, u64),
    /// Slots of the programs for [`BATCH_WIDTHS`] rows.
    batched: [Option<ExpertBatchSlot>; 2],
    /// The expert slot that reading the prompt row by row would have used last.
    last_prompt_expert: Option<usize>,
    /// Loaded chain templates for this group (input reuse is always disabled for chains).
    chains: Vec<DeviceChain>,
    /// When `Some`, maps original group slot `0..slots` to packed fixed slab index (`Some`) or
    /// streamed (`None`). When `None`, every expert is fixed at its original slot index.
    fixed_map: Option<Vec<Option<usize>>>,
    /// Host backing for streamed experts; `HostExpertBacking::None` when all fixed.
    host_streamed: HostExpertBacking,
}

impl DeviceExperts {
    fn fixed_slot(&self, orig_slot: usize) -> Option<usize> {
        match &self.fixed_map {
            None => Some(orig_slot),
            Some(map) => map.get(orig_slot).copied().flatten(),
        }
    }

    fn take_batch_for_frame(&mut self, frame: usize, io: &SharedIoArena) {
        if let Some(idx) = self.frames.batch_index(frame) {
            self.batched[idx]
                .as_mut()
                .expect("placed batch slot")
                .take_resident(io);
        }
    }
}

#[derive(Default)]
struct InputReuseSummary {
    templates_proven: usize,
    templates_unproven: usize,
    experts_proven: usize,
    experts_unproven: usize,
    first_refusal: Option<String>,
}

impl InputReuseSummary {
    fn prove_group(
        &mut self,
        tmpl: &ExpertTemplate,
        slabs: &ExpertSlabs,
        slots: usize,
        io_phy: (u64, u64),
    ) -> Vec<bool> {
        if let Err(reason) = tmpl.prove_input_reuse(&[], tmpl.out_compiled) {
            self.templates_unproven += 1;
            self.experts_unproven += slots;
            self.first_refusal
                .get_or_insert_with(|| format!("{}: {reason}", tmpl.name));
            return Vec::new();
        }
        self.templates_proven += 1;
        // Relocated values can affect branches, strides, and destinations.
        (0..slots)
            .map(|slot| {
                let redirects = slabs.redirects(tmpl, slot, slabs.inst_addr(), io_phy);
                match tmpl.prove_input_reuse(&redirects, io_phy.1) {
                    Ok(()) => {
                        self.experts_proven += 1;
                        true
                    }
                    Err(reason) => {
                        self.experts_unproven += 1;
                        self.first_refusal.get_or_insert_with(|| {
                            format!("{} expert slot {slot}: {reason}", tmpl.name)
                        });
                        false
                    }
                }
            })
            .collect()
    }
}

struct RelocatedExpertProgram {
    streams: Vec<(u64, Vec<u8>)>,
    boots: Vec<(usize, Vec<u8>)>,
}

impl RelocatedExpertProgram {
    fn new_blobs(
        inst_blobs: &[TemplateInstBlob],
        boot_blobs: &[TemplateBootBlob],
        redirects: &[(u64, u64)],
        resident: bool,
        timer: Option<&PhaseTimer>,
    ) -> Result<Self> {
        let mut program = PhaseTimer::measure(timer, Phase::ExpertSlotCopy, || Self {
            streams: if resident {
                Vec::new()
            } else {
                inst_blobs
                    .iter()
                    .map(|b| (b.slot_offset, b.raw.clone()))
                    .collect()
            },
            boots: boot_blobs
                .iter()
                .map(|b| (b.core_seq, b.raw.clone()))
                .collect(),
        });
        PhaseTimer::measure(timer, Phase::ExpertSlotPatch, || {
            for (b, (_, bytes)) in inst_blobs.iter().zip(&mut program.streams) {
                relocate_blob(bytes, &b.reloc, redirects)?;
            }
            for (b, (_, bytes)) in boot_blobs.iter().zip(&mut program.boots) {
                relocate_blob(bytes, &b.reloc, redirects)?;
            }
            Ok::<_, ExtRuntimeError>(())
        })?;
        Ok(program)
    }

    fn new(
        tmpl: &ExpertTemplate,
        redirects: &[(u64, u64)],
        resident: bool,
        timer: Option<&PhaseTimer>,
    ) -> Result<Self> {
        Self::new_blobs(
            &tmpl.inst_blobs,
            &tmpl.boot_blobs,
            redirects,
            resident,
            timer,
        )
    }

    fn new_chain(
        tmpl: &ChainTemplate,
        redirects: &[(u64, u64)],
        resident: bool,
        timer: Option<&PhaseTimer>,
    ) -> Result<Self> {
        Self::new_blobs(
            &tmpl.inst_blobs,
            &tmpl.boot_blobs,
            redirects,
            resident,
            timer,
        )
    }
}

enum ExpertStore {
    CpuSim(Vec<CpuSimLinear>),
    Device(Box<DeviceExperts>),
}

struct MoeExpertGroup {
    tmpl: ExpertTemplate,
    /// Programs for [`BATCH_WIDTHS`] rows.
    batched: [Option<Box<ExpertTemplate>>; 2],
    shared_input: bool,
    /// Available chain lengths sorted descending (e.g. `[4, 2]`), used by both CpuSim and Device.
    chain_lens: Vec<usize>,
    out_scales: Vec<f32>,
    out_scales_per_expert: usize,
    max_w_l2: Vec<f32>,
    /// When `Some`, records whether each original group slot is fixed (`true`) or streamed (`false`).
    fixed_flags: Option<Vec<bool>>,
    store: ExpertStore,
}

/// Allocate one slab of `slots` items of `per` bytes in `bank`, each at a 64-byte boundary, and
/// upload `bytes` (packed without gaps). Returns the slab and its stride.
fn place_slab(
    dev: &Arc<dyn Npu40Device>,
    alloc: &mut BankAllocator,
    bank: usize,
    slots: usize,
    per: usize,
    bytes: &[u8],
    name: &str,
) -> Result<(DdrAllocation, u64)> {
    let stride = align_up_64(per);
    let total = checked_dimension(slots.checked_mul(stride), "MoE slab")?;
    let slab = alloc.alloc_in_bank(dev, bank, total as u64)?;
    let keep = alloc.keep_switch();
    if stride == per {
        guard_staged_dma(&keep, || {
            upload_ddr_init(dev.as_ref(), slab.phy_addr(), bytes, name)
        })?;
    } else {
        let mut padded = vec![0u8; total];
        for (dst, src) in padded.chunks_exact_mut(stride).zip(bytes.chunks_exact(per)) {
            dst[..per].copy_from_slice(src);
        }
        guard_staged_dma(&keep, || {
            upload_ddr_init(dev.as_ref(), slab.phy_addr(), &padded, name)
        })?;
    }
    Ok((slab, stride as u64))
}

/// One row of an expert on the host.
fn run_cpu_sim_row(
    t: &ExpertTemplate,
    sim: &CpuSimLinear,
    max_w_l2: f32,
    out_scales: &[f32],
    x: &[f32],
    dst: &mut [f32],
) {
    let x = &x[..t.k];
    let dst = &mut dst[..t.n];
    let in_scale = t.in_scale.max(1e-12);
    if t.in_is_16 {
        let mut q = vec![0i32; if t.w6 { 2 * t.k } else { t.k }];
        let dyn_in = if t.w6 {
            quantize_input_dynamic_a16_w6_i32(x, max_w_l2, &mut q)
        } else {
            quantize_input_dynamic_a16_i32(x, max_w_l2, &mut q)
        };
        sim.run_a16_into(&q, out_scales, dyn_in / in_scale, dst);
    } else {
        let mut q = vec![0u8; t.k];
        let dyn_in = (crate::host_simd::amax_f32(x) / 127.0).max(1e-7);
        crate::host_simd::quantize_a8_into(x, 1.0 / dyn_in, &mut q);
        let q: Vec<i8> = q.into_iter().map(|b| b as i8).collect();
        sim.run_i8_into(&q, out_scales, dyn_in / in_scale, dst);
    }
}

impl MoeExpertGroup {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn load(
        reader: &N40PackArchive,
        plan: GroupPlan,
        backend: &PackBackend,
        dev: Option<&Arc<dyn Npu40Device>>,
        alloc: &mut BankAllocator,
        io: Option<&SharedIoArena>,
        input_reuse: Option<&mut InputReuseSummary>,
    ) -> Result<Self> {
        Self::load_with_placement(
            reader,
            None,
            plan,
            backend,
            dev,
            alloc,
            io,
            input_reuse,
            None,
            ExpertLanes::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_with_placement(
        reader: &N40PackArchive,
        archive: Option<&Arc<N40PackArchive>>,
        plan: GroupPlan,
        backend: &PackBackend,
        dev: Option<&Arc<dyn Npu40Device>>,
        alloc: &mut BankAllocator,
        io: Option<&SharedIoArena>,
        input_reuse: Option<&mut InputReuseSummary>,
        placement: Option<&LayerExpertPlacement>,
        lanes: ExpertLanes,
    ) -> Result<Self> {
        let GroupPlan {
            meta,
            tmpl,
            batched,
            shared_input,
            chains,
            out_scales,
            max_w_l2,
        } = plan;
        let slots = meta.expert_ids.len();
        let fixed_flags: Option<Vec<bool>> =
            placement.map(|p| meta.expert_ids.iter().map(|&eid| p.is_fixed(eid)).collect());
        let fixed_count = fixed_flags
            .as_ref()
            .map_or(slots, |flags| flags.iter().filter(|&&f| f).count());
        let all_fixed = fixed_count == slots;
        let chains: Vec<ChainTemplate> = if all_fixed {
            chains
        } else {
            chains
                .into_iter()
                .filter(|c| c.experts <= fixed_count)
                .collect()
        };
        let chain_lens: Vec<usize> = chains.iter().map(|c| c.experts).collect();

        let store = if matches!(backend, PackBackend::CpuSim) {
            let mut weg: [Option<Vec<u8>>; MOE_DDR_BANKS] = [const { None }; MOE_DDR_BANKS];
            for (bytes, entry) in weg.iter_mut().zip(&meta.weg_entries) {
                if let Some(entry) = entry {
                    *bytes = Some(reader.read_entry(entry)?);
                }
            }
            let prm = reader.read_entry(&meta.prm_entry)?;
            let mut experts = Vec::with_capacity(slots);
            let mut one = Vec::with_capacity(meta.weg_per_expert_bytes.iter().sum());
            for (slot, prm) in prm.chunks_exact(meta.prm_per_expert_bytes).enumerate() {
                one.clear();
                for (bytes, per) in weg.iter().zip(meta.weg_per_expert_bytes) {
                    if let Some(bytes) = bytes {
                        one.extend_from_slice(&bytes[slot * per..(slot + 1) * per]);
                    }
                }
                experts.push(CpuSimLinear::from_raw_weg_prm(
                    &one,
                    prm,
                    tmpl.n,
                    tmpl.k,
                    tmpl.out_is_16,
                    tmpl.w6,
                )?);
            }
            ExpertStore::CpuSim(experts)
        } else {
            let dev = dev.ok_or_else(|| invalid("no device".into()))?;
            let mmap_ranges = if !all_fixed && let Some(arc) = archive {
                let mut weg_ranges = [None; MOE_DDR_BANKS];
                let mut all_contiguous = true;
                for (b, entry) in meta.weg_entries.iter().enumerate() {
                    if let Some(entry) = entry {
                        match arc.entry_contiguous_range(entry) {
                            Some((s, e))
                                if slots
                                    .checked_mul(meta.weg_per_expert_bytes[b])
                                    .is_some_and(|want| e - s == want) =>
                            {
                                weg_ranges[b] = Some((s, e));
                            }
                            _ => {
                                all_contiguous = false;
                                break;
                            }
                        }
                    }
                }
                let prm_range = if all_contiguous {
                    arc.entry_contiguous_range(&meta.prm_entry)
                        .filter(|&(ps, pe)| {
                            slots
                                .checked_mul(meta.prm_per_expert_bytes)
                                .is_some_and(|want| pe - ps == want)
                        })
                } else {
                    None
                };
                if let Some(prm_range) = prm_range {
                    for entry in meta.weg_entries.iter().flatten() {
                        arc.verify_contiguous_range(entry)?;
                    }
                    arc.verify_contiguous_range(&meta.prm_entry)?;
                    Some((arc.clone(), weg_ranges, prm_range))
                } else {
                    None
                }
            } else {
                None
            };

            let mut slabs: [Option<DdrAllocation>; MOE_DDR_BANKS] = [const { None }; MOE_DDR_BANKS];
            let mut weg_strides = [0u64; MOE_DDR_BANKS];
            let (fixed_map, host_streamed, prm_slab, prm_stride) =
                if let Some((arc, weg_ranges, prm_range)) = mmap_ranges {
                    let flags = fixed_flags.as_ref().expect("partial/streamed flags");
                    let mut map = Vec::with_capacity(slots);
                    let mut next_fixed = 0usize;
                    for &is_fixed in flags {
                        if is_fixed {
                            map.push(Some(next_fixed));
                            next_fixed += 1;
                        } else {
                            map.push(None);
                        }
                    }
                    let (prm_slab, prm_stride) = if fixed_count == 0 {
                        (None, 0u64)
                    } else {
                        for (bank, (range, entry)) in
                            weg_ranges.iter().zip(&meta.weg_entries).enumerate()
                        {
                            if let (Some((s, e)), Some(entry)) = (*range, entry) {
                                let bytes = arc.raw_slice(s, e - s)?;
                                let per = meta.weg_per_expert_bytes[bank];
                                let mut packed = Vec::with_capacity(fixed_count * per);
                                for (orig_slot, &is_fixed) in flags.iter().enumerate() {
                                    if is_fixed {
                                        packed.extend_from_slice(
                                            &bytes[orig_slot * per..(orig_slot + 1) * per],
                                        );
                                    }
                                }
                                let (slab, stride) =
                                    place_slab(dev, alloc, bank, fixed_count, per, &packed, entry)?;
                                slabs[bank] = Some(slab);
                                weg_strides[bank] = stride;
                            }
                        }
                        let prm_bytes = arc.raw_slice(prm_range.0, prm_range.1 - prm_range.0)?;
                        let prm_per = meta.prm_per_expert_bytes;
                        let mut packed_prm = Vec::with_capacity(fixed_count * prm_per);
                        for (orig_slot, &is_fixed) in flags.iter().enumerate() {
                            if is_fixed {
                                packed_prm.extend_from_slice(
                                    &prm_bytes[orig_slot * prm_per..(orig_slot + 1) * prm_per],
                                );
                            }
                        }
                        let (p_slab, p_stride) = place_slab(
                            dev,
                            alloc,
                            0,
                            fixed_count,
                            prm_per,
                            &packed_prm,
                            &meta.prm_entry,
                        )?;
                        (Some(p_slab), p_stride)
                    };
                    (
                        Some(map),
                        HostExpertBacking::Mmap {
                            archive: arc,
                            slots,
                            weg_ranges,
                            weg_per_expert: meta.weg_per_expert_bytes,
                            prm_range,
                            prm_per_expert: meta.prm_per_expert_bytes,
                        },
                        prm_slab,
                        prm_stride,
                    )
                } else {
                    let mut weg: [Option<Vec<u8>>; MOE_DDR_BANKS] = [const { None }; MOE_DDR_BANKS];
                    for (bytes, entry) in weg.iter_mut().zip(&meta.weg_entries) {
                        if let Some(entry) = entry {
                            *bytes = Some(reader.read_entry(entry)?);
                        }
                    }
                    let prm = reader.read_entry(&meta.prm_entry)?;

                    let (fixed_map, host_streamed) = if let Some(ref flags) = fixed_flags {
                        if all_fixed {
                            (None, HostExpertBacking::None)
                        } else {
                            let mut map = Vec::with_capacity(slots);
                            let mut host = Vec::with_capacity(slots);
                            let mut next_fixed = 0usize;
                            let prm_per = meta.prm_per_expert_bytes;
                            for (orig_slot, &is_fixed) in flags.iter().enumerate() {
                                if is_fixed {
                                    map.push(Some(next_fixed));
                                    host.push(None);
                                    next_fixed += 1;
                                } else {
                                    map.push(None);
                                    let mut h_weg: [Option<Vec<u8>>; MOE_DDR_BANKS] =
                                        [const { None }; MOE_DDR_BANKS];
                                    for (bank, bytes) in weg.iter().enumerate() {
                                        if let Some(bytes) = bytes {
                                            let per = meta.weg_per_expert_bytes[bank];
                                            h_weg[bank] = Some(
                                                bytes[orig_slot * per..(orig_slot + 1) * per]
                                                    .to_vec(),
                                            );
                                        }
                                    }
                                    let h_prm = prm[orig_slot * prm_per..(orig_slot + 1) * prm_per]
                                        .to_vec();
                                    host.push(Some(HostBankExpert {
                                        weg: h_weg,
                                        prm: h_prm,
                                    }));
                                }
                            }
                            (Some(map), HostExpertBacking::Owned(host))
                        }
                    } else {
                        (None, HostExpertBacking::None)
                    };

                    let (prm_slab, prm_stride) = if fixed_count == 0 {
                        (None, 0u64)
                    } else if all_fixed {
                        for (bank, (bytes, entry)) in weg.iter().zip(&meta.weg_entries).enumerate()
                        {
                            if let (Some(bytes), Some(entry)) = (bytes, entry) {
                                let per = meta.weg_per_expert_bytes[bank];
                                let (slab, stride) =
                                    place_slab(dev, alloc, bank, slots, per, bytes, entry)?;
                                slabs[bank] = Some(slab);
                                weg_strides[bank] = stride;
                            }
                        }
                        let (p_slab, p_stride) = place_slab(
                            dev,
                            alloc,
                            0,
                            slots,
                            meta.prm_per_expert_bytes,
                            &prm,
                            &meta.prm_entry,
                        )?;
                        (Some(p_slab), p_stride)
                    } else {
                        let flags = fixed_flags.as_ref().expect("partial fixed flags");
                        for (bank, (bytes, entry)) in weg.iter().zip(&meta.weg_entries).enumerate()
                        {
                            if let (Some(bytes), Some(entry)) = (bytes, entry) {
                                let per = meta.weg_per_expert_bytes[bank];
                                let mut packed = Vec::with_capacity(fixed_count * per);
                                for (orig_slot, &is_fixed) in flags.iter().enumerate() {
                                    if is_fixed {
                                        packed.extend_from_slice(
                                            &bytes[orig_slot * per..(orig_slot + 1) * per],
                                        );
                                    }
                                }
                                let (slab, stride) =
                                    place_slab(dev, alloc, bank, fixed_count, per, &packed, entry)?;
                                slabs[bank] = Some(slab);
                                weg_strides[bank] = stride;
                            }
                        }
                        let prm_per = meta.prm_per_expert_bytes;
                        let mut packed_prm = Vec::with_capacity(fixed_count * prm_per);
                        for (orig_slot, &is_fixed) in flags.iter().enumerate() {
                            if is_fixed {
                                packed_prm.extend_from_slice(
                                    &prm[orig_slot * prm_per..(orig_slot + 1) * prm_per],
                                );
                            }
                        }
                        let (p_slab, p_stride) = place_slab(
                            dev,
                            alloc,
                            0,
                            fixed_count,
                            prm_per,
                            &packed_prm,
                            &meta.prm_entry,
                        )?;
                        (Some(p_slab), p_stride)
                    };
                    (fixed_map, host_streamed, prm_slab, prm_stride)
                };

            let inst = if tmpl.inst_bytes > 0 {
                Some(alloc.alloc_in_bank(dev, 0, tmpl.inst_bytes)?)
            } else {
                None
            };
            let slabs = ExpertSlabs {
                weg: slabs,
                weg_strides,
                prm: prm_slab,
                prm_stride,
                inst,
            };
            let io = io.ok_or_else(|| invalid("no shared I/O arena".into()))?;
            // A DMA destination in the slot can change its contents or padding during execution.
            // Keep blob-by-blob staging for such templates, even when the same expert repeats.
            let slot_read_only = !tmpl.writes_to_slot();
            let reusable_inputs = if fixed_count > 0 {
                input_reuse.map_or_else(Vec::new, |summary| {
                    summary.prove_group(&tmpl, &slabs, fixed_count, io.phys())
                })
            } else {
                Vec::new()
            };
            let program = if slot_read_only && fixed_count > 0 {
                CachedExpertProgram::load(
                    &tmpl,
                    &slabs,
                    slabs.inst.as_ref(),
                    fixed_count,
                    io,
                    dev,
                    alloc,
                    lanes,
                )?
            } else {
                None
            };
            // A prompt tail may use frame zero at the original I/O bases. Check that placement
            // as well.
            if lanes.enabled() && (program.is_none() || batched.iter().any(Option::is_some)) {
                for slot in 0..fixed_count {
                    if reusable_inputs.get(slot) == Some(&true) {
                        continue;
                    }
                    let redirects = slabs.redirects(&tmpl, slot, slabs.inst_addr(), io.phys());
                    tmpl.prove_input_reuse(&redirects, io.phys().1)
                        .map_err(|reason| {
                            invalid(format!("{}: fallback slot {slot}: {reason}", tmpl.name))
                        })?;
                }
            }
            let mut device_chains = Vec::with_capacity(chains.len());
            for chain_tmpl in chains {
                let chain_inst = if chain_tmpl.inst_bytes > 0 {
                    Some(alloc.alloc_in_bank(dev, 0, chain_tmpl.inst_bytes)?)
                } else {
                    None
                };
                let chain_inst_addr = chain_inst.as_ref().map_or(0, DdrAllocation::phy_addr);
                chain_tmpl.check_relocated_stores(
                    &slabs,
                    chain_inst_addr,
                    fixed_count,
                    io.phys(),
                )?;
                let chain_read_only = !chain_tmpl.writes_to_slot();
                let chain_program = if chain_read_only {
                    CachedChainProgram::load(
                        &chain_tmpl,
                        &slabs,
                        chain_inst.as_ref(),
                        fixed_count,
                        io,
                        dev,
                        alloc,
                    )?
                } else {
                    None
                };
                device_chains.push(DeviceChain {
                    tmpl: chain_tmpl,
                    inst: chain_inst,
                    program: chain_program,
                    slot_read_only: chain_read_only,
                    resident: None,
                });
            }
            ExpertStore::Device(Box::new(DeviceExperts {
                slabs,
                program,
                slot_read_only,
                check_pool_stores: lanes.enabled(),
                reusable_inputs,
                frames: ProgramFrames::new(fixed_map.is_some()),
                io_phy: io.phys(),
                batched: [None, None],
                last_prompt_expert: None,
                chains: device_chains,
                fixed_map,
                host_streamed,
            }))
        };
        Ok(Self {
            tmpl,
            batched,
            shared_input,
            chain_lens,
            out_scales,
            out_scales_per_expert: meta.out_scales_per_expert,
            max_w_l2,
            fixed_flags,
            store,
        })
    }

    fn is_slot_fixed(&self, orig_slot: usize) -> bool {
        self.fixed_flags
            .as_ref()
            .is_none_or(|flags| flags.get(orig_slot).copied().unwrap_or(true))
    }

    #[cfg(test)]
    fn is_mmap_backed(&self) -> bool {
        matches!(
            &self.store,
            ExpertStore::Device(store) if matches!(store.host_streamed, HostExpertBacking::Mmap { .. })
        )
    }

    fn host_expert(&self, orig_slot: usize) -> Result<HostExpertRef<'_>> {
        let ExpertStore::Device(store) = &self.store else {
            return Err(invalid(format!(
                "{}: host streamed expert requested on CpuSim",
                self.tmpl.name
            )));
        };
        match &store.host_streamed {
            HostExpertBacking::Mmap {
                archive,
                slots,
                weg_ranges,
                weg_per_expert,
                prm_range,
                prm_per_expert,
            } => {
                if orig_slot >= *slots {
                    return Err(invalid(format!(
                        "{}: original slot {orig_slot} out of bounds for {slots} slots",
                        self.tmpl.name
                    )));
                }
                let mut weg = [None; MOE_DDR_BANKS];
                for b in 0..MOE_DDR_BANKS {
                    if let Some((start, _)) = weg_ranges[b] {
                        let per = weg_per_expert[b];
                        weg[b] = Some(archive.raw_slice(start + orig_slot * per, per)?);
                    }
                }
                let prm =
                    archive.raw_slice(prm_range.0 + orig_slot * prm_per_expert, *prm_per_expert)?;
                Ok((weg, prm))
            }
            HostExpertBacking::Owned(host_vec) => {
                let host = host_vec
                    .get(orig_slot)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        invalid(format!(
                            "{}: original slot {orig_slot} has no host streamed payload",
                            self.tmpl.name
                        ))
                    })?;
                Ok((
                    std::array::from_fn(|b| host.weg[b].as_deref()),
                    host.prm.as_slice(),
                ))
            }
            HostExpertBacking::None => Err(invalid(format!(
                "{}: original slot {orig_slot} has no host streamed payload",
                self.tmpl.name
            ))),
        }
    }

    fn chain_lens(&self) -> &[usize] {
        &self.chain_lens
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_slot_with(
        &mut self,
        slot: usize,
        x: &[f32],
        input_norms: Option<InputNorms>,
        reuse_input: Option<StagedInputKey>,
        keep_input: bool,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
        host_work: Option<&mut dyn FnMut()>,
    ) -> Result<Option<StagedInputKey>> {
        self.dispatch_slot_with_pool(
            0,
            BankKind::Up,
            0,
            slot,
            x,
            input_norms,
            reuse_input,
            keep_input,
            dev,
            io,
            timeout_ms,
            dst,
            npu_ns,
            timer,
            host_work,
            None,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_slot_with_pool(
        &mut self,
        layer_idx: usize,
        bank_kind: BankKind,
        expert_id: usize,
        slot: usize,
        x: &[f32],
        input_norms: Option<InputNorms>,
        reuse_input: Option<StagedInputKey>,
        keep_input: bool,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
        host_work: Option<&mut dyn FnMut()>,
        pool: Option<&ExpertStreamPool>,
        prompt_block: bool,
        grouped: bool,
    ) -> Result<Option<StagedInputKey>> {
        // The group stays where it is while the model is loaded, so its address identifies the
        // wave to the done-poll span estimate.
        let wave_key = std::ptr::from_ref(self) as usize;
        let t = &self.tmpl;
        let per = self.out_scales_per_expert;
        let out_scales = &self.out_scales[slot * per..(slot + 1) * per];
        let max_w_l2 = self.max_w_l2[slot];
        let store = match &mut self.store {
            ExpertStore::CpuSim(experts) => {
                run_cpu_sim_row(t, &experts[slot], max_w_l2, out_scales, x, dst);
                if let Some(work) = host_work {
                    work();
                }
                return Ok(None);
            }
            ExpertStore::Device(store) => store,
        };

        let target = match store.fixed_slot(slot) {
            Some(fixed_slot) => ResidentProgram::Fixed(fixed_slot),
            None => {
                let pool = pool.ok_or_else(|| {
                    invalid(format!(
                        "{}: expert {expert_id} is streamed but no expert stream pool was provided",
                        t.name
                    ))
                })?;
                let pool_slot = pool.slot_of(layer_idx, expert_id).ok_or_else(|| {
                    invalid(format!(
                        "{}: streamed expert (layer {layer_idx}, expert {expert_id}) is not resident in pool",
                        t.name
                    ))
                })?;
                ResidentProgram::Pool(pool_slot)
            }
        };
        let dev = dev.ok_or_else(|| invalid("no device".into()))?;
        let io = io.ok_or_else(|| invalid("no shared I/O arena".into()))?;
        // A failed DMA may still read the pinned host image, and a dispatch without confirmation
        // may still load its program. Refuse before modifying either.
        io.ensure_usable()?;
        let program_bytes = store.slabs.inst.as_ref().map_or(0, |_| t.inst_bytes);
        let frame = store.frames.of(target);
        // The cached image names the decode frame. Use the blob uploader for prompt tails
        // that need relocation to frame 0.
        let prompt_fallback = prompt_block && store.frames.batch_index(frame).is_some();
        let (input, output) = store
            .program
            .as_ref()
            .filter(|_| !prompt_fallback)
            .map_or((0, 0), |p| p.lanes.offsets(slot));
        let frame = if prompt_fallback { 0 } else { frame };
        let resident = store.frames.holds(frame, target);
        // DMA, IMEM upload, and dispatch failures all leave this frame unknown. Clearing it before
        // staging also covers a panic partway through the call.
        if store.frames.clear(frame) && program_bytes != 0 {
            io.counters().expert_program_taken(program_bytes);
        }
        store.take_batch_for_frame(frame, io);
        let place = store
            .frames
            .place(store.slabs.inst.as_ref(), &store.batched, frame)
            .filter(|_| !resident);
        let relocated;
        let (upload, boots, in_read_only) = match target {
            ResidentProgram::Fixed(fixed_slot) => {
                let in_read_only = store.reusable_inputs.get(fixed_slot) == Some(&true);
                if let Some(program) = store.program.as_mut().filter(|_| !prompt_fallback) {
                    PhaseTimer::measure(timer, Phase::ExpertSlotPatch, || {
                        if resident {
                            program.stage_boots(fixed_slot);
                        } else {
                            program.stage(fixed_slot);
                        }
                    });
                    (
                        place
                            .zip(program.inst.as_ref())
                            .map(|((ddr, at), pin)| ExpertSlotUpload::Image(ddr, at, pin)),
                        &program.boots,
                        in_read_only,
                    )
                } else {
                    let redirects =
                        store
                            .slabs
                            .redirects(t, fixed_slot, store.slabs.inst_addr(), io.phys());
                    relocated = RelocatedExpertProgram::new(t, &redirects, resident, timer)?;
                    (
                        place.map(|(ddr, _)| ExpertSlotUpload::Blobs(ddr, &relocated.streams)),
                        &relocated.boots,
                        in_read_only,
                    )
                }
            }
            ResidentProgram::Pool(pool_slot) => {
                let pool = pool.expect("pool verified above");
                let (weg_addrs, prm_opt) = match bank_kind {
                    BankKind::Up => (pool.up_weg_addrs(pool_slot), pool.up_prm_addr(pool_slot)),
                    BankKind::Down => (
                        pool.down_weg_addrs(pool_slot),
                        pool.down_prm_addr(pool_slot),
                    ),
                };
                for (b, compiled) in t.weg_compiled.iter().enumerate() {
                    if compiled.is_some() && weg_addrs[b].is_none() {
                        return Err(invalid(format!(
                            "{}: pool slot {pool_slot} missing weight bank {b}",
                            t.name
                        )));
                    }
                }
                let prm_addr = prm_opt.ok_or_else(|| {
                    invalid(format!(
                        "{}: pool slot {pool_slot} missing parameter slab",
                        t.name
                    ))
                })?;
                let inst_base = store.slabs.inst_addr();
                let (in_phy, out_phy) = io.phys();
                let redirects = t.redirects(in_phy, out_phy, &weg_addrs, prm_addr, inst_base);
                if store.check_pool_stores && !resident {
                    t.prove_input_reuse(&redirects, out_phy).map_err(|reason| {
                        invalid(format!("{}: pool slot {pool_slot}: {reason}", t.name))
                    })?;
                }
                relocated = RelocatedExpertProgram::new(t, &redirects, resident, timer)?;
                (
                    place.map(|(ddr, _)| ExpertSlotUpload::Blobs(ddr, &relocated.streams)),
                    &relocated.boots,
                    false,
                )
            }
        };
        let call = DynamicExpertCall {
            name: &t.name,
            wave_key,
            exec_mode: t.exec_mode,
            upload,
            imem_boots: boots,
            k: t.k,
            n: t.n,
            in_is_16: t.in_is_16,
            out_is_16: t.out_is_16,
            w6: t.w6,
            in_bytes: t.in_bytes,
            out_bytes: t.out_bytes,
            in_scale: t.in_scale,
            max_w_l2,
            out_scales,
            timeout_ms,
            timer,
            input_norms,
            reuse_input,
            keep_input,
            in_read_only,
        };
        let staged = if grouped || (input, output) != (0, 0) {
            let region = ExpertIo {
                input,
                output,
                preloaded: grouped && matches!(bank_kind, BankKind::Down),
                defer_output: grouped,
            };
            io.dispatch_dynamic_expert_at(dev.as_ref(), &call, x, dst, npu_ns, host_work, region)?
        } else {
            io.dispatch_dynamic_expert(dev.as_ref(), &call, x, dst, npu_ns, host_work)?
        };
        if store.slot_read_only {
            store.frames.fill(frame, target);
            if program_bytes != 0 {
                io.counters().expert_program_kept(program_bytes);
            }
        }
        Ok(staged)
    }

    /// Whether the group has programs for several prompt rows.
    fn has_batches(&self) -> bool {
        self.batched.iter().any(Option::is_some)
    }

    /// Load the programs for several prompt rows into `slots`, which has one slot for each. Refuse
    /// a program that could store outside its output at the addresses of any expert.
    fn load_batches(
        &mut self,
        slots: &mut impl Iterator<Item = DdrAllocation>,
        dev: &Arc<dyn Npu40Device>,
        io: &SharedIoArena,
        alloc: &mut BankAllocator,
    ) -> Result<()> {
        let ExpertStore::Device(store) = &mut self.store else {
            return Ok(());
        };
        for (tmpl, slot) in self.batched.iter().zip(&mut store.batched) {
            let Some(tmpl) = tmpl.as_deref() else {
                continue;
            };
            let inst = slots.next();
            let inst_base = inst.as_ref().map_or(0, DdrAllocation::phy_addr);
            let slots = self.max_w_l2.len();
            for slot in 0..slots {
                let redirects = store.slabs.redirects(tmpl, slot, inst_base, io.phys());
                tmpl.prove_input_reuse(&redirects, io.phys().1)
                    .map_err(|reason| {
                        invalid(format!("{}: expert slot {slot}: {reason}", tmpl.name))
                    })?;
            }
            let slot_read_only = !tmpl.writes_to_slot();
            let program = if slot_read_only {
                CachedExpertProgram::load(
                    tmpl,
                    &store.slabs,
                    inst.as_ref(),
                    slots,
                    io,
                    dev,
                    alloc,
                    ExpertLanes::default(),
                )?
            } else {
                None
            };
            *slot = Some(ExpertBatchSlot {
                program_bytes: inst.as_ref().map_or(0, |_| tmpl.inst_bytes),
                inst,
                program,
                slot_read_only,
                resident: None,
            });
        }
        Ok(())
    }

    /// Run `rows_valid` prompt rows of one expert through its program for `BATCH_WIDTHS[idx]` rows.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_rows(
        &mut self,
        slot: usize,
        idx: usize,
        rows_valid: usize,
        x_rows: &[f32],
        scratch: &mut Vec<u8>,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst_rows: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        let t = self.batched[idx].as_deref().expect("planned expert batch");
        let per = self.out_scales_per_expert;
        let out_scales = &self.out_scales[slot * per..(slot + 1) * per];
        let max_w_l2 = self.max_w_l2[slot];
        let store = match &mut self.store {
            ExpertStore::CpuSim(experts) => {
                let rows = x_rows[..rows_valid * t.k].chunks_exact(t.k);
                for (x, dst) in rows.zip(dst_rows.chunks_exact_mut(t.n)) {
                    run_cpu_sim_row(t, &experts[slot], max_w_l2, out_scales, x, dst);
                }
                return Ok(());
            }
            ExpertStore::Device(store) => store,
        };
        let fixed_slot = store.fixed_slot(slot).ok_or_else(|| {
            invalid(format!(
                "{}: streamed expert slot {slot} cannot run several rows at once",
                t.name
            ))
        })?;
        let batch = store.batched[idx]
            .as_mut()
            .ok_or_else(|| missing_batch_slot(t))?;
        let dev = dev.ok_or_else(|| invalid("no device".into()))?;
        let io = io.ok_or_else(|| invalid("no shared I/O arena".into()))?;
        // A failed DMA may still read the pinned host image. Refuse before modifying it.
        io.ensure_usable()?;
        // Any failure below leaves the slot unknown.
        let previous = batch.take_resident(io);
        if previous.is_none() {
            for frame in store.frames.batch_frames(idx) {
                if store.frames.clear(frame) {
                    io.counters().expert_program_taken(self.tmpl.inst_bytes);
                }
            }
        }
        let resident = previous == Some(fixed_slot);
        let ddr = batch.inst.as_ref().filter(|_| !resident);
        let relocated;
        let (upload, boots) = if let Some(program) = &mut batch.program {
            if !resident {
                PhaseTimer::measure(timer, Phase::ExpertSlotPatch, || program.stage(fixed_slot));
            }
            (
                ddr.zip(program.inst.as_ref())
                    .map(|(ddr, pin)| ExpertSlotUpload::Image(ddr, 0, pin)),
                &program.boots,
            )
        } else {
            let inst_base = batch.inst.as_ref().map_or(0, DdrAllocation::phy_addr);
            let redirects = store.slabs.redirects(t, fixed_slot, inst_base, io.phys());
            relocated = RelocatedExpertProgram::new(t, &redirects, resident, timer)?;
            (
                ddr.map(|ddr| ExpertSlotUpload::Blobs(ddr, &relocated.streams)),
                &relocated.boots,
            )
        };
        let call = DynamicExpertCall {
            name: &t.name,
            // Each template stays where it is while the model is loaded.
            wave_key: std::ptr::from_ref(t) as usize,
            exec_mode: t.exec_mode,
            upload,
            imem_boots: boots,
            k: t.k,
            n: t.n,
            in_is_16: t.in_is_16,
            out_is_16: t.out_is_16,
            w6: t.w6,
            in_bytes: t.in_bytes,
            out_bytes: t.out_bytes,
            in_scale: t.in_scale,
            max_w_l2,
            out_scales,
            timeout_ms,
            timer,
            input_norms: None,
            reuse_input: None,
            keep_input: false,
            in_read_only: false,
        };
        let rows = t.batch.expect("planned expert batch");
        io.dispatch_expert_rows(
            dev.as_ref(),
            &call,
            rows,
            rows_valid,
            x_rows,
            scratch,
            dst_rows,
            npu_ns,
        )?;
        if batch.slot_read_only {
            batch.resident = Some(fixed_slot);
            if batch.program_bytes != 0 {
                io.counters().expert_program_kept(batch.program_bytes);
            }
        }
        Ok(())
    }

    /// Put the one-row program of the expert that [`DeviceExperts::last_prompt_expert`] names back
    /// into its place in card memory.
    fn restore_last_prompt_expert(
        &mut self,
        dev: &dyn Npu40Device,
        io: &mut SharedIoArena,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        let ExpertStore::Device(store) = &mut self.store else {
            return Ok(());
        };
        let Some(slot) = store.last_prompt_expert.take() else {
            return Ok(());
        };
        let target = ResidentProgram::Fixed(slot);
        let frame = store.frames.of(target);
        if !store.slot_read_only || store.frames.holds(frame, target) {
            return Ok(());
        }
        io.ensure_usable()?;
        let t = &self.tmpl;
        let program_bytes = store.slabs.inst.as_ref().map_or(0, |_| t.inst_bytes);
        if store.frames.clear(frame) && program_bytes != 0 {
            io.counters().expert_program_taken(program_bytes);
        }
        store.take_batch_for_frame(frame, io);
        let place = store
            .frames
            .place(store.slabs.inst.as_ref(), &store.batched, frame);
        let relocated;
        let upload = if let Some(program) = &mut store.program {
            PhaseTimer::measure(timer, Phase::ExpertSlotPatch, || program.stage(slot));
            place
                .zip(program.inst.as_ref())
                .map(|((ddr, at), pin)| ExpertSlotUpload::Image(ddr, at, pin))
        } else {
            let redirects = store
                .slabs
                .redirects(t, slot, store.slabs.inst_addr(), io.phys());
            relocated = RelocatedExpertProgram::new(t, &redirects, false, timer)?;
            place.map(|(ddr, _)| ExpertSlotUpload::Blobs(ddr, &relocated.streams))
        };
        if let Some(upload) = upload {
            io.upload_expert_program(dev, &t.name, upload, timer)?;
        }
        store.frames.fill(frame, target);
        if program_bytes != 0 {
            io.counters().expert_program_kept(program_bytes);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_chain_with(
        &mut self,
        slots: &[usize],
        xs: &[&[f32]],
        input_norms: Option<InputNorms>,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
        host_work: Option<&mut dyn FnMut()>,
    ) -> Result<()> {
        let count = slots.len();
        let t = &self.tmpl;
        let per = self.out_scales_per_expert;
        let store = match &mut self.store {
            ExpertStore::CpuSim(experts) => {
                let in_scale = t.in_scale.max(1e-12);
                if self.shared_input {
                    if xs.len() != 1 {
                        return Err(invalid(format!(
                            "{}: expected 1 shared input for chain of {count}, got {}",
                            t.name,
                            xs.len()
                        )));
                    }
                    let x = &xs[0][..t.k];
                    let norms = input_norms.unwrap_or_else(|| InputNorms::of(x));
                    let first_l2 = self.max_w_l2[slots[0]];
                    let want_dyn = norms.dyn_in(t.in_is_16, t.w6, first_l2);
                    for &slot in &slots[1..] {
                        let other = norms.dyn_in(t.in_is_16, t.w6, self.max_w_l2[slot]);
                        if other.to_bits() != want_dyn.to_bits() {
                            return Err(invalid(format!(
                                "{}: shared-input chain slots disagree on input scale ({want_dyn} vs {other})",
                                t.name
                            )));
                        }
                    }
                    if t.in_is_16 {
                        let mut q = vec![0i32; if t.w6 { 2 * t.k } else { t.k }];
                        let dyn_in = if t.w6 {
                            quantize_input_dynamic_a16_w6_i32(x, first_l2, &mut q)
                        } else {
                            quantize_input_dynamic_a16_i32(x, first_l2, &mut q)
                        };
                        let inv_ratio = dyn_in / in_scale;
                        for (j, &slot) in slots.iter().enumerate() {
                            let out_scales = &self.out_scales[slot * per..(slot + 1) * per];
                            experts[slot].run_a16_into(
                                &q,
                                out_scales,
                                inv_ratio,
                                &mut dst[j * t.n..(j + 1) * t.n],
                            );
                        }
                    } else {
                        let mut q = vec![0u8; t.k];
                        let dyn_in = (crate::host_simd::amax_f32(x) / 127.0).max(1e-7);
                        crate::host_simd::quantize_a8_into(x, 1.0 / dyn_in, &mut q);
                        let q: Vec<i8> = q.into_iter().map(|b| b as i8).collect();
                        let inv_ratio = dyn_in / in_scale;
                        for (j, &slot) in slots.iter().enumerate() {
                            let out_scales = &self.out_scales[slot * per..(slot + 1) * per];
                            experts[slot].run_i8_into(
                                &q,
                                out_scales,
                                inv_ratio,
                                &mut dst[j * t.n..(j + 1) * t.n],
                            );
                        }
                    }
                } else {
                    if xs.len() != count {
                        return Err(invalid(format!(
                            "{}: expected {count} inputs for down chain, got {}",
                            t.name,
                            xs.len()
                        )));
                    }
                    if t.in_is_16 {
                        let mut q = vec![0i32; if t.w6 { 2 * t.k } else { t.k }];
                        for (j, (&slot, &x_full)) in slots.iter().zip(xs).enumerate() {
                            let x = &x_full[..t.k];
                            let out_scales = &self.out_scales[slot * per..(slot + 1) * per];
                            let max_w_l2 = self.max_w_l2[slot];
                            let dyn_in = if t.w6 {
                                quantize_input_dynamic_a16_w6_i32(x, max_w_l2, &mut q)
                            } else {
                                quantize_input_dynamic_a16_i32(x, max_w_l2, &mut q)
                            };
                            experts[slot].run_a16_into(
                                &q,
                                out_scales,
                                dyn_in / in_scale,
                                &mut dst[j * t.n..(j + 1) * t.n],
                            );
                        }
                    } else {
                        let mut q_u8 = vec![0u8; t.k];
                        let mut q_i8 = vec![0i8; t.k];
                        for (j, (&slot, &x_full)) in slots.iter().zip(xs).enumerate() {
                            let x = &x_full[..t.k];
                            let out_scales = &self.out_scales[slot * per..(slot + 1) * per];
                            let dyn_in = (crate::host_simd::amax_f32(x) / 127.0).max(1e-7);
                            crate::host_simd::quantize_a8_into(x, 1.0 / dyn_in, &mut q_u8);
                            for (d, &b) in q_i8.iter_mut().zip(&q_u8) {
                                *d = b as i8;
                            }
                            experts[slot].run_i8_into(
                                &q_i8,
                                out_scales,
                                dyn_in / in_scale,
                                &mut dst[j * t.n..(j + 1) * t.n],
                            );
                        }
                    }
                }
                if let Some(work) = host_work {
                    work();
                }
                return Ok(());
            }
            ExpertStore::Device(store) => store,
        };

        let fixed_slots: Vec<usize> = slots
            .iter()
            .map(|&s| {
                store.fixed_slot(s).ok_or_else(|| {
                    invalid(format!(
                        "{}: streamed expert slot {s} cannot run in a chain",
                        t.name
                    ))
                })
            })
            .collect::<Result<_>>()?;
        let chain_idx = store
            .chains
            .iter()
            .position(|c| c.tmpl.experts == count)
            .ok_or_else(|| invalid(format!("{}: no chain template for {count} experts", t.name)))?;
        let slabs = &store.slabs;
        let chain = &mut store.chains[chain_idx];
        let wave_key = std::ptr::from_ref(chain) as usize;
        let resident = chain
            .resident
            .take()
            .is_some_and(|prev| prev.as_slice() == fixed_slots.as_slice());
        let dev = dev.ok_or_else(|| invalid("no device".into()))?;
        let io = io.ok_or_else(|| invalid("no shared I/O arena".into()))?;
        io.ensure_usable()?;
        let ct = &chain.tmpl;
        let ddr = chain.inst.as_ref().filter(|_| !resident);
        let relocated;
        let (upload, boots) = if let Some(program) = &mut chain.program {
            if !resident {
                PhaseTimer::measure(timer, Phase::ExpertSlotPatch, || {
                    program.stage(&fixed_slots)
                });
            }
            (
                ddr.zip(program.inst.as_ref())
                    .map(|(slot, pin)| ExpertSlotUpload::Image(slot, 0, pin)),
                &program.boots,
            )
        } else {
            let inst_base = chain.inst.as_ref().map_or(0, DdrAllocation::phy_addr);
            let redirects = slabs.chain_redirects(ct, &fixed_slots, inst_base, io.phys());
            relocated = RelocatedExpertProgram::new_chain(ct, &redirects, resident, timer)?;
            (
                ddr.map(|slot| ExpertSlotUpload::Blobs(slot, &relocated.streams)),
                &relocated.boots,
            )
        };
        let max_w_l2: Vec<f32> = slots.iter().map(|&s| self.max_w_l2[s]).collect();
        let out_scales: Vec<&[f32]> = slots
            .iter()
            .map(|&s| &self.out_scales[s * per..(s + 1) * per])
            .collect();
        let call = DynamicExpertChainCall {
            name: &ct.name,
            wave_key,
            exec_mode: ct.exec_mode,
            upload,
            imem_boots: boots,
            k: ct.k,
            n: ct.n,
            in_is_16: ct.in_is_16,
            out_is_16: ct.out_is_16,
            w6: ct.w6,
            in_bytes: ct.in_bytes,
            out_bytes: ct.out_bytes,
            in_stride: ct.in_stride,
            out_stride: ct.out_stride,
            in_scale: ct.in_scale,
            shared_input: ct.shared_input,
            max_w_l2: &max_w_l2,
            out_scales: &out_scales,
            timeout_ms,
            timer,
            input_norms,
        };
        io.dispatch_dynamic_expert_chain(dev.as_ref(), &call, xs, dst, npu_ns, host_work)?;
        chain.resident = chain.slot_read_only.then_some(fixed_slots);
        Ok(())
    }
}

/// One projection of every expert of a layer.
struct MoeExpertBank {
    groups: Vec<MoeExpertGroup>,
    lanes: ExpertLanes,
    expert_map: Vec<(usize, usize)>,
    input_reuse: InputReuseSummary,
}

impl MoeExpertBank {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn load(
        reader: &N40PackArchive,
        plan: BankPlan,
        backend: &PackBackend,
        dev: Option<&Arc<dyn Npu40Device>>,
        alloc: &mut BankAllocator,
        io: Option<&SharedIoArena>,
        prove_input_reuse: bool,
    ) -> Result<Self> {
        Self::load_with_placement(
            reader,
            None,
            plan,
            backend,
            dev,
            alloc,
            io,
            prove_input_reuse,
            None,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_with_placement(
        reader: &N40PackArchive,
        archive: Option<&Arc<N40PackArchive>>,
        plan: BankPlan,
        backend: &PackBackend,
        dev: Option<&Arc<dyn Npu40Device>>,
        alloc: &mut BankAllocator,
        io: Option<&SharedIoArena>,
        prove_input_reuse: bool,
        placement: Option<&LayerExpertPlacement>,
        top_k: usize,
    ) -> Result<Self> {
        let mut input_reuse = InputReuseSummary::default();
        let mut lanes = if placement.is_none() {
            ExpertLanes::for_bank(&plan, top_k, io)
        } else {
            ExpertLanes::default()
        };
        let groups: Vec<_> = plan
            .groups
            .into_iter()
            .map(|g| {
                let summary = prove_input_reuse.then_some(&mut input_reuse);
                MoeExpertGroup::load_with_placement(
                    reader, archive, g, backend, dev, alloc, io, summary, placement, lanes,
                )
            })
            .collect::<Result<_>>()?;
        // A group without a cached program still uses the base of the arena.
        if lanes.enabled()
            && !groups
                .iter()
                .all(|g| matches!(&g.store, ExpertStore::Device(s) if s.program.is_some()))
        {
            lanes = ExpertLanes::default();
        }
        Ok(Self {
            groups,
            lanes,
            expert_map: plan.expert_map,
            input_reuse,
        })
    }

    fn is_expert_fixed(&self, expert_id: usize) -> bool {
        let Some(&(group, slot)) = self.expert_map.get(expert_id) else {
            return true;
        };
        self.groups[group].is_slot_fixed(slot)
    }

    fn host_expert(&self, expert_id: usize) -> Result<HostExpertRef<'_>> {
        let &(group, slot) = self.expert_map.get(expert_id).ok_or_else(|| {
            invalid(format!(
                "expert {expert_id} of {} experts",
                self.expert_map.len()
            ))
        })?;
        self.groups[group].host_expert(slot)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_expert(
        &mut self,
        expert_id: usize,
        x: &[f32],
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        self.dispatch_expert_with_pool(
            0,
            BankKind::Up,
            expert_id,
            x,
            None,
            None,
            false,
            dev,
            io,
            timeout_ms,
            dst,
            npu_ns,
            timer,
            None,
            None,
            false,
        )
        .map(|_| ())
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_expert_with(
        &mut self,
        expert_id: usize,
        x: &[f32],
        input_norms: Option<InputNorms>,
        reuse_input: Option<StagedInputKey>,
        keep_input: bool,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
        host_work: Option<&mut dyn FnMut()>,
    ) -> Result<Option<StagedInputKey>> {
        self.dispatch_expert_with_pool(
            0,
            BankKind::Up,
            expert_id,
            x,
            input_norms,
            reuse_input,
            keep_input,
            dev,
            io,
            timeout_ms,
            dst,
            npu_ns,
            timer,
            host_work,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_expert_with_pool(
        &mut self,
        layer_idx: usize,
        bank_kind: BankKind,
        expert_id: usize,
        x: &[f32],
        input_norms: Option<InputNorms>,
        reuse_input: Option<StagedInputKey>,
        keep_input: bool,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
        host_work: Option<&mut dyn FnMut()>,
        pool: Option<&ExpertStreamPool>,
        prompt_block: bool,
    ) -> Result<Option<StagedInputKey>> {
        let &(group, slot) = self.expert_map.get(expert_id).ok_or_else(|| {
            invalid(format!(
                "expert {expert_id} of {} experts",
                self.expert_map.len()
            ))
        })?;
        PhaseTimer::measure(timer, Phase::Projection, || {
            self.groups[group].dispatch_slot_with_pool(
                layer_idx,
                bank_kind,
                expert_id,
                slot,
                x,
                input_norms,
                reuse_input,
                keep_input,
                dev,
                io,
                timeout_ms,
                dst,
                npu_ns,
                timer,
                host_work,
                pool,
                prompt_block,
                false,
            )
        })
    }

    /// See [`MoeExpertGroup::dispatch_rows`].
    #[allow(clippy::too_many_arguments)]
    fn dispatch_expert_rows(
        &mut self,
        expert_id: usize,
        idx: usize,
        rows_valid: usize,
        x_rows: &[f32],
        scratch: &mut Vec<u8>,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst_rows: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        let (group, slot) = self.expert_map[expert_id];
        PhaseTimer::measure(timer, Phase::Projection, || {
            self.groups[group].dispatch_rows(
                slot, idx, rows_valid, x_rows, scratch, dev, io, timeout_ms, dst_rows, npu_ns,
                timer,
            )
        })
    }

    /// The group of an expert that stays on the card.
    fn fixed_group(&self, expert_id: usize) -> Option<&MoeExpertGroup> {
        let (group, slot) = self.expert_map[expert_id];
        let group = &self.groups[group];
        group.is_slot_fixed(slot).then_some(group)
    }

    fn note_prompt_expert(&mut self, expert_id: usize) {
        let (group, slot) = self.expert_map[expert_id];
        if let ExpertStore::Device(store) = &mut self.groups[group].store {
            store.last_prompt_expert = store.fixed_slot(slot);
        }
    }

    fn has_chains(&self) -> bool {
        self.groups.iter().any(|g| !g.chain_lens.is_empty())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_chain_with(
        &mut self,
        group: usize,
        expert_ids: &[usize],
        xs: &[&[f32]],
        input_norms: Option<InputNorms>,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
        host_work: Option<&mut dyn FnMut()>,
    ) -> Result<()> {
        let mut slots = Vec::with_capacity(expert_ids.len());
        for &eid in expert_ids {
            let &(g, slot) = self.expert_map.get(eid).ok_or_else(|| {
                invalid(format!("expert {eid} of {} experts", self.expert_map.len()))
            })?;
            if g != group {
                return Err(invalid(format!(
                    "expert {eid} belongs to group {g}, expected group {group}"
                )));
            }
            slots.push(slot);
        }
        PhaseTimer::measure(timer, Phase::Projection, || {
            self.groups[group].dispatch_chain_with(
                &slots,
                xs,
                input_norms,
                dev,
                io,
                timeout_ms,
                dst,
                npu_ns,
                timer,
                host_work,
            )
        })
    }
}

/// One step runs a single expert, a chain or a set of experts sharing transfers.
#[derive(Clone, Copy)]
struct DispatchStep {
    group: usize,
    /// Range `start..start + len` inside `MoeScratch::step_routed`.
    start: usize,
    len: usize,
}

/// Group routed experts into same-group runs (and matching quantized input scale for `up` chains)
/// and cut each run into available chain lengths (e.g. 4, then 2, then 1). When chains are
/// disabled or absent, use singles in router order unless the bank has disjoint I/O lanes.
fn plan_bank_steps(
    routed: &[(usize, f32)],
    bank: &MoeExpertBank,
    chains_enabled: bool,
    up_norms: Option<InputNorms>,
    keys: &mut Vec<(usize, u32, bool, usize)>,
    step_routed: &mut Vec<usize>,
    steps: &mut Vec<DispatchStep>,
) {
    step_routed.clear();
    steps.clear();
    if bank.lanes.enabled() {
        bank.plan_group_io(routed, up_norms, keys, step_routed, steps);
        return;
    }
    if !(chains_enabled && bank.has_chains()) {
        for (r, &(eid, _)) in routed.iter().enumerate() {
            let (group, _) = bank.expert_map[eid];
            step_routed.push(r);
            steps.push(DispatchStep {
                group,
                start: r,
                len: 1,
            });
        }
        return;
    }

    keys.clear();
    for (r, &(eid, _)) in routed.iter().enumerate() {
        let (group, slot) = bank.expert_map[eid];
        let is_fixed = bank.groups[group].is_slot_fixed(slot);
        let bucket = match up_norms {
            Some(norms) => {
                let g = &bank.groups[group];
                norms
                    .dyn_in(g.tmpl.in_is_16, g.tmpl.w6, g.max_w_l2[slot])
                    .to_bits()
            }
            None => 0,
        };
        keys.push((group, bucket, is_fixed, r));
    }
    // Stable sort keeps the original `routed` order inside every `(group, bucket, is_fixed)` run.
    keys.sort_by_key(|&(group, bucket, is_fixed, _)| (group, bucket, is_fixed));

    let mut i = 0;
    while i < keys.len() {
        let (group, bucket, is_fixed, _) = keys[i];
        if !is_fixed {
            let start = step_routed.len();
            step_routed.push(keys[i].3);
            steps.push(DispatchStep {
                group,
                start,
                len: 1,
            });
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < keys.len() && keys[j].0 == group && keys[j].1 == bucket && keys[j].2 {
            j += 1;
        }
        let chain_lens = bank.groups[group].chain_lens();
        let mut pos = i;
        while pos < j {
            let rem = j - pos;
            let take = chain_lens.iter().copied().find(|&n| n <= rem).unwrap_or(1);
            let start = step_routed.len();
            for &(_, _, _, r) in &keys[pos..pos + take] {
                step_routed.push(r);
            }
            steps.push(DispatchStep {
                group,
                start,
                len: take,
            });
            pos += take;
        }
        i = j;
    }
}

/// Accumulate finished `down` step outputs into `dst[..h]` strictly in `routed` order (`0..k`),
/// adding any per-expert down bias before weighting and buffering out-of-order multi-group outputs
/// until earlier routed experts arrive.
#[allow(clippy::too_many_arguments)]
fn accumulate_down_step(
    dst: &mut [f32],
    h: usize,
    routed: &[(usize, f32)],
    down_bias: Option<&[f32]>,
    step_indices: &[usize],
    step_outs: &mut [f32],
    next_acc: &mut usize,
    pending_outs: &mut Vec<f32>,
    pending_ready: &mut [bool],
) {
    for (j, &r) in step_indices.iter().enumerate() {
        let out_j = &mut step_outs[j * h..(j + 1) * h];
        if let Some(down_bias) = down_bias {
            let eid = routed[r].0;
            crate::host_simd::add_inplace(out_j, &down_bias[eid * h..(eid + 1) * h]);
        }
        if r == *next_acc {
            crate::host_simd::axpy_inplace(&mut dst[..h], out_j, routed[r].1);
            *next_acc += 1;
            while *next_acc < routed.len() && pending_ready[*next_acc] {
                let pr = *next_acc;
                let pout = &pending_outs[pr * h..(pr + 1) * h];
                crate::host_simd::axpy_inplace(&mut dst[..h], pout, routed[pr].1);
                pending_ready[pr] = false;
                *next_acc += 1;
            }
        } else {
            let need = routed.len() * h;
            if pending_outs.len() < need {
                pending_outs.resize(need, 0.0);
            }
            pending_outs[r * h..(r + 1) * h].copy_from_slice(out_j);
            pending_ready[r] = true;
        }
    }
}

// ============================================================================
// Whole layer
// ============================================================================

/// The expert every token runs through, a static projection pair like a dense MLP.
struct SharedExpert {
    up: SharedExpertUp,
    down_proj: ShardedProj,
    down_smooth_inv: Option<Vec<f32>>,
    /// Optional scalar gate `[hidden_size]`: multiplies the shared output by `sigmoid(dot(x, gate))`.
    gate: Option<Vec<f32>>,
}

enum SharedExpertUp {
    SwiGlu(MlpGateUp),
    Relu2(ShardedProj),
}

impl SharedExpert {
    /// Run `rows` prompt rows from the rotated hidden states `xn_rot` into `dst`, up to the gate.
    /// `up_buf` and `act_buf` hold exactly `rows` rows.
    #[allow(clippy::too_many_arguments)]
    fn run_rows<const TRACE: bool>(
        &self,
        activation: MoeActivation,
        rows: usize,
        xn_rot: &[f32],
        hadamard_blk: usize,
        backend: &PackBackend,
        dev: Option<&Arc<dyn Npu40Device>>,
        mut io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        up_buf: &mut [f32],
        act_buf: &mut [f32],
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        let inter = act_buf.len() / rows;
        let mut run = |proj: &ShardedProj, x: &[f32], out: &mut [f32]| {
            run_proj_rows::<TRACE>(
                proj,
                rows,
                x,
                backend,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                out,
                npu_ns,
                timer,
            )
        };
        let prep = |act: &mut [f32]| {
            apply_prep_inplace_timed(act, hadamard_blk, self.down_smooth_inv.as_deref(), timer);
        };
        match &self.up {
            SharedExpertUp::SwiGlu(MlpGateUp::Fused(gu)) | SharedExpertUp::Relu2(gu) => {
                run(gu, xn_rot, up_buf)?;
                let up_rows = up_buf.chunks_exact_mut(activation.up_width(inter));
                PhaseTimer::measure(timer, Phase::OtherHost, || {
                    for (up, act) in up_rows.zip(act_buf.chunks_exact_mut(inter)) {
                        activation.apply(up, act);
                        prep(act);
                    }
                });
            }
            SharedExpertUp::SwiGlu(MlpGateUp::Separate { gate, up }) => {
                let (gates, ups) = up_buf.split_at_mut(rows * inter);
                run(gate, xn_rot, gates)?;
                run(up, xn_rot, ups)?;
                PhaseTimer::measure(timer, Phase::OtherHost, || {
                    for ((gate, up), act) in gates
                        .chunks_exact(inter)
                        .zip(ups.chunks_exact(inter))
                        .zip(act_buf.chunks_exact_mut(inter))
                    {
                        crate::host_simd::silu_mul_into(gate, up, act);
                        prep(act);
                    }
                });
            }
        }
        run(&self.down_proj, act_buf, dst)
    }
}

/// A loaded MoE layer.
pub(crate) struct MoeLayerDispatch {
    layer_idx: usize,
    dims: MoeDims,
    router: MoeRouter,
    activation: MoeActivation,
    bias: Option<ExpertBias>,
    shared: Option<SharedExpert>,
    up_bank: MoeExpertBank,
    down_bank: MoeExpertBank,
    chains_enabled: bool,
    /// See [`MoeLayerDispatch::use_row_batches`].
    row_batches: bool,
}

/// Host buffers of the expert programs for several prompt rows.
#[derive(Default)]
struct RowBatchScratch {
    input: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    output: Vec<f32>,
    quant: Vec<u8>,
}

/// Index in [`BATCH_WIDTHS`] of the program for the next rows of an expert, `None` for its one-row
/// program. `available` tells which widths the expert has. Full batches of 8 come first, then the
/// narrowest program that holds the rest.
fn expert_batch_index(rows_left: usize, available: [bool; 2]) -> Option<usize> {
    let [m4, m8] = available;
    match rows_left {
        ..=1 => None,
        5.. if m8 => Some(1),
        _ if m4 => Some(0),
        _ if m8 => Some(1),
        _ => None,
    }
}

/// Host buffers [`MoeLayerDispatch::forward_token_with_pool`] reuses from layer to layer.
pub(crate) struct MoeScratch {
    routed: Vec<(usize, f32)>,
    router_scores: Vec<(f32, f32)>,
    router_top: Vec<(usize, f32, f32)>,
    router_norm: Vec<f32>,
    router_logits: Vec<f32>,
    /// The hidden state with [`MoeActivation::padded`] zeros, empty where none are needed.
    up_in: Vec<f32>,
    up_bufs: [Vec<f32>; 2],
    act_bufs: Vec<f32>,
    expert_outs: [Vec<f32>; 2],
    shared_up_buf: Vec<f32>,
    shared_act_buf: Vec<f32>,
    plan_keys: Vec<(usize, u32, bool, usize)>,
    step_routed: Vec<usize>,
    steps: Vec<DispatchStep>,
    pending_outs: Vec<f32>,
    pending_ready: Vec<bool>,
    row_batch: RowBatchScratch,
    /// Expert calls of [`MoeLayerDispatch::forward_block`], summed until the runner resets them.
    pub(crate) prefill_stats: MoePrefillStats,
}

impl MoeScratch {
    pub(crate) fn new(dims: MoeDims) -> Self {
        Self::with_activation(dims, MoeActivation::SwiGlu)
    }

    pub(crate) fn new_clamped_glu(dims: MoeDims) -> Self {
        Self::with_activation(dims, MoeActivation::ClampedGlu)
    }

    pub(crate) fn new_gemma4(dims: MoeDims) -> Self {
        let mut sc = Self::with_activation(dims, MoeActivation::GeluTanh);
        sc.router_norm = vec![0.0; dims.hidden];
        sc.router_logits = vec![0.0; dims.num_experts];
        sc
    }

    pub(crate) fn new_relu2(dims: MoeDims) -> Self {
        Self::with_activation(dims, MoeActivation::Relu2)
    }

    fn with_activation(dims: MoeDims, activation: MoeActivation) -> Self {
        let up_width = activation.up_width(dims.inter);
        let act_stride = activation.padded(dims.inter);
        Self {
            routed: Vec::with_capacity(dims.top_k),
            router_scores: Vec::with_capacity(dims.num_experts),
            router_top: Vec::with_capacity(dims.top_k),
            router_norm: Vec::new(),
            router_logits: Vec::new(),
            up_in: match activation.padded(dims.hidden) {
                n if n > dims.hidden => vec![0.0; n],
                _ => Vec::new(),
            },
            up_bufs: [vec![0.0; up_width], vec![0.0; up_width]],
            act_bufs: vec![0.0; dims.top_k * act_stride],
            expert_outs: [vec![0.0; dims.hidden], vec![0.0; dims.hidden]],
            shared_up_buf: vec![0.0; activation.up_width(dims.shared_inter)],
            shared_act_buf: vec![0.0; dims.shared_inter],
            plan_keys: Vec::with_capacity(dims.top_k),
            step_routed: Vec::with_capacity(dims.top_k),
            steps: Vec::with_capacity(dims.top_k),
            pending_outs: Vec::new(),
            pending_ready: Vec::with_capacity(dims.top_k),
            row_batch: RowBatchScratch::default(),
            prefill_stats: MoePrefillStats::default(),
        }
    }
}

impl MoeLayerDispatch {
    /// Place a checked layer: the shared expert, then the up and the down experts.
    pub(crate) fn load(
        reader: &N40PackArchive,
        plan: MoeLayerPlan,
        backend: &PackBackend,
        dev: Option<&Arc<dyn Npu40Device>>,
        alloc: &mut BankAllocator,
        io: Option<&SharedIoArena>,
        shared_io: bool,
    ) -> Result<Self> {
        Self::load_with_placement(
            reader, None, plan, backend, dev, alloc, io, shared_io, 0, None,
        )
    }

    /// Place a checked layer with an optional per-expert fixed vs streamed placement.
    ///
    /// When `placement` is `None`, allocation order and uploaded bytes match the unbudgeted load
    /// identically. Passing `archive = Some(...)` lets streamed experts read directly from the
    /// memory-mapped pack without holding a second copy in host memory.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_with_placement(
        reader: &N40PackArchive,
        archive: Option<&Arc<N40PackArchive>>,
        mut plan: MoeLayerPlan,
        backend: &PackBackend,
        dev: Option<&Arc<dyn Npu40Device>>,
        alloc: &mut BankAllocator,
        io: Option<&SharedIoArena>,
        shared_io: bool,
        layer_idx: usize,
        placement: Option<&LayerExpertPlacement>,
    ) -> Result<Self> {
        let chains_enabled = moe_chain_enabled();
        if !chains_enabled {
            for g in plan.up.groups.iter_mut().chain(&mut plan.down.groups) {
                g.chains.clear();
            }
        }
        let (h, si) = (plan.dims.hidden, plan.dims.shared_inter);
        let mut proj = |role: &str, k: usize, n: usize| -> Result<ShardedProj> {
            let name = format!("{}_{role}", plan.prefix);
            let p = load_sharded_proj(reader, &name, backend, dev, alloc, io, shared_io)?;
            p.validate_dims(k, n, &name)?;
            Ok(p)
        };
        let shared = if si == 0 {
            None
        } else {
            let up = match plan.activation {
                MoeActivation::SwiGlu => {
                    let gate_up = if has_proj_entry(
                        reader,
                        &format!("{}_shared_gate_up_proj", plan.prefix),
                    ) {
                        MlpGateUp::Fused(proj("shared_gate_up_proj", h, 2 * si)?)
                    } else {
                        MlpGateUp::Separate {
                            gate: proj("shared_gate_proj", h, si)?,
                            up: proj("shared_up_proj", h, si)?,
                        }
                    };
                    SharedExpertUp::SwiGlu(gate_up)
                }
                MoeActivation::Relu2 => SharedExpertUp::Relu2(proj("shared_up_proj", h, si)?),
                MoeActivation::ClampedGlu
                | MoeActivation::GeluTanh
                | MoeActivation::SwiGluSoftcap { .. } => {
                    return Err(invalid(format!(
                        "{}: a shared expert is not supported for this model",
                        plan.prefix
                    )));
                }
            };
            Some(SharedExpert {
                up,
                down_proj: proj("shared_down_proj", si, h)?,
                down_smooth_inv: plan.shared_down_smooth_inv,
                gate: plan.shared_gate,
            })
        };
        Ok(Self {
            layer_idx,
            dims: plan.dims,
            router: plan.router,
            activation: plan.activation,
            bias: plan.bias,
            shared,
            up_bank: MoeExpertBank::load_with_placement(
                reader,
                archive,
                plan.up,
                backend,
                dev,
                alloc,
                io,
                true,
                placement,
                plan.dims.top_k,
            )?,
            down_bank: MoeExpertBank::load_with_placement(
                reader,
                archive,
                plan.down,
                backend,
                dev,
                alloc,
                io,
                false,
                placement,
                plan.dims.top_k,
            )?,
            chains_enabled,
            row_batches: false,
        })
    }

    /// Let [`Self::forward_block`] run the shared expert and the routed experts for several rows at
    /// once where the pack has programs for that. Off after loading.
    pub(crate) fn use_row_batches(&mut self, on: bool) {
        self.row_batches = on;
    }

    pub(crate) fn router_weights(&self) -> &[f32] {
        &self.router.weight
    }

    pub(crate) fn has_row_batches(&self) -> bool {
        self.up_bank
            .groups
            .iter()
            .chain(&self.down_bank.groups)
            .all(|group| group.batched.iter().all(Option::is_some))
    }

    pub(crate) fn has_shared_row_batch(&self, rows: usize) -> bool {
        self.shared.as_ref().is_none_or(|shared| {
            let wide = |p: &ShardedProj| p.has_batched_variant_for(rows);
            let up = match &shared.up {
                SharedExpertUp::SwiGlu(MlpGateUp::Fused(p)) | SharedExpertUp::Relu2(p) => wide(p),
                SharedExpertUp::SwiGlu(MlpGateUp::Separate { gate, up }) => wide(gate) && wide(up),
            };
            up && wide(&shared.down_proj)
        })
    }

    /// Give the experts' programs for several prompt rows their own slots in card memory. Call it
    /// after the rest of the model is placed and before [`Self::place_programs`], which takes what
    /// is left.
    ///
    /// All layers keep to one-row expert programs if experts are streamed, if the card doesn't
    /// report enough free memory for all slots and [`BATCH_FREE_DDR`], or if a slot fits in no
    /// bank.
    pub(crate) fn place_row_batches<'a>(
        layers: impl Iterator<Item = &'a mut Self>,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&SharedIoArena>,
        alloc: &mut BankAllocator,
    ) -> Result<bool> {
        let (Some(dev), Some(io)) = (dev, io) else {
            return Ok(true);
        };
        let mut groups: Vec<_> = layers
            .flat_map(|l| l.up_bank.groups.iter_mut().chain(&mut l.down_bank.groups))
            .filter(|g| g.has_batches())
            .collect();
        if groups.is_empty() {
            return Ok(true);
        }
        let need = groups
            .iter()
            .flat_map(|g| g.batched.iter().flatten())
            .map(|t| BankAllocator::aligned_span(t.inst_bytes))
            .sum::<Result<u64>>()?;
        let streamed = |g: &MoeExpertGroup| {
            g.fixed_flags
                .as_ref()
                .is_some_and(|flags| flags.contains(&false))
        };
        let mut slots = Vec::new();
        let mut refusal = if groups.iter().any(|g| streamed(g)) {
            Some("the expert budget streams experts".into())
        } else {
            match dev.fast_info() {
                Err(e) => Some(format!("free DDR query failed: {e}")),
                Ok(None) => Some("driver did not report free DDR".into()),
                Ok(Some(info)) if info.ddr_free_bytes.saturating_sub(need) < BATCH_FREE_DDR => {
                    Some(format!(
                        "{} B free, batched expert slots need {need} B plus a 128 MiB reserve",
                        info.ddr_free_bytes
                    ))
                }
                Ok(Some(_)) => None,
            }
        };
        if refusal.is_none() {
            for tmpl in groups.iter().flat_map(|g| g.batched.iter().flatten()) {
                let slot = (0..alloc.num_banks())
                    .find_map(|b| Some((b, alloc.alloc_spare(dev, b, tmpl.inst_bytes)?)));
                let Some(slot) = slot else {
                    refusal = Some(format!(
                        "no bank has room for a slot of {} B",
                        tmpl.inst_bytes
                    ));
                    break;
                };
                slots.push(slot);
            }
        }
        if let Some(reason) = refusal {
            for (bank, slot) in slots.into_iter().rev() {
                alloc.give_back(bank, slot);
            }
            eprintln!("  [pack-llm] using one-row expert programs ({reason})");
            for group in groups {
                group.batched = [None, None];
            }
            return Ok(false);
        }
        let mut slots = slots.into_iter().map(|(_, slot)| slot);
        for group in &mut groups {
            group.load_batches(&mut slots, dev, io, alloc)?;
        }
        Ok(true)
    }

    /// Refuse to start a block if a program for several rows has no slot.
    fn check_batch_slots(&self) -> Result<()> {
        for group in self.up_bank.groups.iter().chain(&self.down_bank.groups) {
            if let ExpertStore::Device(store) = &group.store {
                for (tmpl, slot) in group.batched.iter().zip(&store.batched) {
                    if let (Some(tmpl), None) = (tmpl, slot) {
                        return Err(missing_batch_slot(tmpl));
                    }
                }
            }
        }
        Ok(())
    }

    /// Which [`BATCH_WIDTHS`] an expert has for both projections.
    fn expert_batch_widths(&self, eid: usize) -> [bool; 2] {
        match (
            self.up_bank.fixed_group(eid),
            self.down_bank.fixed_group(eid),
        ) {
            (Some(up), Some(down)) if self.row_batches => {
                std::array::from_fn(|i| up.batched[i].is_some() && down.batched[i].is_some())
            }
            _ => [false; 2],
        }
    }

    /// Call it after a prompt read with [`Self::use_row_batches`]. Each group gets back the one-row
    /// program that reading row by row would have left, in at most one upload.
    pub(crate) fn restore_decode_programs(
        &mut self,
        dev: &dyn Npu40Device,
        io: &mut SharedIoArena,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        for group in self
            .up_bank
            .groups
            .iter_mut()
            .chain(&mut self.down_bank.groups)
        {
            group.restore_last_prompt_expert(dev, io, timer)?;
        }
        Ok(())
    }

    /// Run the prompt rows `uses` (`(row, position in the row's top-k)`) of one expert through its
    /// programs for `BATCH_WIDTHS[idx]` rows and write the results to their places in
    /// `row_expert_outs`.
    #[allow(clippy::too_many_arguments)]
    fn run_expert_rows(
        &mut self,
        eid: usize,
        idx: usize,
        uses: &[(usize, usize)],
        xn_rot_rows: &[f32],
        hadamard_blk: usize,
        dev: Option<&Arc<dyn Npu40Device>>,
        mut io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        sc: &mut RowBatchScratch,
        row_expert_outs: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        let MoeDims {
            hidden: h,
            inter,
            top_k,
            ..
        } = self.dims;
        let rows = uses.len();
        let up_width = self.activation.up_width(inter);
        // The inputs of a projection may be padded with zeros.
        let up_k = self.up_bank.groups[self.up_bank.expert_map[eid].0].tmpl.k;
        let down_k = self.down_bank.groups[self.down_bank.expert_map[eid].0]
            .tmpl
            .k;
        for (buf, len) in [
            (&mut sc.input, rows * up_k),
            (&mut sc.up, rows * up_width),
            (&mut sc.act, rows * down_k),
            (&mut sc.output, rows * h),
        ] {
            buf.clear();
            buf.resize(len, 0.0);
        }
        for (x, &(r, _)) in sc.input.chunks_exact_mut(up_k).zip(uses) {
            x[..h].copy_from_slice(&xn_rot_rows[r * h..(r + 1) * h]);
        }
        self.up_bank.dispatch_expert_rows(
            eid,
            idx,
            rows,
            &sc.input,
            &mut sc.quant,
            dev,
            io.as_deref_mut(),
            timeout_ms,
            &mut sc.up,
            npu_ns,
            timer,
        )?;
        PhaseTimer::measure(timer, Phase::OtherHost, || {
            let ups = sc.up.chunks_exact_mut(up_width);
            for (up, act) in ups.zip(sc.act.chunks_exact_mut(down_k)) {
                if let Some(bias) = &self.bias {
                    let bias = &bias.up[eid * up_width..(eid + 1) * up_width];
                    crate::host_simd::add_inplace(up, bias);
                }
                let act = &mut act[..inter];
                self.activation.apply(up, act);
                if hadamard_blk > 1 {
                    PhaseTimer::measure(timer, Phase::Hadamard, || {
                        fwht_blocks_inplace(act, hadamard_blk);
                    });
                }
            }
        });
        self.down_bank.dispatch_expert_rows(
            eid,
            idx,
            rows,
            &sc.act,
            &mut sc.quant,
            dev,
            io,
            timeout_ms,
            &mut sc.output,
            npu_ns,
            timer,
        )?;
        PhaseTimer::measure(timer, Phase::OtherHost, || {
            for (out, &(r, k_idx)) in sc.output.chunks_exact_mut(h).zip(uses) {
                if let Some(bias) = &self.bias {
                    crate::host_simd::add_inplace(out, &bias.down[eid * h..(eid + 1) * h]);
                }
                let at = (r * top_k + k_idx) * h;
                row_expert_outs[at..at + h].copy_from_slice(out);
            }
        });
        Ok(())
    }

    /// Borrow host weight and parameter slices for streamed expert `eid` (directly from the
    /// memory-mapped pack when uncompressed and contiguous).
    pub(crate) fn host_expert_payload(&self, eid: usize) -> Result<HostExpertPayload<'_>> {
        let (up_weg, up_prm) = self.up_bank.host_expert(eid)?;
        let (down_weg, down_prm) = self.down_bank.host_expert(eid)?;
        Ok(HostExpertPayload {
            up_weg,
            up_prm,
            down_weg,
            down_prm,
        })
    }

    #[cfg(test)]
    pub(crate) fn all_streamed_mmap_backed(&self) -> bool {
        self.up_bank
            .groups
            .iter()
            .chain(&self.down_bank.groups)
            .all(MoeExpertGroup::is_mmap_backed)
    }

    pub(crate) fn report_input_reuse<'a>(layers: impl Iterator<Item = &'a Self>) {
        let mut total = InputReuseSummary::default();
        for layer in layers {
            let one = &layer.up_bank.input_reuse;
            total.templates_proven += one.templates_proven;
            total.templates_unproven += one.templates_unproven;
            total.experts_proven += one.experts_proven;
            total.experts_unproven += one.experts_unproven;
            if total.first_refusal.is_none() {
                total.first_refusal.clone_from(&one.first_refusal);
            }
        }
        if total.templates_proven + total.templates_unproven > 0 {
            eprintln!(
                "  [pack-llm] MoE up input reuse: templates {} proven, {} unproven; experts {} proven, {} unproven",
                total.templates_proven,
                total.templates_unproven,
                total.experts_proven,
                total.experts_unproven,
            );
            if let Some(reason) = total.first_refusal {
                eprintln!("  [pack-llm] MoE up input reuse first refusal: {reason}");
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn has_shared_gate(&self) -> bool {
        self.shared.as_ref().is_some_and(|s| s.gate.is_some())
    }

    pub(crate) fn shutdown(&mut self) -> Result<()> {
        let mut first_err = None;
        for group in self
            .up_bank
            .groups
            .iter_mut()
            .chain(&mut self.down_bank.groups)
        {
            if let ExpertStore::Device(store) = &mut group.store {
                if let Some(image) = store.program.as_mut().and_then(|p| p.inst.as_mut())
                    && let Err(err) = image.try_unpin()
                {
                    first_err.get_or_insert_with(|| {
                        invalid(format!(
                            "{}: expert slot image unpin failed: {err}",
                            group.tmpl.name
                        ))
                    });
                }
                for batch in store.batched.iter_mut().flatten() {
                    if let Some(image) = batch.program.as_mut().and_then(|p| p.inst.as_mut())
                        && let Err(err) = image.try_unpin()
                    {
                        first_err.get_or_insert_with(|| {
                            invalid(format!(
                                "{}: expert batch image unpin failed: {err}",
                                group.tmpl.name
                            ))
                        });
                    }
                }
                for chain in &mut store.chains {
                    if let Some(image) = chain.program.as_mut().and_then(|p| p.inst.as_mut())
                        && let Err(err) = image.try_unpin()
                    {
                        first_err.get_or_insert_with(|| {
                            invalid(format!(
                                "{}: expert chain image unpin failed: {err}",
                                chain.tmpl.name
                            ))
                        });
                    }
                }
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    /// Run one token: `xn_raw` is the normalized hidden state for the router and `xn_rot` the
    /// same state after the pack's Hadamard rotation, for the projections. Writes the shared
    /// expert's output plus the weighted sum of the selected experts to `dst[..H]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_token<const TRACE: bool>(
        &mut self,
        xn_raw: &[f32],
        xn_rot: &[f32],
        hadamard_blk: usize,
        backend: &PackBackend,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        sc: &mut MoeScratch,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        self.forward_token_with_pool::<TRACE>(
            xn_raw,
            xn_rot,
            hadamard_blk,
            backend,
            dev,
            io,
            timeout_ms,
            sc,
            dst,
            npu_ns,
            timer,
            None,
        )
    }

    /// Run one token with an optional [`ExpertStreamPool`]. When `pool` is `Some`,
    /// missing streamed experts for this token are copied into pinned pool slots after Stage 1
    /// finishes (while no program runs on the card) and unpinned after Stage 4 finishes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_token_with_pool<const TRACE: bool>(
        &mut self,
        xn_raw: &[f32],
        xn_rot: &[f32],
        hadamard_blk: usize,
        backend: &PackBackend,
        dev: Option<&Arc<dyn Npu40Device>>,
        mut io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        sc: &mut MoeScratch,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
        mut pool: Option<&mut ExpertStreamPool>,
    ) -> Result<()> {
        let layer_idx = self.layer_idx;
        let MoeDims {
            hidden: h,
            inter,
            shared_inter: si,
            ..
        } = self.dims;
        let activation = self.activation;
        let bias = self.bias.as_ref();
        let down_bias = bias.map(|b| b.down.as_slice());
        let act_stride = activation.padded(inter);
        let router = &self.router;
        let shared = self.shared.as_ref();
        let up_bank = &mut self.up_bank;
        let down_bank = &mut self.down_bank;
        let chains_enabled = self.chains_enabled;

        let MoeScratch {
            routed,
            router_scores,
            router_top,
            router_norm,
            router_logits,
            up_in,
            up_bufs,
            act_bufs,
            expert_outs,
            shared_up_buf,
            shared_act_buf,
            plan_keys,
            step_routed,
            steps,
            pending_outs,
            pending_ready,
            ..
        } = sc;

        let routed_up_in = if up_in.is_empty() {
            xn_rot
        } else {
            up_in[..h].copy_from_slice(&xn_rot[..h]);
            up_in.as_slice()
        };

        // Stage 1: shared up projection, overlapping the host router and input norm scan while
        // the NPU executes shared up. Without a shared expert, run both immediately.
        let mut xn_rot_norms: Option<InputNorms> = None;
        if let Some(shared) = shared {
            let mut route_work = || -> Result<()> {
                PhaseTimer::measure(timer, Phase::Router, || {
                    router.route_into_with_buffers(
                        xn_raw,
                        router_scores,
                        router_top,
                        router_norm,
                        router_logits,
                        routed,
                    );
                });
                PhaseTimer::measure(timer, Phase::OtherHost, || {
                    xn_rot_norms = Some(InputNorms::of(&xn_rot[..h]));
                });
                Ok(())
            };
            match &shared.up {
                SharedExpertUp::SwiGlu(MlpGateUp::Fused(gu)) | SharedExpertUp::Relu2(gu) => {
                    run_sharded_proj_timed_with_host::<TRACE>(
                        gu,
                        xn_rot,
                        backend,
                        dev,
                        io.as_deref_mut(),
                        timeout_ms,
                        shared_up_buf,
                        npu_ns,
                        timer,
                        Some(&mut route_work),
                    )?;
                }
                SharedExpertUp::SwiGlu(MlpGateUp::Separate { gate, up }) => {
                    run_sharded_proj_timed_with_host::<TRACE>(
                        gate,
                        xn_rot,
                        backend,
                        dev,
                        io.as_deref_mut(),
                        timeout_ms,
                        &mut shared_up_buf[..si],
                        npu_ns,
                        timer,
                        Some(&mut route_work),
                    )?;
                    run_sharded_proj_timed::<TRACE>(
                        up,
                        xn_rot,
                        backend,
                        dev,
                        io.as_deref_mut(),
                        timeout_ms,
                        &mut shared_up_buf[si..],
                        npu_ns,
                        timer,
                    )?;
                }
            }
        } else {
            dst[..h].fill(0.0);
            PhaseTimer::measure(timer, Phase::Router, || {
                router.route_into_with_buffers(
                    xn_raw,
                    router_scores,
                    router_top,
                    router_norm,
                    router_logits,
                    routed,
                );
            });
            PhaseTimer::measure(timer, Phase::OtherHost, || {
                xn_rot_norms = Some(InputNorms::of(&xn_rot[..h]));
            });
        }

        // Stage 1.5: Stage 1 is complete (no program runs on the card). Copy any missing streamed
        // experts into pinned DDR slots before dispatching routed experts.
        let routed: &[(usize, f32)] = routed;
        let mut prepared_pool = false;
        if let Some(p) = pool.as_deref_mut() {
            let mut fixed_hits = 0u64;
            let mut streamed: Vec<usize> = Vec::new();
            for &(eid, _) in routed {
                if up_bank.is_expert_fixed(eid) && down_bank.is_expert_fixed(eid) {
                    fixed_hits += 1;
                } else if !streamed.contains(&eid) {
                    streamed.push(eid);
                }
            }
            if fixed_hits > 0 {
                p.record_fixed_hits(fixed_hits);
            }
            if !streamed.is_empty() {
                let up_ref = &*up_bank;
                let down_ref = &*down_bank;
                p.prepare_layer_experts(
                    layer_idx,
                    &streamed,
                    |eid| {
                        let (up_weg, up_prm) = up_ref.host_expert(eid)?;
                        let (down_weg, down_prm) = down_ref.host_expert(eid)?;
                        Ok(HostExpertPayload {
                            up_weg,
                            up_prm,
                            down_weg,
                            down_prm,
                        })
                    },
                    io.as_deref_mut(),
                )?;
                prepared_pool = true;
            }
        }

        // Stages 2-4 run with this layer's streamed experts pinned; always unpin on exit.
        let run_result = (|| -> Result<()> {
            let pool_ref = pool.as_deref();

            // Stage 2: run all routed experts' up projections back-to-back, grouping runs of the
            // same group and quantized input scale into chains of 4, then 2, then singles when
            // enabled. Overlap the shared expert's activation/prep behind step 0, and each
            // previous step's activations and FWHT behind the next step.
            let k = routed.len();
            let up_width = activation.up_width(inter);
            plan_bank_steps(
                routed,
                up_bank,
                chains_enabled,
                xn_rot_norms,
                plan_keys,
                step_routed,
                steps,
            );
            let max_up_chain = steps.iter().map(|s| s.len).max().unwrap_or(1);
            let need_up = max_up_chain * up_width;
            if up_bufs[0].len() < need_up {
                up_bufs[0].resize(need_up, 0.0);
                up_bufs[1].resize(need_up, 0.0);
            }
            let n_up_steps = steps.len();
            let mut staged_up_input: Option<StagedInputKey> = None;
            for s in 0..n_up_steps {
                let step = steps[s];
                let cur_indices = &step_routed[step.start..step.start + step.len];
                let keep_input =
                    s + 1 < n_up_steps && (up_bank.lanes.enabled() || steps[s + 1].len == 1);
                let [up0, up1] = &mut *up_bufs;
                let (prev_up, cur_up) = if s.is_multiple_of(2) {
                    (up1.as_mut_slice(), &mut up0[..step.len * up_width])
                } else {
                    (up0.as_mut_slice(), &mut up1[..step.len * up_width])
                };
                let mut run_up_step = |staged_in: Option<StagedInputKey>,
                                       host_work: Option<&mut dyn FnMut()>|
                 -> Result<Option<StagedInputKey>> {
                    if step.len == 1 {
                        let eid = routed[cur_indices[0]].0;
                        up_bank.dispatch_expert_with_pool(
                            layer_idx,
                            BankKind::Up,
                            eid,
                            routed_up_in,
                            xn_rot_norms,
                            staged_in,
                            keep_input,
                            dev,
                            io.as_deref_mut(),
                            timeout_ms,
                            cur_up,
                            npu_ns,
                            timer,
                            host_work,
                            pool_ref,
                            false,
                        )
                    } else if up_bank.lanes.enabled() {
                        up_bank.dispatch_group(
                            layer_idx,
                            BankKind::Up,
                            routed,
                            cur_indices,
                            routed_up_in,
                            0,
                            xn_rot_norms,
                            staged_in,
                            keep_input,
                            dev,
                            io.as_deref_mut(),
                            timeout_ms,
                            cur_up,
                            npu_ns,
                            timer,
                            host_work,
                            None,
                        )
                    } else {
                        let eids: Vec<usize> = cur_indices.iter().map(|&r| routed[r].0).collect();
                        up_bank.dispatch_chain_with(
                            step.group,
                            &eids,
                            &[routed_up_in],
                            xn_rot_norms,
                            dev,
                            io.as_deref_mut(),
                            timeout_ms,
                            cur_up,
                            npu_ns,
                            timer,
                            host_work,
                        )?;
                        Ok(None)
                    }
                };
                staged_up_input = if s == 0 {
                    if let Some(shared) = shared {
                        let mut prep_shared = || {
                            PhaseTimer::measure(timer, Phase::OtherHost, || {
                                activation.apply(shared_up_buf, shared_act_buf);
                                apply_prep_inplace_timed(
                                    shared_act_buf,
                                    hadamard_blk,
                                    shared.down_smooth_inv.as_deref(),
                                    timer,
                                );
                            });
                        };
                        run_up_step(staged_up_input, Some(&mut prep_shared))?
                    } else {
                        run_up_step(staged_up_input, None)?
                    }
                } else {
                    let prev_step = steps[s - 1];
                    let prev_indices =
                        &step_routed[prev_step.start..prev_step.start + prev_step.len];
                    let mut act_prev = || {
                        PhaseTimer::measure(timer, Phase::OtherHost, || {
                            for (j, &r) in prev_indices.iter().enumerate() {
                                let up_slice = &mut prev_up[j * up_width..(j + 1) * up_width];
                                if let Some(bias) = bias {
                                    let eid = routed[r].0;
                                    crate::host_simd::add_inplace(
                                        up_slice,
                                        &bias.up[eid * up_width..(eid + 1) * up_width],
                                    );
                                }
                                let act_dst = &mut act_bufs[r * act_stride..r * act_stride + inter];
                                activation.apply(up_slice, act_dst);
                                if hadamard_blk > 1 {
                                    PhaseTimer::measure(timer, Phase::Hadamard, || {
                                        fwht_blocks_inplace(act_dst, hadamard_blk);
                                    });
                                }
                            }
                        });
                    };
                    run_up_step(staged_up_input, Some(&mut act_prev))?
                };
            }

            // Stage 3: shared down projection (writing `dst[..h]`), overlapping the last up step's
            // activations and FWHT. Without a shared expert, compute them inline.
            debug_assert!(k > 0, "MoeRouter enforces top_k > 0");
            if n_up_steps > 0 {
                let last_step = steps[n_up_steps - 1];
                let last_indices = &step_routed[last_step.start..last_step.start + last_step.len];
                let last_up = &mut up_bufs[(n_up_steps - 1) % 2][..last_step.len * up_width];
                let mut act_last = || -> Result<()> {
                    PhaseTimer::measure(timer, Phase::OtherHost, || {
                        for (j, &r) in last_indices.iter().enumerate() {
                            let up_slice = &mut last_up[j * up_width..(j + 1) * up_width];
                            if let Some(bias) = bias {
                                let eid = routed[r].0;
                                crate::host_simd::add_inplace(
                                    up_slice,
                                    &bias.up[eid * up_width..(eid + 1) * up_width],
                                );
                            }
                            let act_dst = &mut act_bufs[r * act_stride..r * act_stride + inter];
                            activation.apply(up_slice, act_dst);
                            if hadamard_blk > 1 {
                                PhaseTimer::measure(timer, Phase::Hadamard, || {
                                    fwht_blocks_inplace(act_dst, hadamard_blk);
                                });
                            }
                        }
                    });
                    Ok(())
                };
                if let Some(shared) = shared {
                    run_sharded_proj_timed_with_host::<TRACE>(
                        &shared.down_proj,
                        shared_act_buf,
                        backend,
                        dev,
                        io.as_deref_mut(),
                        timeout_ms,
                        &mut dst[..h],
                        npu_ns,
                        timer,
                        Some(&mut act_last),
                    )?;
                    if let Some(ref sg_w) = shared.gate {
                        PhaseTimer::measure(timer, Phase::OtherHost, || {
                            let g = sigmoid_f32(crate::host_simd::dot_f32(&xn_raw[..h], sg_w));
                            crate::host_simd::scale_inplace(&mut dst[..h], g);
                        });
                    }
                } else {
                    act_last()?;
                }
            }

            // Stage 4: run every routed expert's down projection (chained by group when enabled),
            // overlapping the previous step's weighted accumulation into `dst[..h]` behind the next
            // down dispatch while keeping the addition order identical to `sc.routed` bit-for-bit.
            plan_bank_steps(
                routed,
                down_bank,
                chains_enabled,
                None,
                plan_keys,
                step_routed,
                steps,
            );
            pending_ready.clear();
            pending_ready.resize(k, false);
            if down_bank.lanes.enabled() {
                let mut sum = group_io::DownSum {
                    dst: &mut dst[..h],
                    bias: down_bias,
                    next: 0,
                    pending: pending_outs,
                    ready: pending_ready,
                };
                for step in steps.iter() {
                    let indices = &step_routed[step.start..step.start + step.len];
                    down_bank.dispatch_group(
                        layer_idx,
                        BankKind::Down,
                        routed,
                        indices,
                        act_bufs,
                        act_stride,
                        None,
                        None,
                        false,
                        dev,
                        io.as_deref_mut(),
                        timeout_ms,
                        &mut expert_outs[0][..h],
                        npu_ns,
                        timer,
                        None,
                        Some(&mut sum),
                    )?;
                }
                debug_assert_eq!(sum.next, k);
                return Ok(());
            }
            let max_down_chain = steps.iter().map(|s| s.len).max().unwrap_or(1);
            let need_down = max_down_chain * h;
            if expert_outs[0].len() < need_down {
                expert_outs[0].resize(need_down, 0.0);
                expert_outs[1].resize(need_down, 0.0);
            }
            let mut next_acc = 0usize;
            let n_down_steps = steps.len();
            for s in 0..n_down_steps {
                let step = steps[s];
                let cur_indices = &step_routed[step.start..step.start + step.len];
                let [out0, out1] = &mut *expert_outs;
                let (prev_out, cur_out) = if s.is_multiple_of(2) {
                    (out1.as_mut_slice(), &mut out0[..step.len * h])
                } else {
                    (out0.as_mut_slice(), &mut out1[..step.len * h])
                };
                let mut run_down_step = |host_work: Option<&mut dyn FnMut()>| -> Result<()> {
                    if step.len == 1 {
                        let r = cur_indices[0];
                        let eid = routed[r].0;
                        let act_in = &act_bufs[r * act_stride..(r + 1) * act_stride];
                        down_bank
                            .dispatch_expert_with_pool(
                                layer_idx,
                                BankKind::Down,
                                eid,
                                act_in,
                                None,
                                None,
                                false,
                                dev,
                                io.as_deref_mut(),
                                timeout_ms,
                                cur_out,
                                npu_ns,
                                timer,
                                host_work,
                                pool_ref,
                                false,
                            )
                            .map(|_| ())
                    } else {
                        let eids: Vec<usize> = cur_indices.iter().map(|&r| routed[r].0).collect();
                        let xs: Vec<&[f32]> = cur_indices
                            .iter()
                            .map(|&r| &act_bufs[r * act_stride..(r + 1) * act_stride])
                            .collect();
                        down_bank.dispatch_chain_with(
                            step.group,
                            &eids,
                            &xs,
                            None,
                            dev,
                            io.as_deref_mut(),
                            timeout_ms,
                            cur_out,
                            npu_ns,
                            timer,
                            host_work,
                        )
                    }
                };
                if s == 0 {
                    run_down_step(None)?;
                } else {
                    let prev_step = steps[s - 1];
                    let prev_indices =
                        &step_routed[prev_step.start..prev_step.start + prev_step.len];
                    let mut acc_prev = || {
                        PhaseTimer::measure(timer, Phase::OtherHost, || {
                            accumulate_down_step(
                                &mut dst[..h],
                                h,
                                routed,
                                down_bias,
                                prev_indices,
                                prev_out,
                                &mut next_acc,
                                pending_outs,
                                pending_ready,
                            );
                        });
                    };
                    run_down_step(Some(&mut acc_prev))?;
                }
            }
            if n_down_steps > 0 {
                let last_step = steps[n_down_steps - 1];
                let last_indices = &step_routed[last_step.start..last_step.start + last_step.len];
                let last_out = &mut expert_outs[(n_down_steps - 1) % 2][..last_step.len * h];
                PhaseTimer::measure(timer, Phase::OtherHost, || {
                    accumulate_down_step(
                        dst,
                        h,
                        routed,
                        down_bias,
                        last_indices,
                        last_out,
                        &mut next_acc,
                        pending_outs,
                        pending_ready,
                    );
                });
            }
            debug_assert_eq!(next_acc, k);
            Ok(())
        })();

        if prepared_pool && let Some(p) = pool {
            p.unpin_layer();
        }
        run_result
    }

    /// Run a block of `rows` (`1..=64`) prompt tokens through this MoE layer.
    ///
    /// When the block touches more streamed experts than `pool` has slots, streamed experts are
    /// loaded and dispatched across multiple rounds while no program runs on the card. Per-row
    /// weighted sums are accumulated in exact router order so results match
    /// [`Self::forward_token_with_pool`] bit-for-bit. That also holds for the programs for several
    /// rows, which run only after [`Self::use_row_batches`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_block<const TRACE: bool>(
        &mut self,
        rows: usize,
        token_base: usize,
        xn_raw_rows: &[f32],
        xn_rot_rows: &[f32],
        hadamard_blk: usize,
        backend: &PackBackend,
        dev: Option<&Arc<dyn Npu40Device>>,
        mut io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        sc: &mut MoeScratch,
        dst_rows: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
        mut pool: Option<&mut ExpertStreamPool>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let MoeDims {
            hidden: h,
            inter,
            num_experts,
            top_k,
            shared_inter: si,
        } = self.dims;
        let need = rows * h;
        if xn_raw_rows.len() < need || xn_rot_rows.len() < need || dst_rows.len() < need {
            return Err(invalid(format!(
                "MoE forward_block buffers too small for {rows} rows of hidden={h}"
            )));
        }
        if self.row_batches && rows > 1 {
            self.check_batch_slots()?;
        }

        let mut routed_rows: Vec<Vec<(usize, f32)>> = Vec::with_capacity(rows);
        let mut row_norms: Vec<InputNorms> = Vec::with_capacity(rows);
        let mut assignments: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_experts];
        for r in 0..rows {
            let xn_raw = &xn_raw_rows[r * h..(r + 1) * h];
            let xn_rot = &xn_rot_rows[r * h..(r + 1) * h];
            PhaseTimer::measure(timer, Phase::Router, || {
                self.router.route_into_with_buffers(
                    xn_raw,
                    &mut sc.router_scores,
                    &mut sc.router_top,
                    &mut sc.router_norm,
                    &mut sc.router_logits,
                    &mut sc.routed,
                );
            });
            for (k_idx, &(eid, _)) in sc.routed.iter().enumerate() {
                assignments[eid].push((r, k_idx));
            }
            routed_rows.push(sc.routed.clone());
            row_norms.push(InputNorms::of(xn_rot));
        }

        if let Some(ref shared) = self.shared {
            let step = if self.row_batches { rows } else { 1 };
            let mut up_buf = vec![0.0f32; step * self.activation.up_width(si)];
            let mut act_buf = vec![0.0f32; step * si];
            for r in (0..rows).step_by(step) {
                if TRACE && let Some(io) = io.as_deref_mut() {
                    io.set_dispatch_token(token_base + r);
                }
                let span = r * h..(r + step) * h;
                shared.run_rows::<TRACE>(
                    self.activation,
                    step,
                    &xn_rot_rows[span.clone()],
                    hadamard_blk,
                    backend,
                    dev,
                    io.as_deref_mut(),
                    timeout_ms,
                    &mut up_buf,
                    &mut act_buf,
                    &mut dst_rows[span.clone()],
                    npu_ns,
                    timer,
                )?;
                if let Some(ref sg_w) = shared.gate {
                    PhaseTimer::measure(timer, Phase::OtherHost, || {
                        let raws = xn_raw_rows[span.clone()].chunks_exact(h);
                        for (xn_raw, dst) in raws.zip(dst_rows[span].chunks_exact_mut(h)) {
                            let g = sigmoid_f32(crate::host_simd::dot_f32(xn_raw, sg_w));
                            crate::host_simd::scale_inplace(dst, g);
                        }
                    });
                }
            }
        } else {
            dst_rows[..need].fill(0.0);
        }

        let mut fixed_eids: Vec<usize> = Vec::new();
        let mut streamed_eids: Vec<usize> = Vec::new();
        for (eid, uses) in assignments.iter().enumerate() {
            if uses.is_empty() {
                continue;
            }
            if self.up_bank.is_expert_fixed(eid) && self.down_bank.is_expert_fixed(eid) {
                fixed_eids.push(eid);
            } else {
                streamed_eids.push(eid);
            }
        }

        sc.prefill_stats.chunks += 1;

        let layer_idx = self.layer_idx;
        if let Some(p) = pool.as_deref_mut() {
            let fixed_uses: u64 = fixed_eids
                .iter()
                .map(|&eid| assignments[eid].len() as u64)
                .sum();
            if fixed_uses > 0 {
                p.record_fixed_hits(fixed_uses);
            }
            // Place already-resident streamed experts in Round 0 to maximize cache hits.
            streamed_eids.sort_by_key(|&eid| usize::from(!p.is_resident(layer_idx, eid)));
        }

        let round_cap = if streamed_eids.is_empty() {
            0
        } else {
            let cap = pool
                .as_deref()
                .map_or(streamed_eids.len(), ExpertStreamPool::capacity);
            if cap == 0 {
                return Err(invalid(format!(
                    "layer {layer_idx}: {} streamed experts need at least 1 pool slot",
                    streamed_eids.len()
                )));
            }
            cap
        };
        let n_rounds = if streamed_eids.is_empty() {
            1
        } else {
            streamed_eids.len().div_ceil(round_cap)
        };

        let up_width = self.activation.up_width(inter);
        let act_stride = self.activation.padded(inter);
        let mut up_buf = vec![0.0f32; up_width];
        let mut act_buf = vec![0.0f32; act_stride];
        let mut row_expert_outs = vec![0.0f32; rows * top_k * h];

        for round in 0..n_rounds {
            let round_streamed: &[usize] = if streamed_eids.is_empty() {
                &[]
            } else {
                let start = round * round_cap;
                let end = (start + round_cap).min(streamed_eids.len());
                &streamed_eids[start..end]
            };

            let mut prepared_pool = false;
            if !round_streamed.is_empty()
                && let Some(p) = pool.as_deref_mut()
            {
                let up_ref = &self.up_bank;
                let down_ref = &self.down_bank;
                p.prepare_layer_experts(
                    layer_idx,
                    round_streamed,
                    |eid| {
                        let (up_weg, up_prm) = up_ref.host_expert(eid)?;
                        let (down_weg, down_prm) = down_ref.host_expert(eid)?;
                        Ok(HostExpertPayload {
                            up_weg,
                            up_prm,
                            down_weg,
                            down_prm,
                        })
                    },
                    io.as_deref_mut(),
                )?;
                let extra_hits: u64 = round_streamed
                    .iter()
                    .map(|&eid| assignments[eid].len().saturating_sub(1) as u64)
                    .sum();
                if extra_hits > 0 {
                    p.record_fixed_hits(extra_hits);
                }
                prepared_pool = true;
            }

            let round_res = (|| -> Result<()> {
                let pool_ref = pool.as_deref();
                let round_fixed: &[usize] = if round == 0 { &fixed_eids } else { &[] };
                for &eid in round_fixed.iter().chain(round_streamed.iter()) {
                    let widths = self.expert_batch_widths(eid);
                    let mut uses = assignments[eid].as_slice();
                    sc.prefill_stats.record_expert(uses.len());
                    while let Some(idx) = expert_batch_index(uses.len(), widths) {
                        let width = BATCH_WIDTHS[idx];
                        let (batch, rest) = uses.split_at(width.min(uses.len()));
                        self.run_expert_rows(
                            eid,
                            idx,
                            batch,
                            xn_rot_rows,
                            hadamard_blk,
                            dev,
                            io.as_deref_mut(),
                            timeout_ms,
                            &mut sc.row_batch,
                            &mut row_expert_outs,
                            npu_ns,
                            timer,
                        )?;
                        sc.prefill_stats.record_call(width, batch.len());
                        uses = rest;
                    }
                    for &(r, k_idx) in uses {
                        sc.prefill_stats.record_call(1, 1);
                        let xn_rot = &xn_rot_rows[r * h..(r + 1) * h];
                        let routed_up_in = if sc.up_in.is_empty() {
                            xn_rot
                        } else {
                            sc.up_in[..h].copy_from_slice(xn_rot);
                            sc.up_in.as_slice()
                        };
                        self.up_bank.dispatch_expert_with_pool(
                            layer_idx,
                            BankKind::Up,
                            eid,
                            routed_up_in,
                            Some(row_norms[r]),
                            None,
                            false,
                            dev,
                            io.as_deref_mut(),
                            timeout_ms,
                            &mut up_buf,
                            npu_ns,
                            timer,
                            None,
                            pool_ref,
                            true,
                        )?;
                        PhaseTimer::measure(timer, Phase::OtherHost, || {
                            if let Some(ref bias) = self.bias {
                                crate::host_simd::add_inplace(
                                    &mut up_buf,
                                    &bias.up[eid * up_width..(eid + 1) * up_width],
                                );
                            }
                            self.activation.apply(&mut up_buf, &mut act_buf[..inter]);
                            if hadamard_blk > 1 {
                                PhaseTimer::measure(timer, Phase::Hadamard, || {
                                    fwht_blocks_inplace(&mut act_buf[..inter], hadamard_blk);
                                });
                            }
                        });
                        let out_dst = &mut row_expert_outs
                            [(r * top_k + k_idx) * h..(r * top_k + k_idx + 1) * h];
                        self.down_bank.dispatch_expert_with_pool(
                            layer_idx,
                            BankKind::Down,
                            eid,
                            &act_buf,
                            None,
                            None,
                            false,
                            dev,
                            io.as_deref_mut(),
                            timeout_ms,
                            out_dst,
                            npu_ns,
                            timer,
                            None,
                            pool_ref,
                            true,
                        )?;
                        if let Some(ref bias) = self.bias {
                            PhaseTimer::measure(timer, Phase::OtherHost, || {
                                crate::host_simd::add_inplace(
                                    out_dst,
                                    &bias.down[eid * h..(eid + 1) * h],
                                );
                            });
                        }
                    }
                }
                Ok(())
            })();

            if prepared_pool && let Some(p) = pool.as_deref_mut() {
                p.unpin_layer();
            }
            round_res?;
        }

        for (r, routed) in routed_rows.iter().enumerate() {
            let dst = &mut dst_rows[r * h..(r + 1) * h];
            for (k_idx, &(_, weight)) in routed.iter().enumerate() {
                let out = &row_expert_outs[(r * top_k + k_idx) * h..(r * top_k + k_idx + 1) * h];
                crate::host_simd::axpy_inplace(dst, out, weight);
            }
        }
        if self.row_batches {
            for &(eid, _) in routed_rows.iter().flatten() {
                self.up_bank.note_prompt_expert(eid);
                self.down_bank.note_prompt_expert(eid);
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn relu2_shared_projections(&self) -> [&ShardedProj; 2] {
        let shared = self.shared.as_ref().expect("shared expert fixture");
        let SharedExpertUp::Relu2(up) = &shared.up else {
            panic!("expected a ReLU2 shared expert");
        };
        [up, &shared.down_proj]
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::{
    SlotAudit, computing_experts, decode_residents, tiny_minicpm5_prefill_pack, with_group_io,
    with_moe_chain, with_program_limit,
};
