// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! A session owns the device, keeps every graph's commands and weights resident in
//! device memory and runs graphs synchronously over one shared activation arena.
//!
//! Device memory map: page 0 is unused, the activation arena (largest input plus output
//! arena) follows, and command and weight blobs are packed downwards from the top.
//! Graphs with byte-identical weights use the same resident weight blob.
//! With execution ABI 3, graphs whose input and output fit the 1 MiB coherent window are
//! packed and unpacked in place there; larger graphs and legacy submission stage each
//! transfer through registered host buffers. Both kinds share one file descriptor.
//!
//! Shared-input groups ([`Session::with_groups`]) run several graphs that read the same input
//! (output-channel tiles of one projection) as one `EXEC_BATCH`, keeping up to three requests in
//! flight across the three firmware response channels (firmware assigns each response channel;
//! the channel-to-core mapping is unknown).

use crate::device::{BufferId, Device, Host, MapOutcome, OsDevice};
use crate::session_plan::{
    CHUNK_BYTES, WeightLayout, align_page, batch_window, chunks, compute_window_bytes, group_extent, mapping_size,
    read_chunk, reopen,
};
use crate::{Capabilities, Error, PackedGroupStatus, Result, SessionMemory, SessionPlan};
use dx_uapi::{Command, Direction, DmaBuffer, FastGraph, PAGE, Plan, Request, Response, SKIP_IN, SKIP_OUT};
use dxnn::{DType, Model};
use std::collections::{BTreeMap, BTreeSet};
use std::hash::Hasher as _;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[path = "session/arena.rs"]
mod arena;
#[path = "session/output_check.rs"]
mod output_check;
#[path = "session/packed.rs"]
pub(crate) mod packed;
#[path = "session/resident.rs"]
mod resident;
#[cfg(test)]
#[path = "session/tests.rs"]
mod tests;
#[path = "session/verify.rs"]
mod verify;
use arena::ArenaState;
pub use arena::{Arena, ArenaBinding, ArenaCall, COMMAND_BYTES, MAX_BATCH, PackedMember};
pub use packed::{Place, check_packed, packed_commands, packed_pair_commands, packed_places};
pub use resident::{ResidentCall, ResidentSession};
pub use verify::SharedWeightReport;
use verify::{ArenaTables, SharedWeights};

/// How graphs are submitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Submission {
    /// Legacy: one ioctl transfers the input and submits, a second waits.
    Combined,
    /// Legacy: separate input transfer, submit and wait.
    Split,
    /// Execution ABI 3 when the driver offers it, else [`Submission::Combined`].
    #[default]
    Automatic,
    /// Require execution ABI 3.
    Fast,
}

/// Default completion spin budget in microseconds.
pub const DEFAULT_SPIN_US: u32 = 250;

/// Default setting for async submit+reap on dxm1-open 3.2+ (`false` = synchronous `EXEC_SYNC`/`EXEC_BATCH`).
pub const DEFAULT_ASYNC_REAP: bool = false;

const DEFAULT_ASYNC_MARGIN_US: u32 = 1600;
const DEFAULT_ASYNC_SPIN_CAP_US: u32 = 2500;
const MAX_ADAPTIVE_REAP_US: u32 = 20_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Residency {
    pub graphs: usize,
    pub device_bytes: u64,
    pub graph_bytes: u64,
    pub io_bytes: u64,
    pub dma_buffers: usize,
    pub pinned_buffers: usize,
    pub mapped_bytes: usize,
    pub spin_us: u32,
    pub batch_capacity: u32,
}

#[derive(Debug)]
struct ResidentGraph {
    model: Model,
    request: Request,
    input: Host,
    output: Host,
    /// FP32 projection I/O, when the model has FP32 inputs and one FP32 output.
    vector: Option<VectorIo>,
}

impl ResidentGraph {
    fn new(model: Model) -> Self {
        let vector = VectorIo::new(&model);
        Self { model, request: Request::default(), input: Host::Window(0), output: Host::Window(0), vector }
    }

    fn descriptor(&self) -> FastGraph {
        FastGraph {
            cmd_offset: self.request.cmd_offset,
            commands: self.model.commands,
            weight_offset: self.request.weight_offset,
            weight_bytes: self.model.weight.size,
            output_bytes: self.model.output_bytes,
            output_arena: self.model.output_arena,
        }
    }
}

/// Where an FP32 projection's logical vectors sit in its transfer areas.
#[derive(Debug)]
struct VectorIo {
    /// Input tensors in offset order; their concatenation is the logical input.
    order: Vec<usize>,
    elements: usize,
    /// Byte ranges of the logical input and output when both can be used in place.
    direct: Option<(std::ops::Range<usize>, std::ops::Range<usize>)>,
}

impl VectorIo {
    fn new(m: &Model) -> Option<Self> {
        let (order, contiguous) = vector_inputs(m).ok()?;
        let to = &m.outputs[0];
        let elements = m.inputs.iter().map(|t| t.elements()).sum();
        let ia = m.inputs[order[0]].offset as usize;
        let (input, output) = (ia..ia + 4 * elements, to.offset as usize..(to.offset + to.bytes) as usize);
        let fits = input.end <= m.input_bytes as usize && output.end <= m.output_bytes as usize;
        Some(Self { order, elements, direct: (contiguous && dense(to) && fits).then_some((input, output)) })
    }
}

fn place_graphs(graphs: &mut [ResidentGraph], weights: &WeightLayout, mem_size: u64) -> Result<u64> {
    if mem_size < weights.memory.device_bytes() {
        return Err(Error::runtime("resident graphs exceed device memory"));
    }
    let mut top = mem_size;
    for (i, &owner) in weights.owners.iter().enumerate() {
        let weight_offset = if owner == i {
            top -= align_page(u64::from(graphs[i].model.weight.size));
            top as u32
        } else {
            graphs[owner].request.weight_offset
        };
        let g = &mut graphs[i];
        g.request.weight_offset = weight_offset;
        top -= align_page(u64::from(g.model.rmap.size));
        g.request.cmd_offset = top as u32;
    }
    Ok(top)
}

fn upload_graphs(
    graphs: &mut [ResidentGraph],
    paths: &[PathBuf],
    weights: &WeightLayout,
    device: &mut Device,
) -> Result<()> {
    let pid = std::process::id();
    let mut staging = DmaBuffer::new(CHUNK_BYTES).map_err(|e| Error::system("DMA allocation", &e))?;
    for (i, (g, path)) in graphs.iter_mut().zip(paths).enumerate() {
        let mut file = reopen(path, &g.model)?;
        g.request.proc_id = pid;
        g.request.model_cmds = g.model.commands;
        #[cfg(all(not(test), feature = "sim"))]
        device.os.remember_graph(path, &g.model, g.descriptor());
        for (at, len) in chunks(g.model.rmap.size) {
            let bytes = &mut staging.as_mut_slice()[..len];
            read_chunk(&mut file, g.model.rmap, at, bytes)?;
            device.upload(bytes, g.request.cmd_offset + at)?;
        }
        if weights.owners[i] == i {
            for (at, len) in chunks(g.model.weight.size) {
                let bytes = &mut staging.as_mut_slice()[..len];
                weights.read_weight(i, &mut file, g.model.weight, at, bytes)?;
                device.upload(bytes, g.request.weight_offset + at)?;
            }
        }
    }
    Ok(())
}

/// Timing captured strictly around one driver execute/wait ioctl boundary (excluding host fill/read
/// and completion parsing).
#[derive(Clone, Copy, Debug)]
pub struct ExecSpan {
    /// Monotonic timestamp recorded immediately before the driver execute ioctl began.
    pub start: std::time::Instant,
    /// Elapsed microseconds spent inside the driver execute/wait ioctl(s).
    pub dur_us: f64,
    /// Firmware-reported inference microseconds (`Response::inf_time`, or summed member work for concurrent batches).
    pub fw_us: u64,
}

/// Single-graph dispatch timing: either one synchronous execute ioctl or split async submit/wait
/// ioctls with their separate timestamps and durations.
#[derive(Clone, Copy, Debug)]
pub enum SingleExec {
    /// Synchronous single-op ioctl (`EXEC_SYNC` or legacy submit).
    Sync(ExecSpan),
    /// Opt-in `--async-reap` split ioctls (`EXEC_SUBMIT` followed by a userspace reap wait, then `EXEC_WAIT`).
    /// `submit.fw_us` is 0; `wait.fw_us` carries hardware-reported `Response::inf_time`.
    AsyncIoctls { submit: ExecSpan, wait: ExecSpan },
}

/// Actual dispatch mode and per-ioctl timing of the most recent [`Session`] run when
/// [`Session::set_exec_timing`] is enabled.
#[derive(Clone, Debug)]
pub enum ExecTiming {
    /// Single graph dispatch (or sequential device-chained pair/chain).
    Single(ExecSpan),
    /// Single graph dispatch using split async `EXEC_SUBMIT` and `EXEC_WAIT` ioctls.
    AsyncIoctls { submit: ExecSpan, wait: ExecSpan },
    /// Concurrent multi-member `EXEC_BATCH` ioctl with `count` overlapping members (`count > 1`).
    ConcurrentBatch { span: ExecSpan, count: u32 },
    /// Multi-graph request that fell back to serial single-graph dispatches, retaining each shard's
    /// graph index and individual ioctl timing.
    SerialBatch(Vec<(usize, SingleExec)>),
}

impl ExecTiming {
    /// Get the timing of an individually submitted graph.
    pub fn as_single(&self) -> Option<SingleExec> {
        match *self {
            Self::Single(span) => Some(SingleExec::Sync(span)),
            Self::AsyncIoctls { submit, wait } => Some(SingleExec::AsyncIoctls { submit, wait }),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct Session {
    device: Device,
    graphs: Vec<ResidentGraph>,
    shared_weights: Option<SharedWeights>,
    post_load_weight_report: Option<SharedWeightReport>,
    weight_readback: Option<BufferId>,
    inputs: BTreeMap<u32, BufferId>,
    outputs: BTreeMap<u32, BufferId>,
    submission: Submission,
    used: u64,
    pinned: usize,
    dma_remaining: Option<usize>,
    serial: u32,
    pending: bool,
    async_ok: bool,
    async_slot: Option<usize>,
    async_reap: bool,
    async_margin_us: u32,
    async_spin_cap_us: u32,
    last_inf_us: Vec<u32>,
    spin: u32,
    batch_capacity: u32,
    fast_count: usize,
    fast_caps: Capabilities,
    batch: Option<(usize, usize)>,
    available: u64,
    /// Device bytes between the arena start and the first command blob.
    device_available: u64,
    /// End of the activation arena accounted in `used`.
    arena_end: u64,
    max_plans: usize,
    /// Per graph: its plan uses the coherent window (otherwise registered buffers).
    coherent: Vec<bool>,
    chain: Vec<usize>,
    /// Plan slots of [`Session::run_batch_raw_with`] batches, allocated from the top.
    raw_batches: BTreeMap<(usize, usize), u32>,
    /// Shared-input groups `(first, count)` requested at construction.
    group_specs: Vec<(usize, usize)>,
    packed_group_status: PackedGroupStatus,
    groups: Vec<Group>,
    /// Pre-installed device-chained `(first, second)` plan slots (SKIP_OUT + SKIP_IN), allocated from the top.
    chained_pairs: BTreeMap<(usize, usize), (u32, u32)>,
    /// Next plan slot to allocate from the top down (`max_plans - 1` downward).
    top_slot: usize,
    /// When enabled by a profiler, measure driver execute/wait ioctl boundaries only.
    exec_timing: bool,
    /// Actual dispatch mode and ioctl timing of the most recent run when `exec_timing` is true.
    last_exec: Option<ExecTiming>,
    /// Persistent device arena for [`Session::arena_call`].
    arena: Option<ArenaState>,
    optional_arena_fallback: Option<&'static str>,
    /// The debug check of [`Session::check_outputs`].
    output_check: Option<output_check::OutputCheck>,
    /// Plan slot of the check's own calls, kept when it is turned off.
    check_slot: Option<u32>,
}

/// One installed shared-input group (see [`Session::with_groups`]).
#[derive(Debug)]
struct Group {
    first: usize,
    count: usize,
    slot: u32,
    input: Host,
    output: Host,
    input_bytes: usize,
    /// Bytes returned by the driver, including any gaps between outputs.
    extent: usize,
    /// Start of each member's output area within the output region.
    offsets: Vec<usize>,
    compact: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum ArenaPolicy {
    #[default]
    Required,
    OptionalRegistered,
    OptionalCoherent {
        min_batch: u32,
    },
}

struct LoadOptions {
    verify_shared_weights: bool,
    require_abi4: bool,
    arena: Option<Arena>,
    arena_io: Vec<(u32, u32)>,
    arena_batch_io: Vec<(u32, u32)>,
    arena_policy: ArenaPolicy,
    packed_window: u64,
    compact_rows: (bool, bool),
    packed_groups: packed::PackedGroups,
}

fn group_fits_window((input, arena, extent): (u64, u64, u64), compact: bool, device: u64, window: u64) -> bool {
    let host_output = if compact { extent } else { arena };
    input + arena <= device && PAGE + input + host_output <= window
}

/// Result of [`Session::run_chain`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChainResult {
    pub firmware_us: u64,
    /// Intermediates stayed in device memory.
    pub device_resident: bool,
}

/// One FP32 tensor whose encoding equals its logical layout.
fn dense(t: &dxnn::Tensor) -> bool {
    t.dtype == DType::F32
        && (!t.transpose || t.rows == 1)
        && t.stride == t.channels * 4
        && t.bytes as usize == t.logical_bytes()
}

fn max_packed_ops(device: &Device, caps: &crate::Capabilities, top: u64) -> usize {
    if caps.channels == 3 && device.info.num_dma_ch >= 3 && top <= u64::from(u32::MAX) {
        caps.max_ops as usize
    } else {
        0
    }
}

/// The command and memory information needed to check packing for a later bank.
/// Weight snapshots can be released before the current bank's weights are planned.
#[derive(Debug)]
pub struct PackedGroupPreview {
    paths: Vec<PathBuf>,
    models: Vec<Model>,
    memory: SessionMemory,
    compact_rows: (bool, bool),
    arena: bool,
    packed: packed::PackedGroups,
}

impl SessionPlan {
    pub fn packed_group_preview(self) -> PackedGroupPreview {
        PackedGroupPreview {
            paths: self.paths,
            models: self.models,
            memory: self.weights.memory,
            compact_rows: (self.compact_prefill_outputs, self.compact_decode_groups),
            arena: self.arena.is_some(),
            packed: self.packed_groups,
        }
    }

    /// Load a prepared layout without comparing the weight blobs again.
    pub fn load(self, submission: Submission, spin_us: u32) -> Result<Session> {
        Session::open(self, submission, spin_us, 0, &[], None, false)
    }

    /// Load graphs with checked execution ABI 4 (`dxm1-open` 3.2+: `FAST_CAPS_V2` with
    /// `FEATURE_ASYNC` for bounded reply handling and safe retirement), rejecting older
    /// ABI 3 drivers before uploading weights or scheduling the session. Synchronous
    /// execution (`async_reap = false`) remains the default unless opted in.
    pub fn load_checked_fast(self, spin_us: u32) -> Result<Session> {
        self.load_checked_fast_with_groups(spin_us, &[])
    }

    /// Like [`SessionPlan::load_checked_fast`], with resident shared-input groups.
    pub fn load_checked_fast_with_groups(self, spin_us: u32, groups: &[(usize, usize)]) -> Result<Session> {
        Session::open(self, Submission::Fast, spin_us, 0, groups, None, true)
    }

    /// Load with shared-input groups (see [`Session::with_groups`]).
    pub fn load_with_groups(self, submission: Submission, spin_us: u32, groups: &[(usize, usize)]) -> Result<Session> {
        Session::open(self, submission, spin_us, 0, groups, None, false)
    }

    /// Load with a range of registered buffers (see [`Session::with_pinned_io`]).
    pub fn load_with_pinned_io(
        self,
        submission: Submission,
        spin_us: u32,
        pinned: Range<usize>,
        dma_budget: usize,
    ) -> Result<Session> {
        check_pinned_io(&pinned, self.models.len())?;
        Session::open(self, submission, spin_us, 0, &[], Some((pinned, dma_budget)), false)
    }

    /// Load with both shared-input groups and a range of registered buffers.
    pub fn load_with_groups_and_pinned_io(
        self,
        submission: Submission,
        spin_us: u32,
        groups: &[(usize, usize)],
        pinned: Range<usize>,
        dma_budget: usize,
    ) -> Result<Session> {
        check_pinned_io(&pinned, self.models.len())?;
        Session::open(self, submission, spin_us, 0, groups, Some((pinned, dma_budget)), false)
    }
}

fn check_pinned_io(pinned: &Range<usize>, count: usize) -> Result<()> {
    if pinned.is_empty() || pinned.end > count {
        return Err(Error::invalid("invalid pinned graph range"));
    }
    Ok(())
}

impl Session {
    /// Load `graphs` resident on the device.
    pub fn new<P: AsRef<Path>>(graphs: &[P], submission: Submission, spin_us: u32) -> Result<Self> {
        Self::with_fast_graphs(graphs, submission, spin_us, 0)
    }

    /// Like [`Session::new`], but only the first `fast_graphs` graphs (all when zero) get
    /// execution-ABI-3 plans; the rest use registered buffers and legacy submission.
    pub fn with_fast_graphs<P: AsRef<Path>>(
        paths: &[P],
        submission: Submission,
        spin_us: u32,
        fast_graphs: usize,
    ) -> Result<Self> {
        Self::open(SessionPlan::open(paths)?, submission, spin_us, fast_graphs, &[], None, false)
    }

    /// Like [`Session::new`], plus shared-input groups: each `(first, count)` runs graphs
    /// `first..first + count`, which must have identical input tensors, as one `EXEC_BATCH`
    /// ([`Session::run_group_with`]). A group uses the window when its input and outputs fit
    /// there, otherwise one registered input buffer and one registered output span. Those
    /// buffers are registered before the window is mapped, because the driver refuses
    /// registration afterwards. Groups need execution ABI 3.
    pub fn with_groups<P: AsRef<Path>>(
        paths: &[P],
        submission: Submission,
        spin_us: u32,
        groups: &[(usize, usize)],
    ) -> Result<Self> {
        SessionPlan::open(paths)?.load_with_groups(submission, spin_us, groups)
    }

    /// Like [`Session::new`], but the specified graph range always uses registered
    /// buffers. Buffers are shared by exact transfer length and direction, with a
    /// session-wide budget in page-rounded bytes.
    pub fn with_pinned_io<P: AsRef<Path>>(
        paths: &[P],
        submission: Submission,
        spin_us: u32,
        pinned: Range<usize>,
        dma_budget: usize,
    ) -> Result<Self> {
        check_pinned_io(&pinned, paths.len())?;
        Self::open(SessionPlan::open(paths)?, submission, spin_us, 0, &[], Some((pinned, dma_budget)), false)
    }

    fn open(
        plan: SessionPlan,
        submission: Submission,
        spin_us: u32,
        fast_graphs: usize,
        groups: &[(usize, usize)],
        pinned_io: Option<(Range<usize>, usize)>,
        require_abi4: bool,
    ) -> Result<Self> {
        let SessionPlan {
            paths,
            models,
            weights,
            verify_shared_weights,
            arena,
            arena_io,
            arena_batch_io,
            arena_policy,
            packed_window,
            compact_prefill_outputs,
            compact_decode_groups,
            packed_groups,
        } = plan;
        packed_groups.check_specs(groups)?;
        let graphs: Vec<_> = models.into_iter().map(ResidentGraph::new).collect();
        let device = Device::open()?;
        let n_graphs = graphs.len();
        let mut s = Session {
            device,
            graphs,
            shared_weights: None,
            post_load_weight_report: None,
            weight_readback: None,
            inputs: BTreeMap::new(),
            outputs: BTreeMap::new(),
            submission,
            used: 0,
            pinned: 0,
            dma_remaining: pinned_io.as_ref().map(|(_, limit)| *limit),
            serial: 0,
            pending: false,
            async_ok: false,
            async_slot: None,
            async_reap: DEFAULT_ASYNC_REAP,
            async_margin_us: DEFAULT_ASYNC_MARGIN_US,
            async_spin_cap_us: DEFAULT_ASYNC_SPIN_CAP_US,
            last_inf_us: vec![0; n_graphs],
            spin: 0,
            batch_capacity: 0,
            fast_count: 0,
            fast_caps: Capabilities::default(),
            batch: None,
            available: 0,
            device_available: 0,
            arena_end: 0,
            max_plans: 0,
            coherent: Vec::new(),
            chain: Vec::new(),
            raw_batches: BTreeMap::new(),
            group_specs: groups.to_vec(),
            packed_group_status: packed_groups.selection(),
            groups: Vec::new(),
            chained_pairs: BTreeMap::new(),
            top_slot: 0,
            exec_timing: false,
            last_exec: None,
            arena: None,
            optional_arena_fallback: None,
            output_check: None,
            check_slot: None,
        };
        s.load(
            &paths,
            &weights,
            spin_us,
            fast_graphs,
            pinned_io.map(|(range, _)| range),
            LoadOptions {
                verify_shared_weights,
                require_abi4,
                arena,
                arena_io,
                arena_batch_io,
                arena_policy,
                packed_window,
                compact_rows: (compact_prefill_outputs, compact_decode_groups),
                packed_groups,
            },
        )?;
        Ok(s)
    }

    fn load(
        &mut self,
        paths: &[PathBuf],
        weights: &WeightLayout,
        spin_us: u32,
        fast_graphs: usize,
        pinned_io: Option<Range<usize>>,
        LoadOptions {
            verify_shared_weights,
            require_abi4,
            mut arena,
            mut arena_io,
            arena_batch_io,
            arena_policy,
            mut packed_window,
            compact_rows,
            packed_groups,
        }: LoadOptions,
    ) -> Result<()> {
        if fast_graphs > self.graphs.len() {
            return Err(Error::invalid("invalid fast graph count"));
        }
        if let Some(a) = &arena {
            a.check()?;
            if matches!(self.submission, Submission::Combined | Submission::Split)
                || fast_graphs != 0
                || pinned_io.is_some()
            {
                return Err(Error::invalid("an arena needs execution ABI 3 for every graph"));
            }
        }
        let fast_end = if fast_graphs == 0 { self.graphs.len() } else { fast_graphs };
        let caps = match self.submission {
            Submission::Combined | Submission::Split => Default::default(),
            _ => self.device.capabilities()?,
        };
        self.fast_caps = caps;
        let max_plans = caps.max_plans.min(dx_uapi::FAST_MAX_PLANS) as usize;
        let mut fast = caps.version != 0 && fast_end <= max_plans;
        let mut packed_arena = !arena_io.is_empty();
        let allow_arena_io_fallback = matches!(arena_policy, ArenaPolicy::OptionalRegistered);
        let optional_pair = packed_arena && allow_arena_io_fallback;
        let coherent_batch = match arena_policy {
            ArenaPolicy::OptionalCoherent { min_batch } => Some(min_batch),
            _ => None,
        };
        let optional_arena = optional_pair || coherent_batch.is_some();
        let batches = fast_end > 1 && fast_end < max_plans && caps.channels == 3;
        let pair_slots =
            fast && caps.channels == 3 && caps.max_ops >= 2 && max_plans >= fast_end + self.group_specs.len() + 3;
        let coherent_slots = coherent_batch.is_some_and(|min_batch| {
            fast && caps.channels == 3
                && caps.max_ops >= min_batch
                && max_plans >= fast_end + self.group_specs.len() + 2
        });
        if packed_arena
            && (arena.is_none()
                || arena_io.iter().any(|&(input, output)| input == 0 || !input.is_multiple_of(64) || output == 0)
                || (!optional_arena && !(require_abi4 && pair_slots)))
        {
            return Err(Error::runtime(
                "paired arena requires checked fast execution, two batch members and spare slots",
            ));
        }
        let arena_ext =
            if (optional_pair && pair_slots) || coherent_slots { Some(self.device.extensions()?) } else { None };
        let supports_pair_io = |ext: &dx_uapi::CapabilitiesV2| {
            ext.version == dx_uapi::EXTENSION_VERSION && ext.features & dx_uapi::FEATURE_ASYNC != 0
        };
        self.optional_arena_fallback = if (optional_pair && !arena_ext.as_ref().is_some_and(supports_pair_io))
            || (coherent_batch.is_some() && !coherent_slots)
        {
            Some("device_capabilities")
        } else if coherent_slots
            && arena_ext.is_some_and(|ext| packed_window > u64::from(caps.max_mapping.max(ext.max_mapping)))
        {
            Some("dma_window")
        } else {
            None
        };
        if self.optional_arena_fallback.is_some() {
            arena = None;
            arena_io.clear();
            packed_window = 0;
            packed_arena = false;
        }
        if fast && spin_us > caps.max_spin_us {
            return Err(Error::invalid("spin budget too large"));
        }
        let activation_end = PAGE + weights.memory.io_bytes;
        let top = place_graphs(&mut self.graphs, weights, self.device.info.mem_size)?;
        let packed_requested = packed_groups.requested();
        let mut compact = if (compact_rows.0 || compact_rows.1 || packed_requested != 0)
            && fast
            && (arena.is_none() || packed_arena || coherent_batch.is_some())
        {
            let models: Vec<_> = self.graphs.iter().map(|g| &g.model).collect();
            let (groups, status) = packed::prepare_groups(
                paths,
                &models,
                &self.group_specs,
                (top, activation_end),
                compact_rows,
                (packed_groups, max_packed_ops(&self.device, &caps, top)),
            )?;
            self.packed_group_status = status;
            groups
        } else {
            if packed_requested != 0 {
                self.packed_group_status.reason = Some("device_limits");
            }
            BTreeMap::new()
        };
        let compact_bytes = compact.values().map(|g| g.bytes).sum::<u64>();
        let mut original_top = top;
        let top = top - compact_bytes;
        if optional_arena && let Some(a) = &arena {
            // Use the actual device held by this session. The high region contains the deduplicated
            // graph storage and the compact lists already chosen for ordinary execution. Leave the
            // full ordinary activation and batching area below any optional arena, including
            // the wider coherent window when one was requested.
            let ext = arena_ext.expect("eligible optional arena has checked capabilities");
            let floor = self.ordinary_activation_end(top, activation_end, &caps, &ext)?.max(packed_window);
            if a.bytes > top.saturating_sub(floor) {
                self.optional_arena_fallback = Some("device_memory");
                arena = None;
                arena_io.clear();
                packed_window = 0;
                packed_arena = false;
            }
        }
        self.shared_weights = SharedWeights::new(&self.graphs, weights);
        // The arena sits right below the command and weight blobs.
        let arena_base = match &arena {
            Some(a) => {
                let base = top.checked_sub(a.bytes).map(|b| b / PAGE * PAGE).filter(|&b| b >= activation_end);
                Some(base.ok_or_else(|| Error::runtime("arena does not fit between activations and graphs"))?)
            }
            None => None,
        };
        self.available = arena_base.unwrap_or(top) - PAGE;
        self.device_available = self.available;
        if packed_arena {
            for &(first, count) in &self.group_specs {
                let (input, output, _) = group_extent(&self.graphs, first, count, |g| &g.model)?;
                if input + output > self.device_available {
                    return Err(Error::runtime("graph group activations overlap the paired arena"));
                }
            }
        }
        self.arena_end = activation_end;
        self.used = weights.memory.device_bytes() + compact_bytes + arena.as_ref().map_or(0, |a| a.bytes);
        if self.submission == Submission::Fast && !fast {
            return Err(Error::runtime("v3 driver required"));
        }
        let early_ext = if require_abi4 {
            let ext = match arena_ext {
                Some(ext) => ext,
                None => self.device.extensions()?,
            };
            if !supports_pair_io(&ext) {
                return Err(Error::runtime(
                    "dxm1-open 3.2+ ABI 4 driver (FAST_CAPS_V2 with bounded reply handling and safe retirement) required",
                ));
            }
            Some(ext)
        } else {
            arena_ext
        };
        upload_graphs(&mut self.graphs, paths, weights, &mut self.device)?;
        if !compact.is_empty() {
            let mut staging = DmaBuffer::new(CHUNK_BYTES).map_err(|e| Error::system("DMA allocation", &e))?;
            for group in compact.values_mut() {
                group.upload(&mut self.device, &mut staging, &mut original_top)?;
            }
            debug_assert_eq!(original_top, top);
        }
        let tables = match (&arena, arena_base) {
            (Some(a), Some(base)) => self.upload_arena(a, base)?,
            _ => ArenaTables::default(),
        };
        self.device.schedule()?;
        if verify_shared_weights {
            self.post_load_weight_report = Some(self.verify_loaded(&tables)?);
        }

        // Compute required coherent window size and gracefully step down on ENOMEM
        // (matching dxm1-open 3.2.0's 4 MiB -> single -> 1 MiB -> PAGE fallback).
        // A successful mmap makes REGISTER_BUFFER unavailable, so register any graphs
        // (and non-window shared-input groups) before calling mmap.
        let mut coherent = vec![false; self.graphs.len()];
        let mut prepared = vec![false; self.graphs.len()];
        let ext = match early_ext {
            Some(ext) => ext,
            None if fast => self.device.extensions()?,
            None => Default::default(),
        };
        let max_map = u64::from(caps.max_mapping.max(ext.max_mapping));
        if fast {
            let model_refs: Vec<&Model> = self.graphs.iter().map(|g| &g.model).collect();
            let (single, mut bytes) = compute_window_bytes(
                &model_refs,
                fast_end,
                batches,
                caps.max_ops as usize,
                max_map,
                self.available,
                pinned_io.as_ref(),
            );
            let window_limit = max_map.min(self.available + PAGE);
            let pair_bytes = arena_io
                .iter()
                .map(|&(input, output)| align_page(PAGE + u64::from(input) + u64::from(output)))
                .filter(|&need| need <= window_limit)
                .max()
                .unwrap_or(0);
            if !allow_arena_io_fallback {
                bytes = bytes.max(pair_bytes);
            }
            if packed_requested != 0 {
                for (&(first, count), group) in &compact {
                    if first + count <= fast_end
                        && !pinned_io.as_ref().is_some_and(|p| p.start < first + count && first < p.end)
                    {
                        let input = u64::from(self.graphs[first].model.input_bytes);
                        let need = align_page(PAGE + input + group.extent);
                        if need <= max_map {
                            bytes = bytes.max(need);
                        }
                    }
                }
            }
            let ordinary_bytes = bytes;
            if (batches || arena.is_some()) && caps.channels == 3 && packed_window <= window_limit {
                bytes = bytes.max(packed_window);
            }
            if allow_arena_io_fallback {
                bytes = bytes.max(pair_bytes);
            }
            let mut mapped = false;
            // A shared-input arena batch can keep its usual slot and use registered
            // buffers if the coherent mapping shrinks. Ordinary graphs get first claim.
            let mut optional_io = if allow_arena_io_fallback { arena_io.clone() } else { Vec::new() };
            if arena.is_some() {
                optional_io.extend(arena_batch_io);
            }
            // Buffers registered for optional pairs only.
            let mut pair_buffers = Vec::new();
            loop {
                for i in 0..fast_end {
                    coherent[i] = mapping_size(&self.graphs[i].model) <= bytes
                        && !pinned_io.as_ref().is_some_and(|r| r.contains(&i));
                }
                let to_prep = unprepared_graphs(&prepared, Some(&coherent));
                let pinned = if !to_prep.is_empty() {
                    let ok = self.prepare_buffers(|i| !coherent[i] && !prepared[i])?;
                    for i in to_prep {
                        prepared[i] = true;
                    }
                    ok
                } else {
                    self.pinned == self.inputs.len() + self.outputs.len()
                };
                if !pinned && pinned_io.is_some() {
                    return Err(Error::runtime("registered prefill buffers unavailable"));
                }
                let any_coh = coherent[..fast_end].iter().any(|&c| c);
                let mut group_ok = true;
                for (first, count) in self.group_specs.clone() {
                    let (input, arena, plain_extent) = group_extent(&self.graphs, first, count, |g| &g.model)?;
                    let packed = compact.get(&(first, count));
                    let extent = packed.map_or(plain_extent, |g| g.extent);
                    let window = any_coh && coherent[first..first + count].iter().all(|&c| c);
                    if !(window
                        && group_fits_window((input, arena, extent), packed.is_some(), self.device_available, bytes))
                    {
                        let extent =
                            u32::try_from(extent).map_err(|_| Error::invalid("graph group output too large"))?;
                        self.buffer(false, PAGE as u32, input as u32, Direction::HostToCard)?;
                        self.buffer(true, (PAGE + input) as u32, extent, Direction::CardToHost)?;
                        group_ok &= self.pinned == self.inputs.len() + self.outputs.len();
                    }
                }
                if !allow_arena_io_fallback {
                    for &(input, output) in &arena_io {
                        if !pair_fits_window((input, output), bytes) {
                            self.buffer(false, PAGE as u32, input, Direction::HostToCard)?;
                            self.buffer(true, PAGE as u32 + input, output, Direction::CardToHost)?;
                        }
                    }
                    if packed_arena && self.pinned != self.inputs.len() + self.outputs.len() {
                        return Err(Error::runtime("paired arena DMA buffers unavailable"));
                    }
                }
                if !group_ok || (!pinned && !coherent[..fast_end].iter().all(|&c| c)) {
                    break;
                }
                // Optional pairs take what the ordinary graphs leave of the locked memory limit.
                if !optional_io.is_empty() {
                    self.register_pairs(&optional_io, bytes, &mut pair_buffers)?;
                }
                // Pairs also run from registered buffers, so a window that only they need is tried once.
                if self.map_window(bytes as usize, !allow_arena_io_fallback || bytes <= ordinary_bytes)? {
                    mapped = true;
                    break;
                }
                // A smaller window leaves more ordinary graphs to register. They come first again.
                self.release_pair_buffers(&mut pair_buffers, |_, _| false);
                if bytes > ordinary_bytes {
                    bytes = ordinary_bytes;
                } else if bytes > single {
                    bytes = single;
                } else if bytes > (2 << 20) {
                    bytes = 2 << 20;
                } else if bytes > (1 << 20) {
                    bytes = 1 << 20;
                } else if bytes > PAGE {
                    bytes = PAGE;
                } else {
                    break;
                }
            }
            fast = mapped;
        }
        let window = self.device.os.window_len() as u64;
        let any_coherent = coherent[..fast_end].iter().any(|&c| c);
        let can_batch = fast && batch_window(fast_end, max_plans, caps.channels, any_coherent) && window > PAGE;
        let arena_can_batch = fast && caps.channels == 3 && caps.max_ops >= 2 && (window > PAGE || packed_arena);
        let no_pair = optional_pair && !arena_io.iter().any(|&io| self.pair_ready(io, window));
        if (!fast
            || no_pair
            || coherent_batch
                .is_some_and(|min_batch| window < packed_window || !arena_can_batch || caps.max_ops < min_batch))
            && let Some(a) = arena.take()
        {
            if !optional_arena {
                return Err(Error::runtime("an arena needs a mapped execution ABI 3 window"));
            }
            self.optional_arena_fallback = Some(if fast && no_pair { "pair_dma" } else { "dma_window" });
            packed_arena = false;
            self.available = top - PAGE;
            self.device_available = self.available;
            self.used -= a.bytes;
        }
        if !fast {
            let to_prep = unprepared_graphs(&prepared, None);
            let pinned = if !to_prep.is_empty() {
                let ok = self.prepare_buffers(|i| !prepared[i])?;
                for i in to_prep {
                    prepared[i] = true;
                }
                ok
            } else {
                self.pinned == self.inputs.len() + self.outputs.len()
            };
            if !pinned && pinned_io.is_some() {
                return Err(Error::runtime("registered prefill buffers unavailable"));
            }
            if self.submission == Submission::Fast {
                return Err(Error::runtime("v3 DMA resources unavailable"));
            }
            if !self.group_specs.is_empty() {
                return Err(Error::runtime("graph groups need execution ABI 3"));
            }
            return Ok(());
        }
        self.async_ok = (ext.features & dx_uapi::FEATURE_ASYNC) != 0;
        self.spin = spin_us;
        self.fast_count = fast_end;
        self.max_plans = max_plans;
        self.top_slot = self.max_plans;
        self.coherent = coherent;
        if let (Some(a), Some(base)) = (&arena, arena_base) {
            if self.top_slot <= fast_end + 1 {
                return Err(Error::runtime("no execution plan slot left for arena calls"));
            }
            self.top_slot -= 1;
            self.arena = Some(ArenaState {
                base,
                bytes: a.bytes,
                slot: self.top_slot as u32,
                failed: false,
                #[cfg(all(not(test), feature = "sim"))]
                packed_graph_metadata: packed_window != 0,
            });
        }
        if can_batch {
            self.batch_capacity = caps.max_ops;
            // Batched outputs follow the input in the mapping, below the first command blob.
            self.available = self.available.min(window - PAGE);
            self.account_arena(PAGE + self.available);
        }
        if self.arena.is_some() && arena_can_batch {
            self.batch_capacity = caps.max_ops;
            if !can_batch && packed_window > PAGE {
                self.account_arena(PAGE + self.available.min(window - PAGE));
            }
        }
        let base = self.device.info.mem_addr;
        for i in 0..fast_end {
            let mut plan =
                Plan { slot: i as u32, count: 1, spin_us: self.spin, input_offset: PAGE as u32, ..Plan::default() };
            plan.input_bytes = self.graphs[i].model.input_bytes;
            plan.graph[0] = self.descriptor(i);
            if self.coherent[i] {
                let m = &self.graphs[i].model;
                let (input_bytes, output_bytes) = (m.input_bytes, m.output_bytes);
                self.device.check_range(PAGE as u32, input_bytes)?;
                self.device.check_range(PAGE as u32 + input_bytes, output_bytes)?;
                let g = &mut self.graphs[i];
                g.input = Host::Window(PAGE as usize);
                g.output = Host::Window(PAGE as usize + input_bytes as usize);
                g.request.input = dx_uapi::Memory { data: 0, base, offset: PAGE as u32, size: input_bytes };
                g.request.output =
                    dx_uapi::Memory { data: 0, base, offset: PAGE as u32 + input_bytes, size: output_bytes };
                self.device.install(&plan, None)?;
            } else {
                let (input, output) = (self.graphs[i].input, self.graphs[i].output);
                self.device.install(&plan, Some((input, output)))?;
            }
        }
        for (first, count) in self.group_specs.clone() {
            self.install_group(first, count, compact.get(&(first, count)), paths)?;
        }
        if packed_requested == 0 && (compact_rows.0 || compact_rows.1) && !self.group_specs.is_empty() {
            let saved = compact.values().map(|g| g.saved).sum::<u64>();
            let label = if compact_rows.1 { "compact_groups" } else { "compact_prefill_groups" };
            eprintln!(
                "{label}={} readback_bytes_saved_per_pass={saved} extra_command_bytes={compact_bytes}",
                compact.len()
            );
        }
        if std::env::var_os("DX_CHECK_OUTPUTS").as_deref() == Some("1".as_ref()) {
            self.check_outputs(true)?;
        }
        Ok(())
    }

    /// Initialize each arena byte once. Record the spans actually sent, since
    /// streamed files can change size after planning. Zero only the gaps.
    fn upload_arena(&mut self, arena: &Arena, base: u64) -> Result<ArenaTables> {
        let mut sent = ArenaTables::default();
        let mut staging = DmaBuffer::new(CHUNK_BYTES).map_err(|e| Error::system("DMA allocation", &e))?;
        let zero = vec![0u8; CHUNK_BYTES];
        let mut send = |at: u64, buf: &[u8]| -> Result<()> {
            for (i, chunk) in buf.chunks(CHUNK_BYTES).enumerate() {
                let dst = &mut staging.as_mut_slice()[..chunk.len()];
                dst.copy_from_slice(chunk);
                self.device.upload(dst, (base + at) as u32 + (i * CHUNK_BYTES) as u32)?;
            }
            Ok(())
        };
        let mut written = Vec::with_capacity(arena.tables.len() + arena.files.len());
        for (at, data) in &arena.tables {
            let mut hash = sent.hasher();
            for part in data.chunks(CHUNK_BYTES) {
                hash.write(part);
            }
            send(*at, data)?;
            written.push((*at, at + data.len() as u64));
            sent.push((base + at) as u32, data.len() as u32, hash.finish());
        }
        let mut buf = vec![0u8; CHUNK_BYTES];
        for (at, path) in &arena.files {
            let name = path.display().to_string();
            let mut file = std::fs::File::open(path).map_err(|e| Error::system(&name, &e))?;
            let len = file.metadata().map_err(|e| Error::system(&name, &e))?.len();
            // Checked again here: the file may have changed since the plan was checked.
            if at.checked_add(len).is_none_or(|end| end > arena.bytes) {
                return Err(Error::invalid(format!("{name} no longer fits the arena")));
            }
            let mut hash = sent.hasher();
            for done in (0..len).step_by(CHUNK_BYTES) {
                let part = &mut buf[..CHUNK_BYTES.min((len - done) as usize)];
                std::io::Read::read_exact(&mut file, part).map_err(|e| Error::system(&name, &e))?;
                hash.write(part);
                send(at + done, part)?;
            }
            sent.push((base + at) as u32, len as u32, hash.finish());
            written.push((*at, at + len));
        }
        written.sort_unstable();
        let mut cursor = 0;
        for (start, end) in written.into_iter().chain([(arena.bytes, arena.bytes)]) {
            if start < cursor {
                return Err(Error::invalid("arena tables overlap after loading"));
            }
            for at in (cursor..start).step_by(CHUNK_BYTES) {
                send(at, &zero[..CHUNK_BYTES.min((start - at) as usize)])?;
            }
            cursor = end;
        }
        Ok(sent)
    }

    fn ordinary_activation_end(
        &self,
        top: u64,
        single_end: u64,
        caps: &Capabilities,
        ext: &dx_uapi::CapabilitiesV2,
    ) -> Result<u64> {
        let count = self.graphs.len();
        let batches = count > 1 && count < caps.max_plans.min(dx_uapi::FAST_MAX_PLANS) as usize && caps.channels == 3;
        let models: Vec<_> = self.graphs.iter().map(|g| &g.model).collect();
        let (_, window) = compute_window_bytes(
            &models,
            count,
            batches,
            caps.max_ops as usize,
            u64::from(caps.max_mapping.max(ext.max_mapping)),
            top - PAGE,
            None,
        );
        let mut end = single_end.max(window.min(top));
        for &(first, count) in &self.group_specs {
            let (input, arena, _) = group_extent(&self.graphs, first, count, |g| &g.model)?;
            end = end.max(PAGE + align_page(input + arena));
        }
        Ok(end)
    }

    /// Reason an optional arena could not be installed. Ordinary dispatch remains available.
    pub fn optional_arena_fallback(&self) -> Option<&'static str> {
        self.optional_arena_fallback
    }

    fn account_arena(&mut self, end: u64) {
        let end = self.arena_end.max(end);
        self.used += end - self.arena_end;
        self.arena_end = end;
    }

    fn install_group(
        &mut self,
        first: usize,
        count: usize,
        compact: Option<&packed::CompactGroup>,
        _paths: &[PathBuf],
    ) -> Result<()> {
        if self.device.info.num_dma_ch < 3 {
            return Err(Error::runtime("graph groups need three DMA channels"));
        }
        let (input, arena, plain_extent) = group_extent(&self.graphs, first, count, |g| &g.model)?;
        let extent = compact.map_or(plain_extent, |g| g.extent);
        if input + arena > self.device_available {
            return Err(Error::runtime("graph group exceeds the device activation space"));
        }
        let window = self.coherent[first..first + count].iter().all(|&c| c)
            && group_fits_window(
                (input, arena, extent),
                compact.is_some(),
                self.device_available,
                self.device.os.window_len() as u64,
            );
        if self.top_slot < self.fast_count + 2 + self.chain.len() {
            return Err(Error::runtime("no execution plan slot left"));
        }
        let slot = self.top_slot - 1;
        let mut plan = Plan {
            slot: slot as u32,
            count: count as u32,
            spin_us: self.spin,
            input_offset: PAGE as u32,
            input_bytes: input as u32,
            ..Plan::default()
        };
        let mut offsets = Vec::with_capacity(count);
        let mut at = 0usize;
        for (i, (p, graph)) in plan.graph.iter_mut().zip(first..first + count).enumerate() {
            *p = self.descriptor(graph);
            if let Some(group) = compact {
                group.bind(i, p);
                #[cfg(all(not(test), feature = "sim"))]
                self.device.os.remember_graph(&_paths[graph], &self.graphs[graph].model, *p);
            }
            offsets.push(at);
            at += p.output_arena as usize;
        }
        let (in_host, out_host) = if window {
            self.device.install(&plan, None)?;
            (Host::Window(PAGE as usize), Host::Window((PAGE + input) as usize))
        } else {
            let pinned = self.pinned;
            let extent32 = u32::try_from(extent).map_err(|_| Error::invalid("graph group output too large"))?;
            let i = self.buffer(false, PAGE as u32, input as u32, Direction::HostToCard)?;
            let o = self.buffer(true, (PAGE + input) as u32, extent32, Direction::CardToHost)?;
            if self.pinned != pinned || self.pinned != self.inputs.len() + self.outputs.len() {
                return Err(Error::runtime("graph group buffers were not registered before the window"));
            }
            let io = (Host::Buffer(i, 0), Host::Buffer(o, 0));
            self.device.install(&plan, Some(io))?;
            io
        };
        self.top_slot -= 1;
        self.groups.push(Group {
            first,
            count,
            slot: slot as u32,
            input: in_host,
            output: out_host,
            input_bytes: input as usize,
            extent: extent as usize,
            offsets,
            compact: compact.is_some(),
        });
        self.account_arena(PAGE + align_page(input + arena));
        Ok(())
    }

    /// Execute the installed plan of `count` graphs from `first` on one shared window input, with the output check if it is on.
    fn execute_group(&mut self, first: usize, count: usize, slot: u32) -> Result<()> {
        match self.output_check {
            Some(_) => self.execute_checked((first, count), slot),
            None => self.device.execute(slot, true),
        }
    }

    /// The group whose first graph is `first`, if one was installed.
    pub fn group_of(&self, first: usize) -> Option<usize> {
        self.groups.iter().position(|g| g.first == first)
    }

    /// Check a later bank with the same device limits as this session, before timed inference.
    /// A later load must still successfully install the groups to use the reported layout.
    pub fn preview_packed_groups(
        &self,
        plan: PackedGroupPreview,
        groups: &[(usize, usize)],
    ) -> Result<PackedGroupStatus> {
        let packed = plan.packed;
        packed.check_specs(groups)?;
        if packed.requested() == 0 {
            return Ok(packed.selection());
        }
        let memory = plan.memory;
        if self.device.info.mem_size < memory.device_bytes() {
            return Err(Error::runtime("resident graphs exceed device memory"));
        }
        let top = self.device.info.mem_size - memory.graph_bytes;
        let caps = &self.fast_caps;
        let max_plans = caps.max_plans.min(dx_uapi::FAST_MAX_PLANS) as usize;
        let max_ops =
            if plan.models.len() <= max_plans && !plan.arena { max_packed_ops(&self.device, caps, top) } else { 0 };
        let models: Vec<_> = plan.models.iter().collect();
        let (_, status) = packed::prepare_groups(
            &plan.paths,
            &models,
            groups,
            (top, PAGE + memory.io_bytes),
            plan.compact_rows,
            (packed, max_ops),
        )?;
        Ok(status)
    }

    /// Realized selection after checking and installing the session's groups.
    pub fn packed_group_status(&self) -> PackedGroupStatus {
        self.packed_group_status
    }

    /// Bytes read back by an installed group, including any gaps between its outputs.
    pub fn group_output_extent(&self, id: usize) -> Option<usize> {
        self.groups.get(id).map(|g| g.extent)
    }

    /// Enable or disable per-dispatch driver ioctl timing for profiling.
    /// Disabled by default so unprofiled runs incur zero clock calls and zero timing-state writes.
    pub fn set_exec_timing(&mut self, enabled: bool) {
        self.exec_timing = enabled && !cfg!(all(not(test), feature = "sim"));
        if !self.exec_timing {
            self.last_exec = None;
        }
    }

    /// Actual dispatch mode and ioctl-only timing of the most recent run (captured strictly around
    /// the driver execute/wait ioctls, excluding host fill/read, completion parsing, and userspace
    /// reap waits), when [`Session::set_exec_timing`] is enabled.
    pub fn last_exec(&self) -> Option<&ExecTiming> {
        self.last_exec.as_ref()
    }

    /// Run group `id` as one batch. `fill` writes the shared input area (encoded layout of the
    /// first member); `read` gets the members' models, the output area (driver-written extent)
    /// and each member's output offset in it. Returns the summed firmware microseconds (the
    /// members overlap, so compare groups by wall time) and the result of `read`.
    pub fn run_group_with<R>(
        &mut self,
        id: usize,
        fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
        read: impl FnOnce(&[&Model], &[u8], &[usize]) -> Result<R>,
    ) -> Result<(u64, R)> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        let g = self.groups.get(id).ok_or_else(|| Error::range("graph group out of range"))?;
        let (first, count, slot, input, output, input_bytes, extent) =
            (g.first, g.count, g.slot, g.input, g.output, g.input_bytes, g.extent);
        fill(&self.graphs[first].model, host_mut(&mut self.device.os, input, input_bytes))?;
        self.pending = true;
        let (exec_res, timing) = measure_exec(self.exec_timing, || match input {
            Host::Window(_) => self.execute_group(first, count, slot),
            Host::Buffer(..) => self.device.execute(slot, true),
        });
        exec_res?;
        let mut us = 0u64;
        for i in 0..count {
            us += u64::from(self.device.result(i)?.inf_time);
        }
        if let Some((start, dur_us)) = timing {
            let span = ExecSpan { start, dur_us, fw_us: us };
            self.last_exec = Some(if count > 1 {
                ExecTiming::ConcurrentBatch { span, count: count as u32 }
            } else {
                ExecTiming::Single(span)
            });
        }
        self.pending = false;
        let models: Vec<&Model> = self.graphs[first..first + count].iter().map(|g| &g.model).collect();
        let r = read(&models, host(&self.device.os, output, extent), &self.groups[id].offsets)?;
        Ok((us, r))
    }

    /// Map the execution window. Coherent DMA memory can be briefly unavailable when host
    /// memory is fragmented, so with `retry` allocation failures are retried a few times.
    fn map_window(&mut self, bytes: usize, retry: bool) -> Result<bool> {
        const WAITS: [u64; 5] = [200, 500, 1000, 2000, 0];
        for &wait_ms in if retry { &WAITS[..] } else { &WAITS[4..] } {
            match self.device.map(bytes)? {
                MapOutcome::Mapped => return Ok(true),
                MapOutcome::Unsupported => return Ok(false),
                MapOutcome::NoMemory if wait_ms > 0 => std::thread::sleep(Duration::from_millis(wait_ms)),
                MapOutcome::NoMemory => {}
            }
        }
        Ok(false)
    }

    fn descriptor(&self, index: usize) -> FastGraph {
        self.graphs[index].descriptor()
    }

    /// Registered buffers for the graphs `select` picks. Returns whether every buffer is pinned.
    fn prepare_buffers(&mut self, select: impl Fn(usize) -> bool) -> Result<bool> {
        let base = self.device.info.mem_addr;
        for i in (0..self.graphs.len()).filter(|&i| select(i)) {
            let (input_bytes, output_bytes) = (self.graphs[i].model.input_bytes, self.graphs[i].model.output_bytes);
            let input = self.buffer(false, PAGE as u32, input_bytes, Direction::HostToCard)?;
            let output = self.buffer(true, PAGE as u32 + input_bytes, output_bytes, Direction::CardToHost)?;
            let g = &mut self.graphs[i];
            g.input = Host::Buffer(input, 0);
            g.output = Host::Buffer(output, 0);
            g.request.input = dx_uapi::Memory { data: 0, base, offset: PAGE as u32, size: input_bytes };
            g.request.output = dx_uapi::Memory { data: 0, base, offset: PAGE as u32 + input_bytes, size: output_bytes };
        }
        Ok(self.pinned == self.inputs.len() + self.outputs.len())
    }

    /// Share one registered buffer per size and direction.
    fn buffer(&mut self, output: bool, offset: u32, bytes: u32, dir: Direction) -> Result<BufferId> {
        self.device.check_range(offset, bytes)?;
        let pool = if output { &self.outputs } else { &self.inputs };
        if let Some(&id) = pool.get(&bytes) {
            return Ok(id);
        }
        if let Some(remaining) = &mut self.dma_remaining {
            let page = dx_uapi::page_size().map_err(|e| Error::system("DMA page size", &e))?;
            let needed = (bytes as usize).div_ceil(page) * page;
            *remaining = remaining
                .checked_sub(needed)
                .ok_or_else(|| Error::runtime("prefill DMA buffers exceed the byte budget"))?;
        }
        let id = self.device.os.alloc(bytes as usize).map_err(|e| Error::system("DMA allocation", &e))?;
        self.pinned += usize::from(self.device.pin(id, bytes, dir)?);
        if output { &mut self.outputs } else { &mut self.inputs }.insert(bytes, id);
        Ok(id)
    }

    /// Whether an optional pair can run: from a window of `window` bytes or from registered buffers.
    fn pair_ready(&self, (input, output): (u32, u32), window: u64) -> bool {
        pair_fits_window((input, output), window)
            || (self.inputs.contains_key(&input) && self.outputs.contains_key(&output))
    }

    /// Register the I/O of the optional pairs that do not fit a window of `window` bytes. `added` lists the
    /// buffers no ordinary graph has asked for. A pair needs both directions, so a buffer without its
    /// partner is given back before the next pair is tried.
    fn register_pairs(&mut self, pairs: &[(u32, u32)], window: u64, added: &mut Vec<PairBuffer>) -> Result<()> {
        let mut refused = BTreeSet::new();
        for &pair in pairs {
            if self.pair_ready(pair, window) {
                continue;
            }
            for (output, bytes) in [(false, pair.0), (true, pair.1)] {
                if refused.contains(&(output, bytes)) || !self.try_pair_buffer(output, bytes, pair.0, added)? {
                    refused.insert((output, bytes));
                    break;
                }
            }
            if !self.pair_ready(pair, window) {
                let ready: Vec<_> = pairs
                    .iter()
                    .filter(|&&p| !pair_fits_window(p, window) && self.pair_ready(p, window))
                    .copied()
                    .collect();
                self.release_pair_buffers(added, |output, bytes| {
                    ready.iter().any(|p| if output { p.1 == bytes } else { p.0 == bytes })
                });
            }
        }
        Ok(())
    }

    /// One registered buffer for an optional pair with `input` bytes of input. `false` when the host or the
    /// driver refuses it, which leaves nothing behind.
    fn try_pair_buffer(&mut self, output: bool, bytes: u32, input: u32, added: &mut Vec<PairBuffer>) -> Result<bool> {
        let (pool, offset, dir) = if output {
            (&mut self.outputs, PAGE + u64::from(input), Direction::CardToHost)
        } else {
            (&mut self.inputs, PAGE, Direction::HostToCard)
        };
        if pool.contains_key(&bytes) {
            return Ok(true);
        }
        if offset + u64::from(bytes) > self.device.info.mem_size {
            return Ok(false);
        }
        let id = match self.device.os.alloc(bytes as usize) {
            Ok(id) => id,
            Err(error) if error.raw_os_error() == Some(libc::ENOMEM) => return Ok(false),
            Err(error) => return Err(Error::system("DMA allocation", &error)),
        };
        match self.device.register(id, bytes, dir) {
            Ok(true) => {
                pool.insert(bytes, id);
                self.pinned += 1;
                added.push(PairBuffer { output, bytes, id });
                return Ok(true);
            }
            Ok(false) => {}
            // The driver can refuse a buffer size or reach its per-file registration limit.
            Err(error) if matches!(error.errno(), Some(libc::EINVAL | libc::ENOSPC)) => {}
            Err(error) => return Err(error),
        }
        self.device.release(id, None);
        Ok(false)
    }

    /// Unregister and free the buffers of optional pairs that `keep` does not name. The driver allows it
    /// until the window is mapped. One it does not let go of stays registered for the whole session, and is
    /// not tried again because an ordinary graph may use it by then.
    fn release_pair_buffers(&mut self, added: &mut Vec<PairBuffer>, keep: impl Fn(bool, u32) -> bool) {
        added.retain(|b| {
            let dir = if b.output { Direction::CardToHost } else { Direction::HostToCard };
            if keep(b.output, b.bytes) {
                return true;
            }
            if self.device.release(b.id, Some((b.bytes, dir))) {
                if b.output { &mut self.outputs } else { &mut self.inputs }.remove(&b.bytes);
                self.pinned -= 1;
            }
            false
        });
    }

    pub fn len(&self) -> usize {
        self.graphs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }

    /// Number of graphs installed on the checked fast execution path (`0..fast_count`).
    pub fn fast_count(&self) -> usize {
        self.fast_count
    }

    pub fn async_supported(&self) -> bool {
        self.async_ok
    }

    /// Whether opt-in async submit+reap is enabled on dxm1-open 3.2+ (defaults to `false`).
    pub fn async_reap(&self) -> bool {
        self.async_reap
    }

    /// Enable or disable opt-in async submit+reap on dxm1-open 3.2+ (defaults to `false`).
    pub fn set_async_reap(&mut self, enabled: bool) {
        self.async_reap = enabled;
    }

    /// True while a request remains incomplete and host DMA memory must stay untouched.
    pub fn is_in_flight(&self) -> bool {
        self.pending || self.async_slot.is_some() || self.device.os.in_flight().is_some()
    }

    /// Submit one graph asynchronously on dxm1-open 3.2+ (`EXEC_SUBMIT`).
    /// Call [`Session::wait_raw_with`] with the same graph index before any other submission
    /// or direct buffer access.
    pub fn submit_raw_with(&mut self, graph: usize, fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>) -> Result<()> {
        if !self.async_ok {
            return Err(Error::runtime("async execution requires dxm1-open 3.2+"));
        }
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        if graph >= self.fast_count {
            return Err(Error::range("graph has no fast plan"));
        }
        let g = self.graphs.get(graph).ok_or_else(|| Error::range("graph index out of range"))?;
        let (in_host, in_bytes) = (g.input, g.request.input.size as usize);
        fill(&self.graphs[graph].model, host_mut(&mut self.device.os, in_host, in_bytes))?;
        self.device.submit_async(graph as u32)?;
        self.pending = true;
        self.async_slot = Some(graph);
        Ok(())
    }

    /// Wait for the in-flight async graph (`EXEC_WAIT`) and read its encoded output area.
    pub fn wait_raw_with<R>(
        &mut self,
        graph: usize,
        read: impl FnOnce(&Model, &[u8]) -> Result<R>,
    ) -> Result<(Response, R)> {
        if !self.pending || self.async_slot != Some(graph) {
            return Err(Error::runtime("no matching async submission"));
        }
        self.device.wait_async(graph as u32)?;
        self.pending = false;
        self.async_slot = None;
        let response = self.device.result(0)?;
        let (out_host, out_bytes) = (self.graphs[graph].output, self.graphs[graph].request.output.size as usize);
        let r = read(&self.graphs[graph].model, host(&self.device.os, out_host, out_bytes))?;
        Ok((response, r))
    }

    pub fn model(&self, graph: usize) -> Result<&Model> {
        self.graphs.get(graph).map(|g| &g.model).ok_or_else(|| Error::range("graph index out of range"))
    }

    /// Phase stamps of the last execution-ABI-3 call when the driver records them
    /// (`fast_trace=1` on dxm1-open 3.1), indexed as [`dx_uapi::FAST_TRACE_NAMES`].
    pub fn fast_trace(&self) -> Option<[u64; dx_uapi::FAST_TRACE_SLOTS]> {
        if self.is_in_flight() {
            return None;
        }
        let at = dx_uapi::FAST_TRACE_OFFSET;
        let bytes = self.device.os.window().get(at..at + 8 * dx_uapi::FAST_TRACE_SLOTS)?;
        let slots: [u64; dx_uapi::FAST_TRACE_SLOTS] =
            std::array::from_fn(|i| u64::from_ne_bytes(bytes[8 * i..8 * i + 8].try_into().expect("8 bytes")));
        (slots[0] == dx_uapi::FAST_TRACE_MAGIC).then_some(slots)
    }

    pub fn residency(&self) -> Residency {
        Residency {
            graphs: self.graphs.len(),
            device_bytes: self.used,
            graph_bytes: self.used.saturating_sub(self.arena_end),
            io_bytes: self.arena_end.saturating_sub(PAGE),
            dma_buffers: self.inputs.len() + self.outputs.len(),
            pinned_buffers: self.pinned,
            mapped_bytes: self.device.os.window_len(),
            spin_us: self.spin,
            batch_capacity: self.batch_capacity,
        }
    }

    /// Run one graph with logical inputs and outputs in model order.
    pub fn run(&mut self, graph: usize, inputs: &[&[u8]], outputs: &mut [&mut [u8]]) -> Result<Response> {
        self.run_layout(graph, inputs, outputs, false)
    }

    fn run_layout(
        &mut self,
        index: usize,
        inputs: &[&[u8]],
        outputs: &mut [&mut [u8]],
        rows: bool,
    ) -> Result<Response> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        let g = self.graphs.get(index).ok_or_else(|| Error::range("graph index out of range"))?;
        if g.model.inputs.len() != inputs.len() || g.model.outputs.len() != outputs.len() {
            return Err(Error::invalid("graph input or output count mismatch"));
        }
        for (t, out) in g.model.outputs.iter().zip(outputs.iter()) {
            if out.len() != t.logical_bytes() {
                return Err(Error::invalid(format!("output size mismatch: {}", t.name)));
            }
        }
        let (in_host, in_bytes) = (g.input, g.request.input.size as usize);
        let (out_host, out_bytes) = (g.output, g.request.output.size as usize);
        let dma = host_mut(&mut self.device.os, in_host, in_bytes);
        for (t, raw) in self.graphs[index].model.inputs.iter().zip(inputs) {
            if rows { pack_rows(t, raw, dma)? } else { t.pack(raw, dma)? }
        }
        let response = self.submit(index)?;
        let dma = host(&self.device.os, out_host, out_bytes);
        let g = &self.graphs[index];
        for (t, raw) in g.model.outputs.iter().zip(outputs.iter_mut()) {
            if rows { unpack_rows(t, dma, raw)? } else { t.unpack(dma, raw)? }
        }
        Ok(response)
    }

    /// Execute graph `index` on its packed input; its output is then in its host range.
    fn submit(&mut self, index: usize) -> Result<Response> {
        let (in_host, out_host) = (self.graphs[index].input, self.graphs[index].output);
        self.serial = self.serial.wrapping_add(1);
        if self.serial == 0 {
            self.serial = 1;
        }
        self.graphs[index].request.req_id = self.serial;
        self.pending = true;
        if self.coherent.get(index) != Some(&true)
            && let Some(c) = &mut self.output_check
        {
            c.drop_pattern();
        }
        let (response, timing) = if self.output_check.is_some() && self.coherent.get(index) == Some(&true) {
            let (res, timing) = measure_exec(self.exec_timing, || self.execute_checked((index, 1), index as u32));
            res?;
            let r = self.device.result(0)?;
            self.last_inf_us[index] = update_inf_estimate(self.last_inf_us[index], r.inf_time);
            let timing = timing
                .map(|(start, dur_us)| ExecTiming::Single(ExecSpan { start, dur_us, fw_us: u64::from(r.inf_time) }));
            (r, timing)
        } else if self.device.os.window_len() != 0 && index < self.fast_count {
            if self.async_ok && self.async_reap {
                let prev = self.last_inf_us[index];
                let wait_us = async_reap_wait_us(prev, self.spin, self.async_margin_us);
                if wait_us > 0 {
                    let deadline = std::time::Instant::now() + Duration::from_micros(u64::from(wait_us));
                    let spin_cap = self.async_spin_cap_us;
                    let async_t = measure_async_ioctls(
                        self.exec_timing,
                        || self.device.os.submit(index as u32).map_err(|e| Error::system("EXEC_SUBMIT", &e)),
                        || wait_until_reap_deadline(deadline, wait_us, spin_cap),
                        |guard| guard.wait().map_err(|e| Error::system("EXEC_WAIT", &e)),
                    )?;
                    let r = self.device.result(0)?;
                    self.last_inf_us[index] = update_inf_estimate(prev, r.inf_time);
                    let timing =
                        async_t.map(|((submit_start, submit_us), (wait_start, wait_us))| ExecTiming::AsyncIoctls {
                            submit: ExecSpan { start: submit_start, dur_us: submit_us, fw_us: 0 },
                            wait: ExecSpan { start: wait_start, dur_us: wait_us, fw_us: u64::from(r.inf_time) },
                        });
                    (r, timing)
                } else {
                    let (res, timing) = measure_exec(self.exec_timing, || self.device.execute(index as u32, false));
                    res?;
                    let r = self.device.result(0)?;
                    self.last_inf_us[index] = update_inf_estimate(prev, r.inf_time);
                    let timing = timing.map(|(start, dur_us)| {
                        ExecTiming::Single(ExecSpan { start, dur_us, fw_us: u64::from(r.inf_time) })
                    });
                    (r, timing)
                }
            } else {
                let (res, timing) = measure_exec(self.exec_timing, || self.device.execute(index as u32, false));
                res?;
                let r = self.device.result(0)?;
                let timing = timing.map(|(start, dur_us)| {
                    ExecTiming::Single(ExecSpan { start, dur_us, fw_us: u64::from(r.inf_time) })
                });
                (r, timing)
            }
        } else {
            let request = self.graphs[index].request;
            let (res, timing) = measure_exec(self.exec_timing, || -> Result<Response> {
                let cmd = if self.submission == Submission::Split {
                    self.device.write_mem(in_host, request.input.offset, request.input.size)?;
                    Command::NpuRunReq
                } else {
                    Command::WriteInputDmaCh0
                };
                self.device
                    .os
                    .run_legacy(cmd, &request, in_host, out_host)
                    .map_err(|(c, e)| Error::system(&format!("DXRT command {}", c as i32), &e))
            });
            let r = res?;
            if r.status != 0 || r.req_id != request.req_id || r.proc_id != request.proc_id || r.dma_ch != 0 {
                return Err(Error::runtime(format!("unexpected completion id={} status={}", r.req_id, r.status)));
            }
            let timing = timing
                .map(|(start, dur_us)| ExecTiming::Single(ExecSpan { start, dur_us, fw_us: u64::from(r.inf_time) }));
            (r, timing)
        };
        if let Some(exec_timing) = timing {
            self.last_exec = Some(exec_timing);
        }
        self.pending = false;
        Ok(response)
    }

    fn check_f32(&self, graph: usize, what: &str) -> Result<()> {
        let m = self.model(graph)?;
        if m.inputs.len() != 1
            || m.outputs.len() != 1
            || m.inputs[0].dtype != DType::F32
            || m.outputs[0].dtype != DType::F32
        {
            return Err(Error::invalid(format!("{what} expects one FP32 input and output")));
        }
        Ok(())
    }

    /// Run a graph with one FP32 input and one FP32 output.
    pub fn run_f32(&mut self, graph: usize, input: &[f32], output: &mut [f32]) -> Result<Response> {
        self.check_f32(graph, "run_f32")?;
        self.run(graph, &[bytemuck::cast_slice(input)], &mut [bytemuck::cast_slice_mut(output)])
    }

    /// Like [`Session::run_f32`] for graphs whose host data is already token-major
    /// (`rows` x `channels`): rows are copied without the channel transpose.
    pub fn run_f32_rows(&mut self, graph: usize, input: &[f32], output: &mut [f32]) -> Result<Response> {
        self.check_f32(graph, "run_f32_rows")?;
        self.run_layout(graph, &[bytemuck::cast_slice(input)], &mut [bytemuck::cast_slice_mut(output)], true)
    }

    /// Run an installed shared-input group with token-major FP32 data.
    /// Output contains each tile's full row tensor in graph order.
    pub fn run_group_f32_rows(&mut self, id: usize, input: &[f32], output: &mut [f32]) -> Result<u64> {
        let group = self.groups.get(id).ok_or_else(|| Error::range("graph group out of range"))?;
        let mut elements = 0;
        for index in group.first..group.first + group.count {
            self.check_f32(index, "run_group_f32_rows")?;
            elements += self.graphs[index].model.outputs[0].elements();
        }
        if output.len() != elements {
            return Err(Error::invalid("wrong concatenated group output size"));
        }
        let (us, ()) = self.run_group_with(
            id,
            |model, dma| pack_rows(&model.inputs[0], bytemuck::cast_slice(input), dma),
            |models, dma, offsets| {
                let mut rest = bytemuck::cast_slice_mut(output);
                for (m, &at) in models.iter().zip(offsets) {
                    let t = &m.outputs[0];
                    let (tile, tail) = rest.split_at_mut(t.logical_bytes());
                    unpack_rows(t, &dma[at..], tile)?;
                    rest = tail;
                }
                Ok(())
            },
        )?;
        Ok(us)
    }

    /// Run an FP32 projection with `fill` writing the logical input vector and `read`
    /// consuming the logical output. The input may be split over several tensors (a K-split
    /// vector): their concatenation in offset order is the logical vector. Dense encodings
    /// that sit back to back are filled and read in place in the transfer area, which saves
    /// the staging copies; other encodings go through scratch buffers. Results equal
    /// [`Session::run`].
    pub fn run_f32_with<R>(
        &mut self,
        graph: usize,
        fill: impl FnOnce(&mut [f32]),
        read: impl FnOnce(&[f32]) -> R,
    ) -> Result<(Response, R)> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        let g = self.graphs.get(graph).ok_or_else(|| Error::range("graph index out of range"))?;
        let v =
            g.vector.as_ref().ok_or_else(|| Error::invalid("projection expects FP32 inputs and one FP32 output"))?;
        let Some((input, output)) = v.direct.clone() else {
            let m = &g.model;
            let sizes: Vec<usize> = m.inputs.iter().map(|t| t.logical_bytes()).collect();
            let mut input = vec![0.0f32; v.elements];
            fill(&mut input);
            let bytes: &[u8] = bytemuck::cast_slice(&input);
            let mut parts: Vec<&[u8]> = vec![&[]; sizes.len()];
            let mut at = 0;
            for &i in &v.order {
                parts[i] = &bytes[at..at + sizes[i]];
                at += sizes[i];
            }
            let mut out = vec![0.0f32; m.outputs[0].elements()];
            let response = self.run(graph, &parts, &mut [bytemuck::cast_slice_mut(&mut out)])?;
            return Ok((response, read(&out)));
        };
        let (in_host, in_bytes) = (g.input, g.request.input.size as usize);
        let (out_host, out_bytes) = (g.output, g.request.output.size as usize);
        let dma = host_mut(&mut self.device.os, in_host, in_bytes);
        fill(bytemuck::try_cast_slice_mut(&mut dma[input]).map_err(|_| Error::runtime("misaligned transfer area"))?);
        let response = self.submit(graph)?;
        let dma = host(&self.device.os, out_host, out_bytes);
        let out = bytemuck::try_cast_slice(&dma[output]).map_err(|_| Error::runtime("misaligned transfer area"))?;
        Ok((response, read(out)))
    }

    /// Borrow the last direct FP32 output slice of `graph` in the transfer area without copying.
    /// Returns `None` while any request is in flight.
    pub fn direct_output_f32(&self, graph: usize) -> Option<&[f32]> {
        if self.is_in_flight() {
            return None;
        }
        let g = self.graphs.get(graph)?;
        let (_, output) = g.vector.as_ref()?.direct.as_ref()?;
        let dma = host(&self.device.os, g.output, g.request.output.size as usize);
        bytemuck::try_cast_slice(&dma[output.clone()]).ok()
    }

    /// Borrow the direct FP32 input slice of `graph` in the transfer area for in-place filling.
    /// Returns `None` while any request is in flight.
    pub fn direct_input_f32_mut(&mut self, graph: usize) -> Option<&mut [f32]> {
        if self.is_in_flight() {
            return None;
        }
        let g = self.graphs.get(graph)?;
        let (input, _) = g.vector.as_ref()?.direct.clone()?;
        let (in_host, in_bytes) = (g.input, g.request.input.size as usize);
        let dma = host_mut(&mut self.device.os, in_host, in_bytes);
        bytemuck::try_cast_slice_mut(&mut dma[input]).ok()
    }

    /// Simultaneously borrow the direct FP32 output of `prev_graph` and mutable FP32 input of `next_graph`
    /// when both live in non-overlapping ranges of the coherent DMA window (100% safe `split_at_mut`).
    /// Returns `None` while any request is in flight.
    pub fn direct_handoff_f32_mut(&mut self, prev_graph: usize, next_graph: usize) -> Option<(&[f32], &mut [f32])> {
        if self.is_in_flight() {
            return None;
        }
        let pg = self.graphs.get(prev_graph)?;
        let ng = self.graphs.get(next_graph)?;
        let (_, pout) = pg.vector.as_ref()?.direct.clone()?;
        let (nin, _) = ng.vector.as_ref()?.direct.clone()?;
        let (Host::Window(poff), Host::Window(noff)) = (pg.output, ng.input) else {
            return None;
        };
        let (p0, p1) = (poff + pout.start, poff + pout.end);
        let (n0, n1) = (noff + nin.start, noff + nin.end);
        let win = self.device.os.window_mut();
        if p1 <= n0 {
            let (left, right) = win.split_at_mut(n0);
            let out_s = bytemuck::try_cast_slice(&left[p0..p1]).ok()?;
            let in_s = bytemuck::try_cast_slice_mut(&mut right[..n1 - n0]).ok()?;
            Some((out_s, in_s))
        } else if n1 <= p0 {
            let (left, right) = win.split_at_mut(p0);
            let in_s = bytemuck::try_cast_slice_mut(&mut left[n0..n1]).ok()?;
            let out_s = bytemuck::try_cast_slice(&right[..p1 - p0]).ok()?;
            Some((out_s, in_s))
        } else {
            None
        }
    }

    /// Execute `graph` whose direct input buffer has already been filled in place.
    pub fn submit_direct(&mut self, graph: usize) -> Result<Response> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        let g = self.graphs.get(graph).ok_or_else(|| Error::range("graph index out of range"))?;
        if g.vector.as_ref().and_then(|v| v.direct.as_ref()).is_none() {
            return Err(Error::invalid("graph does not support direct FP32 I/O"));
        }
        self.submit(graph)
    }

    /// Run two contiguous FP32 graphs back-to-back with their intermediate tensor kept in device DRAM
    /// (`SKIP_OUT` on `first`, `SKIP_IN` on `second`). Pre-installs both fast plans once per pair so
    /// decode incurs zero `FAST_PLAN` ioctls and zero intermediate PCIe traffic.
    pub fn run_f32_pair_chained<R>(
        &mut self,
        first: usize,
        second: usize,
        fill: impl FnOnce(&mut [f32]),
        read: impl FnOnce(&[f32]) -> R,
    ) -> Result<(Response, Response, R)> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        let mid_len = {
            let ma = self.model(first)?;
            let mb = self.model(second)?;
            validate_chained_f32_pair(
                ma,
                self.graphs[first].vector.is_some(),
                mb,
                self.graphs[second].vector.is_some(),
            )?
        };
        let direct = self.device.os.window_len() != 0
            && self.coherent.get(first) == Some(&true)
            && self.coherent.get(second) == Some(&true)
            && self.graphs.get(first).and_then(|g| g.vector.as_ref()).and_then(|v| v.direct.as_ref()).is_some()
            && self.graphs.get(second).and_then(|g| g.vector.as_ref()).and_then(|v| v.direct.as_ref()).is_some();
        let (a_in, a_out, a_arena, b_in, b_out, b_arena, io_match) = {
            let ma = self.model(first)?;
            let mb = self.model(second)?;
            let io_match = {
                let (a, b) = (&ma.outputs[0], &mb.inputs[0]);
                a.dtype == b.dtype
                    && a.shape == b.shape
                    && a.offset == 0
                    && b.offset == 0
                    && a.bytes as usize == a.logical_bytes()
                    && b.bytes as usize == b.logical_bytes()
                    && ma.output_bytes == a.bytes
                    && mb.input_bytes == b.bytes
                    && (a.batch, a.rows, a.channels, a.stride, a.transpose)
                        == (b.batch, b.rows, b.channels, b.stride, b.transpose)
            };
            (
                ma.input_bytes,
                ma.output_bytes,
                ma.output_arena,
                mb.input_bytes,
                mb.output_bytes,
                mb.output_arena,
                io_match,
            )
        };
        let arena_need = PAGE + u64::from(a_in) + u64::from(a_arena).max(u64::from(b_in) + u64::from(b_arena));
        let host_need = PAGE as usize + (b_in as usize + b_out as usize).max(a_in as usize);
        if !direct
            || !io_match
            || a_out != b_in
            || arena_need > PAGE + self.device_available
            || host_need > self.device.os.window_len()
        {
            let mut mid = vec![0.0f32; mid_len];
            let (r0, ()) = self.run_f32_with(first, fill, |y| mid.copy_from_slice(&y[..mid_len]))?;
            let s0 = if self.exec_timing { self.last_exec.as_ref().and_then(ExecTiming::as_single) } else { None };
            let (r1, res) = self.run_f32_with(second, |dst| dst.copy_from_slice(&mid), read)?;
            if self.exec_timing
                && let (Some(a), Some(b)) = (s0, self.last_exec.as_ref().and_then(ExecTiming::as_single))
            {
                self.last_exec = Some(ExecTiming::SerialBatch(vec![(first, a), (second, b)]));
            }
            return Ok((r0, r1, res));
        }
        let (slot_a, slot_b) = match self.chained_pairs.get(&(first, second)).copied() {
            Some(pair) => pair,
            None => {
                if self.top_slot < self.fast_count + 3 + self.chain.len() {
                    return Err(Error::runtime("fast plan table full"));
                }
                let slot_b = (self.top_slot - 1) as u32;
                let slot_a = (self.top_slot - 2) as u32;
                let mut plan_a = Plan {
                    slot: slot_a,
                    count: 1,
                    flags: SKIP_OUT,
                    spin_us: self.spin,
                    input_offset: PAGE as u32,
                    input_bytes: a_in,
                    ..Plan::default()
                };
                plan_a.graph[0] = self.descriptor(first);
                let mut plan_b = Plan {
                    slot: slot_b,
                    count: 1,
                    flags: SKIP_IN,
                    spin_us: self.spin,
                    input_offset: PAGE as u32 + a_in,
                    input_bytes: b_in,
                    ..Plan::default()
                };
                plan_b.graph[0] = self.descriptor(second);
                self.device.install(&plan_a, None)?;
                self.device.install(&plan_b, None)?;
                self.top_slot -= 2;
                self.chained_pairs.insert((first, second), (slot_a, slot_b));
                (slot_a, slot_b)
            }
        };
        if arena_need > self.arena_end {
            self.used += arena_need - self.arena_end;
            self.arena_end = arena_need;
        }
        let in_range = self.graphs[first].vector.as_ref().unwrap().direct.as_ref().unwrap().0.clone();
        let out_range = self.graphs[second].vector.as_ref().unwrap().direct.as_ref().unwrap().1.clone();
        let dma = host_mut(&mut self.device.os, Host::Window(PAGE as usize), a_in as usize);
        fill(bytemuck::try_cast_slice_mut(&mut dma[in_range]).map_err(|_| Error::runtime("misaligned transfer area"))?);
        self.pending = true;
        let (res0, t0) = measure_exec(self.exec_timing, || self.device.execute(slot_a, false));
        res0?;
        let r0 = self.device.result(0)?;
        let (res1, t1) = measure_exec(self.exec_timing, || self.device.execute(slot_b, false));
        res1?;
        let r1 = self.device.result(0)?;
        if let (Some((start, d0)), Some((_, d1))) = (t0, t1) {
            self.last_exec = Some(ExecTiming::Single(ExecSpan {
                start,
                dur_us: d0 + d1,
                fw_us: u64::from(r0.inf_time) + u64::from(r1.inf_time),
            }));
        }
        self.pending = false;
        let dma = host(&self.device.os, Host::Window(PAGE as usize + b_in as usize), b_out as usize);
        let out = bytemuck::try_cast_slice(&dma[out_range]).map_err(|_| Error::runtime("misaligned transfer area"))?;
        Ok((r0, r1, read(out)))
    }

    /// Run graph `graph` on its encoded transfer areas: `fill` writes the whole input area
    /// (tensor offsets, strides and padding as the model declares them) and `read` sees the
    /// whole output area. Nothing is packed or unpacked.
    pub fn run_raw_with<R>(
        &mut self,
        graph: usize,
        fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
        read: impl FnOnce(&Model, &[u8]) -> Result<R>,
    ) -> Result<(Response, R)> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        let g = self.graphs.get(graph).ok_or_else(|| Error::range("graph index out of range"))?;
        let (in_host, in_bytes) = (g.input, g.request.input.size as usize);
        let (out_host, out_bytes) = (g.output, g.request.output.size as usize);
        fill(&self.graphs[graph].model, host_mut(&mut self.device.os, in_host, in_bytes))?;
        let response = self.submit(graph)?;
        let r = read(&self.graphs[graph].model, host(&self.device.os, out_host, out_bytes))?;
        Ok((response, r))
    }

    /// Byte offset of graph `first + i`'s output area in a [`Session::run_batch_raw_with`]
    /// batch, from the start of its shared input area.
    pub fn batch_output_offset(&self, first: usize, count: usize, i: usize) -> Result<usize> {
        if count == 0 || i >= count || first >= self.graphs.len() || count > self.graphs.len() - first {
            return Err(Error::range("invalid graph range"));
        }
        let models = &self.graphs[first..first + count];
        let input = models.iter().map(|g| g.model.input_bytes as usize).max().unwrap_or(0);
        Ok(input + models[..i].iter().map(|g| g.model.output_arena as usize).sum::<usize>())
    }

    /// Run `count` consecutive window graphs as one batch on different inputs: one input
    /// area, sized for the largest graph input, is shared and each graph reads its own
    /// tensors from it. `fill` writes that area; `read` sees it followed by every output area
    /// (graph `i` at [`Session::batch_output_offset`]). Returns the summed firmware
    /// microseconds and the result of `read`.
    pub fn run_batch_raw_with<R>(
        &mut self,
        first: usize,
        count: usize,
        fill: impl FnOnce(&mut [u8]),
        read: impl FnOnce(&[u8]) -> R,
    ) -> Result<(u64, R)> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        if count < 2
            || count > self.batch_capacity as usize
            || first >= self.graphs.len()
            || count > self.graphs.len() - first
        {
            return Err(Error::invalid("invalid raw batch"));
        }
        if !self.coherent[first..first + count].iter().all(|&c| c) {
            return Err(Error::invalid("raw batches need window graphs"));
        }
        let models = &self.graphs[first..first + count];
        let input = models.iter().map(|g| g.model.input_bytes).max().unwrap_or(0);
        let mut required = u64::from(input);
        let mut extent = u64::from(input);
        for (k, g) in models.iter().enumerate() {
            required += u64::from(g.model.output_arena);
            extent += u64::from(if k + 1 < count { g.model.output_arena } else { g.model.output_bytes });
        }
        if required > self.available || extent + PAGE > self.device.os.window_len() as u64 {
            return Err(Error::invalid("raw batch exceeds the window"));
        }
        let slot = match self.raw_batches.get(&(first, count)) {
            Some(&slot) => slot,
            None => {
                if self.top_slot < self.fast_count + 2 + self.chain.len() {
                    return Err(Error::runtime("no execution plan slot left"));
                }
                let slot = (self.top_slot - 1) as u32;
                let mut plan = Plan {
                    slot,
                    count: count as u32,
                    spin_us: self.spin,
                    input_offset: PAGE as u32,
                    input_bytes: input,
                    ..Plan::default()
                };
                for (p, graph) in plan.graph.iter_mut().zip(first..first + count) {
                    *p = self.descriptor(graph);
                }
                self.device.install(&plan, None)?;
                self.top_slot -= 1;
                self.raw_batches.insert((first, count), slot);
                slot
            }
        };
        let (start, input) = (PAGE as usize, input as usize);
        fill(&mut self.device.os.window_mut()[start..start + input]);
        self.pending = true;
        let (exec_res, timing) = measure_exec(self.exec_timing, || self.device.execute(slot, true));
        exec_res?;
        let mut us = 0u64;
        for i in 0..count {
            us += u64::from(self.device.result(i)?.inf_time);
        }
        if let Some((start, dur_us)) = timing {
            let span = ExecSpan { start, dur_us, fw_us: us };
            self.last_exec = Some(if count > 1 {
                ExecTiming::ConcurrentBatch { span, count: count as u32 }
            } else {
                ExecTiming::Single(span)
            });
        }
        self.pending = false;
        Ok((us, read(&self.device.os.window()[start..start + extent as usize])))
    }

    /// Run a linear chain of one-input, one-output graphs; adjacent tensors must have the
    /// same shape and type. With execution ABI 3 and identical dense encodings the
    /// intermediates stay in device memory (`SKIP_OUT`/`SKIP_IN` plans); otherwise each
    /// step goes through the host. Use it only where no host computation sits between the
    /// graphs.
    pub fn run_chain(&mut self, graphs: &[usize], input: &[u8], output: &mut [u8]) -> Result<ChainResult> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        if graphs.is_empty() {
            return Err(Error::invalid("empty graph chain"));
        }
        let mut direct = graphs.len() > 1
            && graphs.iter().all(|&i| self.coherent.get(i) == Some(&true))
            && self.fast_count + 1 + graphs.len() <= self.top_slot;
        let (mut offset, mut arena_end) = (PAGE, PAGE);
        let mut previous: Option<&Model> = None;
        for &index in graphs {
            let m = self.model(index)?;
            if m.inputs.len() != 1 || m.outputs.len() != 1 {
                return Err(Error::invalid("chain graphs must have one input and one output"));
            }
            if let Some(p) = previous {
                let (a, b) = (&p.outputs[0], &m.inputs[0]);
                if a.dtype != b.dtype || a.shape != b.shape {
                    return Err(Error::invalid("chain tensor type or shape mismatch"));
                }
                // The previous output must already be the exact next input, padding included.
                direct &= a.offset == 0
                    && b.offset == 0
                    && a.bytes as usize == a.logical_bytes()
                    && b.bytes as usize == b.logical_bytes()
                    && p.output_bytes == a.bytes
                    && m.input_bytes == b.bytes
                    && (a.batch, a.rows, a.channels, a.stride, a.transpose)
                        == (b.batch, b.rows, b.channels, b.stride, b.transpose);
            }
            arena_end = arena_end.max(offset + u64::from(m.input_bytes) + u64::from(m.output_arena));
            offset += u64::from(m.input_bytes);
            previous = Some(m);
        }
        let (first, last) = (self.model(graphs[0])?, self.model(graphs[graphs.len() - 1])?);
        if input.len() != first.inputs[0].logical_bytes() || output.len() != last.outputs[0].logical_bytes() {
            return Err(Error::invalid("chain input or output size mismatch"));
        }
        direct &= arena_end <= PAGE + self.device_available;
        if !direct {
            let mut us = 0u64;
            let mut serial = self.exec_timing.then(|| Vec::with_capacity(graphs.len()));
            let mut current = input.to_vec();
            for (i, &index) in graphs.iter().enumerate() {
                let bytes = self.model(index)?.outputs[0].logical_bytes();
                if i + 1 == graphs.len() {
                    us += u64::from(self.run(index, &[&current], &mut [&mut *output])?.inf_time);
                } else {
                    let mut next = vec![0u8; bytes];
                    us += u64::from(self.run(index, &[&current], &mut [&mut next])?.inf_time);
                    current = next;
                }
                if let Some(items) = serial.as_mut()
                    && let Some(exec) = self.last_exec.as_ref().and_then(ExecTiming::as_single)
                {
                    items.push((index, exec));
                }
            }
            if let Some(items) = serial {
                self.last_exec = Some(ExecTiming::SerialBatch(items));
            }
            return Ok(ChainResult { firmware_us: us, device_resident: false });
        }
        let base = self.fast_count + 1; // The slot before is the shared-input batch plan.
        if self.chain != graphs {
            self.chain.clear();
            let mut offset = PAGE as u32;
            for (i, &index) in graphs.iter().enumerate() {
                let input_bytes = self.graphs[index].model.input_bytes;
                let mut plan = Plan {
                    slot: (base + i) as u32,
                    count: 1,
                    flags: if i > 0 { SKIP_IN } else { 0 } | if i + 1 < graphs.len() { SKIP_OUT } else { 0 },
                    spin_us: self.spin,
                    input_offset: offset,
                    input_bytes,
                    ..Plan::default()
                };
                plan.graph[0] = self.descriptor(index);
                self.device.install(&plan, None)?;
                offset += input_bytes;
            }
            self.chain = graphs.to_vec();
        }
        self.account_arena(arena_end);
        // The mapping mirrors each plan: result page, that plan's input, then its output.
        let last = &self.graphs[graphs[graphs.len() - 1]].model;
        let (first_bytes, start, last_out) = (
            self.graphs[graphs[0]].model.input_bytes as usize,
            PAGE as usize + last.input_bytes as usize,
            last.output_bytes as usize,
        );
        let window = &mut self.device.os.window_mut()[PAGE as usize..PAGE as usize + first_bytes];
        self.graphs[graphs[0]].model.inputs[0].pack(input, window)?;
        self.pending = true;
        let mut us = 0u64;
        let mut first_start = None;
        let mut total_dur_us = 0.0f64;
        for i in 0..graphs.len() {
            let (res, timing) = measure_exec(self.exec_timing, || self.device.execute((base + i) as u32, false));
            res?;
            if let Some((start, dur_us)) = timing {
                if first_start.is_none() {
                    first_start = Some(start);
                }
                total_dur_us += dur_us;
            }
            us += u64::from(self.device.result(0)?.inf_time);
        }
        if let Some(start) = first_start {
            self.last_exec = Some(ExecTiming::Single(ExecSpan { start, dur_us: total_dur_us, fw_us: us }));
        }
        let tensor = &self.graphs[graphs[graphs.len() - 1]].model.outputs[0];
        tensor.unpack(&self.device.os.window()[start..start + last_out], output)?;
        self.pending = false;
        Ok(ChainResult { firmware_us: us, device_resident: true })
    }

    /// Run `count` consecutive independent FP32 graphs on one shared input. Outputs are
    /// concatenated in graph order. Returns the summed firmware microseconds.
    pub fn run_shared_f32(&mut self, first: usize, count: usize, input: &[f32], output: &mut [f32]) -> Result<u64> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        if count == 0 || first >= self.graphs.len() || count > self.graphs.len() - first {
            return Err(Error::range("invalid graph range"));
        }
        let initial = &self.graphs[first].model;
        let mut remaining = output.len();
        let mut required = u64::from(initial.input_bytes);
        for g in &self.graphs[first..first + count] {
            let m = &g.model;
            let (i0, t0) = (&initial.inputs[0], m.inputs.first());
            let compatible = m.inputs.len() == 1
                && m.outputs.len() == 1
                && m.inputs[0].dtype == DType::F32
                && m.outputs[0].dtype == DType::F32
                && m.inputs[0].elements() == input.len()
                && m.outputs[0].elements() <= remaining
                && m.input_bytes == initial.input_bytes
                && t0.is_some_and(|t| t.shape == i0.shape && t.offset == i0.offset && t.transpose == i0.transpose)
                && t0.is_some_and(|t| t.stride == i0.stride && t.bytes == i0.bytes);
            if !compatible {
                return Err(Error::invalid("incompatible shared FP32 tensors"));
            }
            remaining -= m.outputs[0].elements();
            required += u64::from(m.output_arena);
        }
        if remaining != 0 {
            return Err(Error::invalid("wrong concatenated output size"));
        }
        let window = self.device.os.window_len() as u64;
        let all_window = self.coherent.get(first..first + count).is_some_and(|c| c.iter().all(|&c| c));
        if count == 1
            || !all_window
            || count > self.batch_capacity as usize
            || required > self.available
            || required + PAGE > window
        {
            let mut us = 0u64;
            let mut serial = (self.exec_timing && count > 1).then(|| Vec::with_capacity(count));
            let mut rest = output;
            for i in 0..count {
                let n = self.graphs[first + i].model.outputs[0].elements();
                let (head, tail) = rest.split_at_mut(n);
                us += u64::from(self.run_f32(first + i, input, head)?.inf_time);
                if let Some(items) = serial.as_mut()
                    && let Some(exec) = self.last_exec.as_ref().and_then(ExecTiming::as_single)
                {
                    items.push((first + i, exec));
                }
                rest = tail;
            }
            if let Some(items) = serial {
                self.last_exec = Some(ExecTiming::SerialBatch(items));
            }
            return Ok(us);
        }
        let slot = self.fast_count as u32;
        if self.batch != Some((first, count)) {
            let mut plan = Plan {
                slot,
                count: count as u32,
                spin_us: self.spin,
                input_offset: PAGE as u32,
                input_bytes: initial.input_bytes,
                ..Plan::default()
            };
            for (slot, graph) in plan.graph.iter_mut().zip(first..first + count) {
                *slot = self.descriptor(graph);
            }
            self.device.install(&plan, None)?;
            self.batch = Some((first, count));
        }
        let input_bytes = initial.input_bytes as usize;
        let window = &mut self.device.os.window_mut()[PAGE as usize..PAGE as usize + input_bytes];
        self.graphs[first].model.inputs[0].pack_f32(input, window)?;
        self.pending = true;
        let (exec_res, timing) = measure_exec(self.exec_timing, || self.execute_group(first, count, slot));
        exec_res?;
        let mut us = 0u64;
        let mut src = PAGE as usize + input_bytes;
        let mut rest = output;
        for i in 0..count {
            us += u64::from(self.device.result(i)?.inf_time);
            let m = &self.graphs[first + i].model;
            let n = m.outputs[0].elements();
            let (head, tail) = rest.split_at_mut(n);
            m.outputs[0].unpack_f32(&self.device.os.window()[src..src + m.output_bytes as usize], head)?;
            rest = tail;
            src += m.output_arena as usize;
        }
        if let Some((start, dur_us)) = timing {
            self.last_exec =
                Some(ExecTiming::ConcurrentBatch { span: ExecSpan { start, dur_us, fw_us: us }, count: count as u32 });
        }
        self.pending = false;
        Ok(us)
    }

    /// Run `count` single-input FP32 graphs sharing `input` and return `(device_us, argmax)`
    /// over the first `vocab` concatenated logits without copying out of the coherent window.
    pub fn run_shared_f32_argmax(
        &mut self,
        first: usize,
        count: usize,
        input: &[f32],
        vocab: usize,
    ) -> Result<(u64, usize)> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        if count == 0 || first >= self.graphs.len() || count > self.graphs.len() - first {
            return Err(Error::range("invalid graph range"));
        }
        let initial = &self.graphs[first].model;
        let mut total = 0usize;
        let mut required = u64::from(initial.input_bytes);
        let mut all_plain = true;
        for g in &self.graphs[first..first + count] {
            let m = &g.model;
            let (i0, t0) = (&initial.inputs[0], m.inputs.first());
            let compatible = m.inputs.len() == 1
                && m.outputs.len() == 1
                && m.inputs[0].dtype == DType::F32
                && m.outputs[0].dtype == DType::F32
                && m.inputs[0].elements() == input.len()
                && m.input_bytes == initial.input_bytes
                && t0.is_some_and(|t| t.shape == i0.shape && t.offset == i0.offset && t.transpose == i0.transpose)
                && t0.is_some_and(|t| t.stride == i0.stride && t.bytes == i0.bytes);
            if !compatible {
                return Err(Error::invalid("incompatible shared FP32 tensors"));
            }
            all_plain &= m.outputs[0].plain();
            total += m.outputs[0].elements();
            required = required
                .checked_add(u64::from(m.output_arena))
                .ok_or_else(|| Error::invalid("shared batch output size overflow"))?;
        }
        if vocab == 0 || vocab > total {
            return Err(Error::invalid("invalid vocab length for argmax"));
        }
        let window = self.device.os.window_len() as u64;
        let all_window = self.coherent.get(first..first + count).is_some_and(|c| c.iter().all(|&c| c));
        if count == 1
            || !all_window
            || !all_plain
            || count > self.batch_capacity as usize
            || required > self.available
            || required.checked_add(PAGE).is_none_or(|end| end > window)
        {
            let mut buf = vec![0.0f32; total];
            let us = self.run_shared_f32(first, count, input, &mut buf)?;
            return Ok((us, slice_argmax(&buf[..vocab])));
        }
        let slot = self.fast_count as u32;
        if self.batch != Some((first, count)) {
            let mut plan = Plan {
                slot,
                count: count as u32,
                spin_us: self.spin,
                input_offset: PAGE as u32,
                input_bytes: initial.input_bytes,
                ..Plan::default()
            };
            for (slot, graph) in plan.graph.iter_mut().zip(first..first + count) {
                *slot = self.descriptor(graph);
            }
            self.device.install(&plan, None)?;
            self.batch = Some((first, count));
        }
        let input_bytes = initial.input_bytes as usize;
        let win_in = &mut self.device.os.window_mut()[PAGE as usize..PAGE as usize + input_bytes];
        self.graphs[first].model.inputs[0].pack_f32(input, win_in)?;
        self.pending = true;
        // Multi-graph batch plans always execute via EXEC_BATCH (never EXEC_SUBMIT).
        let (exec_res, timing) = measure_exec(self.exec_timing, || self.execute_group(first, count, slot));
        exec_res?;
        let mut us = 0u64;
        let mut src = PAGE as usize + input_bytes;
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut seen = 0usize;
        for i in 0..count {
            us += u64::from(self.device.result(i)?.inf_time);
            let m = &self.graphs[first + i].model;
            let n = m.outputs[0].elements();
            let take = n.min(vocab.saturating_sub(seen));
            if take > 0 {
                let off = m.outputs[0].offset as usize;
                let raw = &self.device.os.window()[src + off..src + off + take * 4];
                let (local_idx, local_val) = bytes_f32_argmax(raw);
                if local_val > best_val {
                    best_val = local_val;
                    best_idx = seen + local_idx;
                }
            }
            seen += n;
            src += m.output_arena as usize;
        }
        if let Some((start, dur_us)) = timing {
            self.last_exec =
                Some(ExecTiming::ConcurrentBatch { span: ExecSpan { start, dur_us, fw_us: us }, count: count as u32 });
        }
        self.pending = false;
        Ok((us, best_idx))
    }

    /// Like [`Session::run_shared_f32`], with `fill` writing the shared logical input and
    /// `read` consuming each shard's logical output in graph order. Dense tensors in the
    /// coherent window are filled and read in place without staging copies.
    pub fn run_shared_f32_with(
        &mut self,
        first: usize,
        count: usize,
        fill: impl FnOnce(&mut [f32]),
        mut read: impl FnMut(usize, &[f32]),
    ) -> Result<u64> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        if count == 0 || first >= self.graphs.len() || count > self.graphs.len() - first {
            return Err(Error::range("invalid graph range"));
        }
        let initial = &self.graphs[first].model;
        if initial.inputs.len() != 1 || initial.inputs[0].dtype != DType::F32 {
            return Err(Error::invalid("incompatible shared FP32 tensors"));
        }
        let input_elems = initial.inputs[0].elements();
        let mut required = u64::from(initial.input_bytes);
        for g in &self.graphs[first..first + count] {
            let m = &g.model;
            let (i0, t0) = (&initial.inputs[0], m.inputs.first());
            let compatible = m.inputs.len() == 1
                && m.outputs.len() == 1
                && m.inputs[0].dtype == DType::F32
                && m.outputs[0].dtype == DType::F32
                && m.inputs[0].elements() == input_elems
                && m.input_bytes == initial.input_bytes
                && t0.is_some_and(|t| t.shape == i0.shape && t.offset == i0.offset && t.transpose == i0.transpose)
                && t0.is_some_and(|t| t.stride == i0.stride && t.bytes == i0.bytes);
            if !compatible {
                return Err(Error::invalid("incompatible shared FP32 tensors"));
            }
            required = required
                .checked_add(u64::from(m.output_arena))
                .ok_or_else(|| Error::invalid("shared batch output size overflow"))?;
        }
        if count == 1 {
            let (r, ()) = self.run_f32_with(first, fill, |y| read(0, y))?;
            return Ok(u64::from(r.inf_time));
        }
        let window = self.device.os.window_len() as u64;
        let all_window = self.coherent.get(first..first + count).is_some_and(|c| c.iter().all(|&c| c));
        if !all_window
            || count > self.batch_capacity as usize
            || required > self.available
            || required.checked_add(PAGE).is_none_or(|end| end > window)
        {
            let mut input = vec![0.0f32; input_elems];
            fill(&mut input);
            let mut us = 0u64;
            let mut serial = self.exec_timing.then(|| Vec::with_capacity(count));
            for i in 0..count {
                let (r, ()) = self.run_f32_with(first + i, |dst| dst.copy_from_slice(&input), |y| read(i, y))?;
                us += u64::from(r.inf_time);
                if let Some(items) = serial.as_mut()
                    && let Some(exec) = self.last_exec.as_ref().and_then(ExecTiming::as_single)
                {
                    items.push((first + i, exec));
                }
            }
            if let Some(items) = serial {
                self.last_exec = Some(ExecTiming::SerialBatch(items));
            }
            return Ok(us);
        }
        let slot = self.fast_count as u32;
        if self.batch != Some((first, count)) {
            let mut plan = Plan {
                slot,
                count: count as u32,
                spin_us: self.spin,
                input_offset: PAGE as u32,
                input_bytes: initial.input_bytes,
                ..Plan::default()
            };
            for (slot, graph) in plan.graph.iter_mut().zip(first..first + count) {
                *slot = self.descriptor(graph);
            }
            self.device.install(&plan, None)?;
            self.batch = Some((first, count));
        }
        let input_bytes = self.graphs[first].model.input_bytes as usize;
        let direct_in = self.graphs[first].vector.as_ref().and_then(|v| v.direct.as_ref().map(|(r, _)| r.clone()));
        let mut filled = false;
        let mut fill = Some(fill);
        if let Some(in_range) = direct_in {
            let area = &mut self.device.os.window_mut()[PAGE as usize..PAGE as usize + input_bytes];
            if let Some(slice) = area.get_mut(in_range)
                && let Ok(dst) = bytemuck::try_cast_slice_mut(slice)
            {
                (fill.take().expect("fill called once"))(dst);
                filled = true;
            }
        }
        if !filled {
            let mut input = vec![0.0f32; input_elems];
            (fill.take().expect("fill called once"))(&mut input);
            let window = &mut self.device.os.window_mut()[PAGE as usize..PAGE as usize + input_bytes];
            self.graphs[first].model.inputs[0].pack_f32(&input, window)?;
        }
        self.pending = true;
        let (exec_res, timing) = measure_exec(self.exec_timing, || self.execute_group(first, count, slot));
        exec_res?;
        let mut us = 0u64;
        let mut src = PAGE as usize + input_bytes;
        let mut scratch = Vec::new();
        for i in 0..count {
            us += u64::from(self.device.result(i)?.inf_time);
            let g = &self.graphs[first + i];
            let m = &g.model;
            let out_end = src
                .checked_add(m.output_bytes as usize)
                .ok_or_else(|| Error::runtime("batch output window offset overflow"))?;
            let area = self
                .device
                .os
                .window()
                .get(src..out_end)
                .ok_or_else(|| Error::runtime("batch output exceeds transfer window"))?;
            if let Some((_, out_range)) = g.vector.as_ref().and_then(|v| v.direct.as_ref())
                && let Some(slice) = area.get(out_range.clone())
                && let Ok(out) = bytemuck::try_cast_slice(slice)
            {
                read(i, out);
            } else {
                let n = m.outputs[0].elements();
                scratch.resize(n, 0.0);
                m.outputs[0].unpack_f32(area, &mut scratch)?;
                read(i, &scratch);
            }
            src = src
                .checked_add(m.output_arena as usize)
                .ok_or_else(|| Error::runtime("batch output arena offset overflow"))?;
        }
        if let Some((start, dur_us)) = timing {
            self.last_exec =
                Some(ExecTiming::ConcurrentBatch { span: ExecSpan { start, dur_us, fw_us: us }, count: count as u32 });
        }
        self.pending = false;
        Ok(us)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(slot) = self.async_slot
            && self.device.wait_async(slot as u32).is_ok()
        {
            self.async_slot = None;
            self.pending = false;
        }
        if let Some(report) = self.output_check_report() {
            eprintln!("{report}");
        }
    }
}

fn slice_argmax_val(xs: &[f32]) -> (usize, f32) {
    const BLK: usize = 256;
    const LANES: usize = 16;
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (bi, blk) in xs.chunks(BLK).enumerate() {
        let (chunks, tail) = blk.as_chunks::<LANES>();
        let mut lanes = [f32::NEG_INFINITY; LANES];
        for ch in chunks {
            for l in 0..LANES {
                if ch[l] > lanes[l] {
                    lanes[l] = ch[l];
                }
            }
        }
        let mut bmax = f32::NEG_INFINITY;
        for v in lanes {
            if v > bmax {
                bmax = v;
            }
        }
        for &v in tail {
            if v > bmax {
                bmax = v;
            }
        }
        if bmax > best_v {
            let base = bi * BLK;
            for (j, &v) in blk.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = base + j;
                }
            }
        }
    }
    (best_i, best_v)
}

fn slice_argmax(xs: &[f32]) -> usize {
    slice_argmax_val(xs).0
}

fn bytes_f32_argmax(raw: &[u8]) -> (usize, f32) {
    if let Ok(xs) = bytemuck::try_cast_slice::<u8, f32>(raw) {
        return slice_argmax_val(xs);
    }
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
        let v = f32::from_le_bytes(*chunk);
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v)
}

fn host_mut(os: &mut OsDevice, host: Host, bytes: usize) -> &mut [u8] {
    match host {
        Host::Window(offset) => &mut os.window_mut()[offset..offset + bytes],
        Host::Buffer(id, offset) => &mut os.buffer_mut(id)[offset..offset + bytes],
    }
}

fn host(os: &OsDevice, host: Host, bytes: usize) -> &[u8] {
    match host {
        Host::Window(offset) => &os.window()[offset..offset + bytes],
        Host::Buffer(id, offset) => &os.buffer(id)[offset..offset + bytes],
    }
}

/// FP32 inputs and one FP32 output: the input tensors in offset order, and whether they are
/// dense and back to back (in name order when there are several), so that the logical input
/// vector can be written in place.
fn vector_inputs(m: &Model) -> Result<(Vec<usize>, bool)> {
    if m.inputs.is_empty()
        || m.outputs.len() != 1
        || m.outputs[0].dtype != DType::F32
        || m.inputs.iter().any(|t| t.dtype != DType::F32)
    {
        return Err(Error::invalid("projection expects FP32 inputs and one FP32 output"));
    }
    let mut order: Vec<usize> = (0..m.inputs.len()).collect();
    order.sort_by_key(|&i| m.inputs[i].offset);
    let mut next = m.inputs[order[0]].offset;
    let mut contiguous = true;
    for (k, &i) in order.iter().enumerate() {
        let t = &m.inputs[i];
        let named = k == 0 || m.inputs[order[k - 1]].name < t.name;
        contiguous &= dense(t) && t.offset == next && named && (order.len() == 1 || t.rows == 1);
        next = t.offset + t.bytes;
    }
    Ok((order, contiguous))
}

/// Token-major FP32 rows: copy each `channels`-wide row and zero its padding.
fn pack_rows(t: &dxnn::Tensor, raw: &[u8], dma: &mut [u8]) -> Result<()> {
    if raw.len() != t.logical_bytes() || dma.len() < t.offset as usize + t.bytes as usize {
        return Err(Error::invalid(format!("input size mismatch: {}", t.name)));
    }
    let width = t.channels * 4;
    let region = &mut dma[t.offset as usize..t.offset as usize + t.bytes as usize];
    if width == t.stride {
        region[..raw.len()].copy_from_slice(raw);
        return Ok(());
    }
    for (row, src) in region.chunks_exact_mut(t.stride).zip(raw.chunks_exact(width)) {
        row[..width].copy_from_slice(src);
        row[width..].fill(0);
    }
    Ok(())
}

fn unpack_rows(t: &dxnn::Tensor, dma: &[u8], raw: &mut [u8]) -> Result<()> {
    if dma.len() < t.offset as usize + t.bytes as usize {
        return Err(Error::invalid(format!("output extent mismatch: {}", t.name)));
    }
    let width = t.channels * 4;
    let region = &dma[t.offset as usize..t.offset as usize + t.bytes as usize];
    if width == t.stride {
        let n = raw.len();
        raw.copy_from_slice(&region[..n]);
        return Ok(());
    }
    for (row, dst) in region.chunks_exact(t.stride).zip(raw.chunks_exact_mut(width)) {
        dst.copy_from_slice(&row[..width]);
    }
    Ok(())
}

/// A registered buffer that only optional pairs use.
#[derive(Debug)]
struct PairBuffer {
    output: bool,
    bytes: u32,
    id: BufferId,
}

fn pair_fits_window((input, output): (u32, u32), window: u64) -> bool {
    PAGE + u64::from(input) + u64::from(output) <= window
}

/// Indices of graphs that still require host DMA buffers.
/// When `coherent` is `Some`, only non-coherent graphs are selected; when `None` (legacy fallback),
/// every graph that has not yet been prepared is selected.
fn unprepared_graphs(prepared: &[bool], coherent: Option<&[bool]>) -> Vec<usize> {
    (0..prepared.len()).filter(|&i| !prepared[i] && !coherent.is_some_and(|c| c[i])).collect()
}

/// Validate producer and consumer layouts for `run_f32_pair_chained` before dispatching either graph.
fn validate_chained_f32_pair(ma: &Model, a_vec: bool, mb: &Model, b_vec: bool) -> Result<usize> {
    if !a_vec || !b_vec {
        return Err(Error::invalid("chained pair graphs require single F32 vector I/O"));
    }
    if ma.inputs.len() != 1 || ma.outputs.len() != 1 || mb.inputs.len() != 1 || mb.outputs.len() != 1 {
        return Err(Error::invalid("chained pair graphs require single input and output"));
    }
    let (a_out, b_in) = (&ma.outputs[0], &mb.inputs[0]);
    if a_out.dtype != DType::F32 || b_in.dtype != DType::F32 {
        return Err(Error::invalid("chained pair intermediate tensor must be F32"));
    }
    let mid_len = a_out.elements();
    if mid_len != b_in.elements() {
        return Err(Error::invalid(format!(
            "chained pair size mismatch: producer outputs {} elements, consumer expects {}",
            mid_len,
            b_in.elements()
        )));
    }
    Ok(mid_len)
}

/// Update a graph's device-time estimate from firmware-reported `Response::inf_time` (µs).
/// Decoupled from host sleep/wait wall time so pre-wait delays cannot feed back into the estimate.
fn update_inf_estimate(prev_us: u32, device_inf_us: u32) -> u32 {
    if device_inf_us == 0 {
        return prev_us;
    }
    if prev_us == 0 || device_inf_us < prev_us {
        device_inf_us
    } else {
        prev_us.saturating_add((device_inf_us - prev_us) >> 3)
    }
}

/// Capture `(start, elapsed_us)` strictly around a driver execute ioctl when profiling is enabled.
/// When `enabled` is false, executes `f` directly with zero clock calls and returns `None`.
#[inline]
fn measure_exec<T>(enabled: bool, f: impl FnOnce() -> T) -> (T, Option<(std::time::Instant, f64)>) {
    if !enabled {
        return (f(), None);
    }
    let start = std::time::Instant::now();
    let out = f();
    (out, Some((start, start.elapsed().as_secs_f64() * 1e6)))
}

/// Measure only the `EXEC_SUBMIT` and `EXEC_WAIT` ioctl boundaries in async-reap mode, returning
/// both intervals separately so export places `EXEC_SUBMIT` and `EXEC_WAIT` at their real
/// timestamps without covering the userspace reap wait between them.
#[inline]
#[allow(clippy::type_complexity)]
fn measure_async_ioctls<G, E>(
    enabled: bool,
    submit: impl FnOnce() -> std::result::Result<G, E>,
    reap_wait: impl FnOnce(),
    wait: impl FnOnce(G) -> std::result::Result<(), E>,
) -> std::result::Result<Option<((std::time::Instant, f64), (std::time::Instant, f64))>, E> {
    if !enabled {
        let guard = submit()?;
        reap_wait();
        wait(guard)?;
        return Ok(None);
    }
    let submit_start = std::time::Instant::now();
    let guard = submit()?;
    let submit_us = submit_start.elapsed().as_secs_f64() * 1e6;
    reap_wait();
    let wait_start = std::time::Instant::now();
    wait(guard)?;
    let wait_us = wait_start.elapsed().as_secs_f64() * 1e6;
    Ok(Some(((submit_start, submit_us), (wait_start, wait_us))))
}

/// Host pre-wait before `EXEC_WAIT` for a single-graph async submission, or `0` to stay on `EXEC_SYNC`.
/// Clamped to `MAX_ADAPTIVE_REAP_US` so a corrupted or unusually large firmware timestamp cannot stall `EXEC_WAIT`.
fn async_reap_wait_us(prev_inf_us: u32, spin_us: u32, async_margin_us: u32) -> u32 {
    let margin = async_margin_us.min(spin_us.saturating_sub(300));
    if spin_us >= 600 && prev_inf_us > spin_us && margin >= 300 {
        prev_inf_us.saturating_sub(margin).min(MAX_ADAPTIVE_REAP_US)
    } else {
        0
    }
}

/// Wait until a single shared `deadline` computed before `EXEC_SUBMIT`, choosing spin or sleep by `spin_cap_us`.
fn wait_until_reap_deadline(deadline: std::time::Instant, wait_us: u32, spin_cap_us: u32) {
    if wait_us < 100 {
        return;
    }
    if wait_us <= spin_cap_us {
        while std::time::Instant::now() < deadline {
            std::hint::spin_loop();
        }
    } else if let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) {
        std::thread::sleep(remaining);
    }
}

#[cfg(test)]
mod fast_tests {
    use super::*;
    use dxnn::{Blob, Tensor};

    fn dummy_tensor(elems: usize, bytes: u32, dtype: DType) -> Tensor {
        Tensor {
            name: "t".into(),
            shape: vec![1, elems as u32],
            offset: 0,
            bytes,
            batch: 1,
            rows: 1,
            channels: elems,
            stride: bytes as usize,
            dtype,
            transpose: false,
            blocked: false,
        }
    }

    fn dummy_model(in_elems: usize, in_bytes: u32, out_elems: usize, out_bytes: u32, out_arena: u32) -> Model {
        Model {
            rmap: Blob { offset: 0, size: 4096 },
            weight: Blob { offset: 4096, size: 4096 },
            commands: 1,
            input_bytes: in_bytes,
            output_bytes: out_bytes,
            output_arena: out_arena,
            inputs: vec![dummy_tensor(in_elems, in_bytes, DType::F32)],
            outputs: vec![dummy_tensor(out_elems, out_bytes, DType::F32)],
        }
    }

    #[test]
    fn async_reap_defaults_off() {
        const { assert!(!DEFAULT_ASYNC_REAP) };
    }

    #[test]
    fn async_reap_estimate_uses_device_time_and_never_diverges() {
        let mut est = 0u32;
        let spin_us = 2000;
        let margin_us = DEFAULT_ASYNC_MARGIN_US;
        // Short graphs stay on synchronous EXEC_SYNC.
        assert_eq!(async_reap_wait_us(1500, spin_us, margin_us), 0);
        // Zero firmware timestamps preserve the previous estimate.
        assert_eq!(update_inf_estimate(4000, 0), 4000);
        // Long graphs converge to firmware inf_time and never diverge over 200 iterations,
        // even when host EXEC_WAIT latency exceeds the margin.
        for step in 0..200u32 {
            let device_inf_us = 4800 + (step % 5) * 50; // 4800..=5000 us
            let wait = async_reap_wait_us(est, spin_us, margin_us);
            assert!(wait <= 5000 - margin_us, "step {step}: wait {wait} exceeded hardware bound");
            est = update_inf_estimate(est, device_inf_us);
            assert!((4800..=5000).contains(&est), "step {step}: estimate {est} drifted outside hardware range");
        }
    }

    #[test]
    fn async_reap_wait_is_strictly_capped_and_uses_shared_deadline() {
        assert_eq!(async_reap_wait_us(u32::MAX, 2000, DEFAULT_ASYNC_MARGIN_US), MAX_ADAPTIVE_REAP_US);
        assert_eq!(async_reap_wait_us(100_000, 2000, DEFAULT_ASYNC_MARGIN_US), MAX_ADAPTIVE_REAP_US);
        // Already-expired deadline returns promptly in both spin and sleep branches.
        let past = std::time::Instant::now() - Duration::from_millis(1);
        let t0 = std::time::Instant::now();
        wait_until_reap_deadline(past, 500, DEFAULT_ASYNC_SPIN_CAP_US);
        wait_until_reap_deadline(past, MAX_ADAPTIVE_REAP_US, DEFAULT_ASYNC_SPIN_CAP_US);
        assert!(t0.elapsed() < Duration::from_millis(50));
    }

    #[test]
    fn window_sizing_covers_heterogeneous_raw_batches() {
        // Two FP32 graphs with 4 KiB and 8 KiB inputs and two 4 KiB outputs need
        // PAGE (4 KiB) + max_in (8 KiB) + out0 (4 KiB) + out1 (4 KiB) = 20 KiB.
        let m0 = dummy_model(1024, 4096, 1024, 4096, 4096);
        let m1 = dummy_model(2048, 8192, 1024, 4096, 4096);
        let (single, bytes) = compute_window_bytes(&[&m0, &m1], 2, true, 8, 4 << 20, 64 << 20, None);
        assert_eq!(single, 16384);
        assert_eq!(bytes, 20480);

        // Multi-tensor / non-FP32 raw batches are also sized identically to run_batch_raw_with.
        let mut m2 = dummy_model(1024, 4096, 1024, 4096, 8192);
        m2.inputs.push(dummy_tensor(512, 512, DType::I8));
        let (_, bytes_multi) = compute_window_bytes(&[&m0, &m2], 2, true, 8, 4 << 20, 64 << 20, None);
        // PAGE(4K) + max_in(4K) + out_arena(4K + 8K) = 20 KiB.
        assert_eq!(bytes_multi, 20480);
    }

    #[test]
    fn chained_pair_validation_rejects_mismatched_sizes_before_dispatch() {
        let producer = dummy_model(1024, 4096, 1024, 4096, 4096);
        let consumer_bad = dummy_model(2048, 8192, 1024, 4096, 4096);
        let consumer_ok = dummy_model(1024, 4096, 512, 2048, 2048);
        assert!(validate_chained_f32_pair(&producer, true, &consumer_bad, true).is_err());
        assert_eq!(validate_chained_f32_pair(&producer, true, &consumer_ok, true).unwrap(), 1024);
    }

    #[test]
    fn legacy_fallback_prepares_every_unprepared_graph() {
        // Reproduces --v2 / --split / no-FAST_CAPS: coherent is all false and prepared is all false,
        // so the !fast path must select every graph rather than only `coherent[i]`.
        assert_eq!(unprepared_graphs(&[false, false, false], None), vec![0, 1, 2]);
        // Fast mode prepares only non-coherent graphs not yet prepared.
        assert_eq!(unprepared_graphs(&[false, false, false], Some(&[true, false, true])), vec![1]);
        // After fast mode prepared non-coherent graph 1 and map_window failed, legacy fallback
        // prepares the remaining unprepared graphs (0 and 2) without duplicating graph 1.
        assert_eq!(unprepared_graphs(&[false, true, false], None), vec![0, 2]);
    }

    #[test]
    fn exec_timing_measures_ioctl_only_and_is_noop_when_disabled() {
        let mut recorded: Option<ExecTiming> = None;
        let (v, timing) = measure_exec(false, || 42u32);
        if let Some((start, dur_us)) = timing {
            recorded = Some(ExecTiming::Single(ExecSpan { start, dur_us, fw_us: 0 }));
        }
        assert_eq!(v, 42);
        assert!(timing.is_none(), "disabled exec timing must return None without reading the clock");
        assert!(recorded.is_none(), "disabled exec timing must not write timing state");

        // Surround a fast execute closure with slow host fill/read work and verify
        // start is recorded after fill completes and dur_us excludes both fill and read.
        std::thread::sleep(Duration::from_millis(6));
        let fill_done = std::time::Instant::now();
        let (v2, timing2) = measure_exec(true, || 7u32);
        let exec_done = std::time::Instant::now();
        std::thread::sleep(Duration::from_millis(6));
        assert_eq!(v2, 7);
        let (start, us) = timing2.expect("enabled exec timing must return Some");
        assert!(start >= fill_done, "dispatch start timestamp must be captured after host fill");
        assert!(start <= exec_done, "dispatch start timestamp must precede execute return");
        assert!((0.0..2000.0).contains(&us), "ioctl timing must exclude surrounding host fill/read: got {us} us");
    }

    #[test]
    fn async_ioctl_timing_excludes_userspace_reap_wait() {
        // Disabled mode skips timing and returns None.
        let disabled = measure_async_ioctls(false, || Ok::<(), ()>(()), || {}, |()| Ok(())).unwrap();
        assert!(disabled.is_none());

        // Enabled mode with a 7 ms userspace reap delay between no-op submit and wait ioctls
        // must measure both ioctl intervals separately, excluding the 7 ms userspace wait.
        let deadline = std::time::Instant::now() + Duration::from_millis(7);
        let t_before = std::time::Instant::now();
        let ((submit_start, submit_us), (wait_start, wait_us)) = measure_async_ioctls(
            true,
            || Ok::<(), ()>(()),
            || wait_until_reap_deadline(deadline, 7000, 0),
            |()| Ok(()),
        )
        .unwrap()
        .expect("enabled async timing must return Some");
        let total_ms = t_before.elapsed().as_secs_f64() * 1e3;
        assert!(total_ms >= 5.0, "test must actually wait in userspace: got {total_ms} ms");
        assert!(submit_start >= t_before, "submit start must be captured at EXEC_SUBMIT");
        assert!(
            wait_start >= submit_start + Duration::from_millis(5),
            "wait start must follow the userspace reap wait"
        );
        assert!(
            (0.0..2000.0).contains(&submit_us) && (0.0..2000.0).contains(&wait_us),
            "async ioctl timings must exclude userspace reap wait: submit={submit_us} us wait={wait_us} us"
        );
    }
}
