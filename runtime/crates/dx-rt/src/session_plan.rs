// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Device-independent memory planning for a set of DXNN graphs.

use crate::{Error, Result, Submission};
use dx_uapi::{FAST_MAX_MAPPING, FAST_MAX_PLANS, FAST_V2_MAX_MAPPING, MAX_OPS, PAGE};
use dxnn::{Blob, Container, Model};
use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Write as _};
use std::ops::Range;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) fn align_page(bytes: u64) -> u64 {
    bytes.div_ceil(PAGE) * PAGE
}

/// Page-rounded device storage for a set of resident graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionMemory {
    /// Commands for every graph and one copy of each resident weight blob.
    pub graph_bytes: u64,
    /// Activation arena, including any batching or groups accounted for by the plan.
    pub io_bytes: u64,
    /// Device bytes saved by sharing, including page padding.
    pub shared_weight_bytes: u64,
}

impl SessionMemory {
    /// Includes the reserved first page.
    pub fn device_bytes(self) -> u64 {
        PAGE + self.io_bytes + self.graph_bytes
    }
}

/// Parsed model metadata and a snapshot of any shared weight blobs.
#[derive(Debug)]
pub struct SessionPlan {
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) models: Vec<Model>,
    pub(crate) weights: WeightLayout,
    pub(crate) verify_shared_weights: bool,
    pub(crate) arena: Option<crate::session::Arena>,
    pub(crate) arena_io: Vec<(u32, u32)>,
    pub(crate) arena_batch_io: Vec<(u32, u32)>,
    pub(crate) arena_policy: crate::session::ArenaPolicy,
    pub(crate) packed_window: u64,
    pub(crate) compact_prefill_outputs: bool,
    pub(crate) packed_groups: crate::session::packed::PackedGroups,
    pub(crate) compact_decode_groups: bool,
}

impl SessionPlan {
    /// Inspect the graphs and identify byte-identical weight blobs without opening a device.
    /// Set `DX_NO_WEIGHT_SHARE=1` to allocate and upload each graph's weights separately.
    /// The plan also uses separate weights if temporary snapshot storage is unavailable.
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        let share = std::env::var_os("DX_NO_WEIGHT_SHARE").as_deref() != Some("1".as_ref());
        Self::open_with_sharing(paths, share)
    }

    pub(crate) fn open_with_sharing<P: AsRef<Path>>(paths: &[P], share: bool) -> Result<Self> {
        if paths.is_empty() {
            return Err(Error::invalid("a session needs at least one graph"));
        }
        let paths: Vec<_> = paths.iter().map(|p| p.as_ref().to_owned()).collect();
        let models = paths.iter().map(|p| dxnn::inspect(p)).collect::<dxnn::Result<Vec<_>>>()?;
        let weights = WeightLayout::new(&paths, &models, share)?;
        let enabled = |name| std::env::var_os(name).as_deref() == Some("1".as_ref());
        let compact_prefill_outputs = enabled("DX_COMPACT_PREFILL_GROUPS") && !enabled("DX_CHECK_OUTPUTS");
        let compact_decode_groups = enabled("DX_COMPACT_DECODE_GROUPS") && !enabled("DX_CHECK_OUTPUTS");
        Ok(Self {
            paths,
            models,
            weights,
            verify_shared_weights: false,
            arena: None,
            arena_io: Vec::new(),
            arena_batch_io: Vec::new(),
            arena_policy: Default::default(),
            packed_window: 0,
            compact_prefill_outputs,
            compact_decode_groups,
            packed_groups: Default::default(),
        })
    }

    /// Request packed output for these shared-input groups. Each group that fails validation or
    /// exceeds the extra command budget keeps its original command lists and output layout.
    pub fn with_packed_groups(mut self, groups: &[(usize, usize)], extra_command_budget: u64) -> Result<Self> {
        use crate::session::packed::PackedGroups;
        let switch = crate::PathSwitch::read("DX_PACKED_GROUPS");
        self.packed_groups = if groups.is_empty() || !switch.enabled(true) {
            PackedGroups::inactive(switch, "no_eligible_groups")
        } else if std::env::var_os("DX_CHECK_OUTPUTS").as_deref() == Some("1".as_ref()) {
            PackedGroups::inactive(switch, "output_check")
        } else {
            PackedGroups::new(&self.paths, &self.models, groups, extra_command_budget, switch)?
        };
        Ok(self)
    }

    /// Read back shared weights and arena tables after upload and before mapping the execution window;
    /// [`crate::Session::post_load_weight_report`] holds the result.
    pub fn with_weight_verification(mut self, enabled: bool) -> Self {
        self.verify_shared_weights = enabled;
        self
    }

    /// Compact multirow (prefill) shared-input groups by relocating member scratch behind all outputs.
    /// Off by default unless `DX_COMPACT_PREFILL_GROUPS=1` is set; disabled when `DX_CHECK_OUTPUTS=1`.
    pub fn with_compact_prefill_outputs(mut self, enabled: bool) -> Self {
        let check = std::env::var_os("DX_CHECK_OUTPUTS").as_deref() == Some("1".as_ref());
        self.compact_prefill_outputs = enabled && !check;
        self
    }

    /// Compact single-row (decode) shared-input groups by relocating member scratch behind all outputs.
    /// Off by default unless `DX_COMPACT_DECODE_GROUPS=1` is set; disabled when `DX_CHECK_OUTPUTS=1`.
    pub fn with_compact_decode_groups(mut self, enabled: bool) -> Self {
        let check = std::env::var_os("DX_CHECK_OUTPUTS").as_deref() == Some("1".as_ref());
        self.compact_decode_groups = enabled && !check;
        self
    }

    /// Whether multirow (prefill) group compaction is active on this plan.
    pub fn compact_prefill_outputs(&self) -> bool {
        self.compact_prefill_outputs
    }

    /// Whether single-row (decode) group compaction is active on this plan.
    pub fn compact_decode_groups(&self) -> bool {
        self.compact_decode_groups
    }

    pub fn models(&self) -> &[Model] {
        &self.models
    }

    /// Earlier graph whose byte-identical WEIGHT section this graph uses.
    pub fn weight_owner(&self, graph: usize) -> Option<usize> {
        self.weights.owners.get(graph).copied()
    }

    /// Storage for the graph set with a single-graph activation arena.
    pub fn memory(&self) -> SessionMemory {
        self.weights.memory
    }

    /// Upper bound for the activation arena at load for this submission mode and set of
    /// shared-input groups. Automatic submission accounts for execution ABI 3/4 (up to
    /// `FAST_V2_MAX_MAPPING`) when it can use one. Graphs in `pinned` use registered buffers
    /// in place of the coherent window.
    pub fn memory_for(
        &self,
        submission: Submission,
        groups: &[(usize, usize)],
        pinned: Option<&Range<usize>>,
    ) -> Result<SessionMemory> {
        let mut memory = self.memory();
        self.packed_groups.check_specs(groups)?;
        let count = self.models.len();
        let max_plans = FAST_MAX_PLANS as usize;
        let fast = matches!(submission, Submission::Fast | Submission::Automatic) && count <= max_plans;
        if !fast && submission == Submission::Fast {
            return Err(Error::invalid("graph set exceeds the execution ABI 3 plan limit"));
        }
        if !fast && !groups.is_empty() {
            return Err(Error::runtime("graph groups need execution ABI 3"));
        }
        if !groups.is_empty() && groups.len() >= max_plans - count {
            return Err(Error::runtime("no execution plan slot left"));
        }
        if fast {
            let max_map = u64::from(FAST_MAX_MAPPING.max(FAST_V2_MAX_MAPPING));
            let batches = count > 1 && count < max_plans;
            let model_refs: Vec<&Model> = self.models.iter().collect();
            let (_, mut bytes) = compute_window_bytes(&model_refs, count, batches, MAX_OPS, max_map, u64::MAX, pinned);
            if (batches || self.arena.is_some()) && self.packed_window <= max_map {
                bytes = bytes.max(self.packed_window);
            }
            let any_coherent = self
                .models
                .iter()
                .enumerate()
                .any(|(i, m)| !pinned.is_some_and(|p| p.contains(&i)) && mapping_size(m) <= bytes);
            if (batch_window(count, max_plans, 3, any_coherent) || (self.arena.is_some() && self.packed_window > PAGE))
                && bytes > PAGE
            {
                memory.io_bytes = memory.io_bytes.max(bytes - PAGE);
            }
        }
        for &(first, count) in groups {
            let (input, arena, _) = group_extent(&self.models, first, count, |m| m)?;
            memory.io_bytes = memory.io_bytes.max(align_page(input + arena));
            if self.arena.is_none() {
                if let Some(bytes) = self.packed_groups.command_bytes(first, count) {
                    memory.graph_bytes += bytes;
                } else if self.compact_prefill_outputs || self.compact_decode_groups {
                    let models: Vec<_> = self.models[first..first + count].iter().collect();
                    memory.graph_bytes += crate::session::packed::compact_group_bytes_for(
                        &models,
                        self.compact_prefill_outputs,
                        self.compact_decode_groups,
                    );
                }
            }
        }
        Ok(memory)
    }
}

pub(crate) fn mapping_size(model: &Model) -> u64 {
    align_page(PAGE + u64::from(model.input_bytes) + u64::from(model.output_bytes))
}

/// Size the coherent execution window for both single-graph execution and all valid raw batches
/// (`run_batch_raw_with`), including heterogeneous input sizes and non-FP32/multi-tensor graphs.
pub(crate) fn compute_window_bytes(
    models: &[&Model],
    fast_end: usize,
    batches: bool,
    max_ops: usize,
    max_map: u64,
    available: u64,
    pinned_io: Option<&Range<usize>>,
) -> (u64, u64) {
    let mut single = PAGE;
    let mut batch_bytes = PAGE;
    for (i, m) in models.iter().enumerate().take(fast_end) {
        if pinned_io.is_some_and(|r| r.contains(&i)) {
            continue;
        }
        let need = mapping_size(m);
        if need <= max_map {
            single = single.max(need);
        }
        if !batches {
            continue;
        }
        let mut max_in = 0u64;
        let mut out_arena = 0u64;
        for (j, mj) in models.iter().enumerate().take(fast_end.min(i + max_ops)).skip(i) {
            if pinned_io.is_some_and(|r| r.contains(&j)) {
                break;
            }
            max_in = max_in.max(u64::from(mj.input_bytes));
            let extent = max_in + out_arena + u64::from(mj.output_bytes);
            out_arena += u64::from(mj.output_arena);
            let required = max_in + out_arena;
            let batch_need = align_page(PAGE + required.max(extent));
            if batch_need > max_map || required > available {
                break;
            }
            if j != i {
                batch_bytes = batch_bytes.max(batch_need);
            }
        }
    }
    (single, single.max(batch_bytes))
}

pub(crate) fn batch_window(graphs: usize, max_plans: usize, channels: u32, any_coherent: bool) -> bool {
    any_coherent && (2..max_plans).contains(&graphs) && channels == 3
}

/// Shared input, complete output arena and actual readback extent of a group.
pub(crate) fn group_extent<T>(
    graphs: &[T],
    first: usize,
    count: usize,
    model: impl Fn(&T) -> &Model,
) -> Result<(u64, u64, u64)> {
    if !(2..=MAX_OPS).contains(&count) || first >= graphs.len() || count > graphs.len() - first {
        return Err(Error::invalid("invalid graph group"));
    }
    let m0 = model(&graphs[first]);
    let (mut arena, mut extent) = (0u64, 0u64);
    for (k, g) in graphs[first..first + count].iter().enumerate() {
        let m = model(g);
        if m.input_bytes != m0.input_bytes || m.inputs != m0.inputs {
            return Err(Error::invalid("graph group members need identical inputs"));
        }
        arena += u64::from(m.output_arena);
        extent += u64::from(if k + 1 < count { m.output_arena } else { m.output_bytes });
    }
    Ok((u64::from(m0.input_bytes), arena, extent))
}

#[derive(Debug)]
pub(crate) struct WeightLayout {
    /// Index of the first graph with these weights, for each graph in session order.
    pub(crate) owners: Vec<usize>,
    pub(crate) memory: SessionMemory,
    snapshots: Option<WeightSnapshots>,
}

impl WeightLayout {
    fn new(paths: &[PathBuf], models: &[Model], share: bool) -> Result<Self> {
        let mut owners: Vec<_> = (0..models.len()).collect();
        let snapshots = if share {
            match WeightSnapshots::capture(paths, models, &mut owners) {
                Ok(snapshots) => snapshots,
                Err(CaptureError::Source(error)) => return Err(error),
                Err(CaptureError::Storage(error)) => {
                    owners.iter_mut().enumerate().for_each(|(i, owner)| *owner = i);
                    let _ = writeln!(io::stderr().lock(), "weight sharing is off ({})", snapshot_error(error));
                    None
                }
            }
        } else {
            None
        };
        let mut memory = SessionMemory { graph_bytes: 0, io_bytes: 0, shared_weight_bytes: 0 };
        for (i, m) in models.iter().enumerate() {
            let weight = align_page(u64::from(m.weight.size));
            memory.graph_bytes += align_page(u64::from(m.rmap.size));
            if owners[i] == i {
                memory.graph_bytes += weight;
            } else {
                memory.shared_weight_bytes += weight;
            }
            memory.io_bytes = memory.io_bytes.max(u64::from(m.input_bytes) + u64::from(m.output_arena));
        }
        memory.io_bytes = align_page(memory.io_bytes);
        Ok(Self { owners, memory, snapshots })
    }

    pub(crate) fn read_weight(
        &self,
        graph: usize,
        file: &mut Container,
        weight: Blob,
        at: u32,
        bytes: &mut [u8],
    ) -> Result<()> {
        if let Some(snapshot) = &self.snapshots
            && let Some(blob) = snapshot.blobs[graph]
        {
            return snapshot.file.read_exact_at(bytes, blob.offset + u64::from(at)).map_err(snapshot_error);
        }
        read_chunk(file, weight, at, bytes)
    }

    pub(crate) fn shared_digests(&self) -> Option<(RandomState, Vec<(usize, u64)>)> {
        if self.memory.shared_weight_bytes == 0 {
            return None;
        }
        let snapshots = self.snapshots.as_ref().expect("shared weights have snapshots");
        let owners: BTreeSet<_> =
            self.owners.iter().copied().enumerate().filter_map(|(i, owner)| (i != owner).then_some(owner)).collect();
        let digests = owners.into_iter().map(|i| (i, snapshots.blobs[i].expect("captured owner").digest)).collect();
        Some((snapshots.hasher.clone(), digests))
    }
}

pub(crate) const CHUNK_BYTES: usize = 256 << 10;

pub(crate) fn chunks(size: u32) -> impl Iterator<Item = (u32, usize)> {
    (0..size).step_by(CHUNK_BYTES).map(move |at| (at, ((size - at) as usize).min(CHUNK_BYTES)))
}

pub(crate) fn read_chunk(file: &mut Container, blob: Blob, at: u32, bytes: &mut [u8]) -> Result<()> {
    Ok(file.read(Blob { offset: blob.offset + u64::from(at), size: bytes.len() as u32 }, bytes)?)
}

/// Recheck the model's extents and I/O when reopening it to use the layout.
pub(crate) fn reopen(path: &Path, model: &Model) -> Result<Container> {
    let mut file = Container::open(path)?;
    if dxnn::parse(&mut file)? != *model {
        return Err(Error::runtime(format!("graph layout changed after planning: {}", path.display())));
    }
    Ok(file)
}

#[derive(Debug)]
struct WeightSnapshots {
    file: File,
    /// Captured blobs for the owners of shared weights.
    blobs: Vec<Option<SnapshotBlob>>,
    hasher: RandomState,
}

#[derive(Clone, Copy, Debug)]
struct SnapshotBlob {
    offset: u64,
    digest: u64,
}

enum CaptureError {
    Source(Error),
    Storage(io::Error),
}

impl From<Error> for CaptureError {
    fn from(error: Error) -> Self {
        Self::Source(error)
    }
}

impl From<io::Error> for CaptureError {
    fn from(error: io::Error) -> Self {
        Self::Storage(error)
    }
}

type CaptureResult<T> = std::result::Result<T, CaptureError>;

impl WeightSnapshots {
    fn capture(paths: &[PathBuf], models: &[Model], owners: &mut [usize]) -> CaptureResult<Option<Self>> {
        let mut sizes = BTreeMap::<u32, Vec<usize>>::new();
        for (i, m) in models.iter().enumerate() {
            sizes.entry(m.weight.size).or_default().push(i);
        }
        sizes.retain(|_, indices| indices.len() > 1);
        if sizes.is_empty() {
            return Ok(None);
        }

        let mut snapshots: Option<Self> = None;
        let mut buffers = [vec![0; CHUNK_BYTES], vec![0; CHUNK_BYTES]];
        let hasher = RandomState::new();
        let mut end = 0;
        for (size, indices) in sizes {
            let mut by_digest = BTreeMap::<u64, Vec<usize>>::new();
            for i in indices {
                let weight = models[i].weight;
                let mut source = reopen(&paths[i], &models[i])?;
                let mut hash = hasher.build_hasher();
                for (at, len) in chunks(size) {
                    let bytes = &mut buffers[0][..len];
                    read_chunk(&mut source, weight, at, bytes)?;
                    hash.write(bytes);
                }

                let candidates = by_digest.entry(hash.finish()).or_default();
                for &owner in candidates.iter() {
                    if let Some(snapshot) = &snapshots
                        && let Some(blob) = snapshot.blobs[owner]
                    {
                        if weights_equal(&mut source, weight, &mut buffers, |at, bytes| {
                            Ok(snapshot.file.read_exact_at(bytes, blob.offset + u64::from(at))?)
                        })? {
                            owners[i] = owner;
                            break;
                        }
                        continue;
                    }

                    let mut original = reopen(&paths[owner], &models[owner])?;
                    let mut read_owner =
                        |at, bytes: &mut [u8]| read_chunk(&mut original, models[owner].weight, at, bytes);
                    if !weights_equal(&mut source, weight, &mut buffers, |at, bytes| Ok(read_owner(at, bytes)?))? {
                        continue;
                    }

                    let snapshot = match &mut snapshots {
                        Some(snapshot) => snapshot,
                        None => snapshots.insert(Self {
                            file: snapshot_file()?,
                            blobs: vec![None; models.len()],
                            hasher: hasher.clone(),
                        }),
                    };
                    // Compare the exact bytes written to the snapshot in case either source changed.
                    let mut hash = hasher.build_hasher();
                    if weights_equal(&mut source, weight, &mut buffers, |at, bytes| {
                        read_owner(at, bytes)?;
                        snapshot.file.write_all_at(bytes, end + u64::from(at))?;
                        hash.write(bytes);
                        Ok(())
                    })? {
                        snapshot.blobs[owner] = Some(SnapshotBlob { offset: end, digest: hash.finish() });
                        end += u64::from(size);
                        owners[i] = owner;
                        break;
                    }
                    snapshot.file.set_len(end)?;
                }
                if owners[i] == i {
                    candidates.push(i);
                }
            }
        }
        Ok(snapshots.filter(|_| end != 0))
    }
}

fn weights_equal(
    source: &mut Container,
    weight: Blob,
    [left, right]: &mut [Vec<u8>; 2],
    mut read_owner: impl FnMut(u32, &mut [u8]) -> CaptureResult<()>,
) -> CaptureResult<bool> {
    for (at, len) in chunks(weight.size) {
        read_chunk(source, weight, at, &mut left[..len])?;
        read_owner(at, &mut right[..len])?;
        if left[..len] != right[..len] {
            return Ok(false);
        }
    }
    Ok(true)
}

fn snapshot_error(error: io::Error) -> Error {
    Error::system("weight snapshot", &error)
}

fn snapshot_file() -> io::Result<File> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir();
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("dx-rt-weights-{}-{id}.tmp", std::process::id()));
        match OpenOptions::new().read(true).write(true).create_new(true).mode(0o600).open(&path) {
            Ok(file) => {
                // The snapshot is private to this plan and goes away when its descriptor closes.
                std::fs::remove_file(&path)?;
                return Ok(file);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
}
