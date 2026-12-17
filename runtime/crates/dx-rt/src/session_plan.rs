// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Device-independent memory planning for a set of DXNN graphs.

use crate::{Error, Result};
use dx_uapi::PAGE;
use dxnn::{Blob, Container, Model};
use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) fn align_page(bytes: u64) -> u64 {
    bytes.div_ceil(PAGE) * PAGE
}

/// Page-rounded device storage before any group, batch or chain expands the I/O arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionMemory {
    /// Commands for every graph and one copy of each resident weight blob.
    pub graph_bytes: u64,
    /// Largest per-graph activation arena.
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

/// Parsed model metadata and a snapshot of the weight blobs compared for sharing.
#[derive(Debug)]
pub struct SessionPlan {
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) models: Vec<Model>,
    pub(crate) weights: WeightLayout,
}

impl SessionPlan {
    /// Inspect the graphs and identify byte-identical weight blobs without opening a device.
    /// Set `DX_NO_WEIGHT_SHARE=1` to allocate and upload each graph's weights separately.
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
        Ok(Self { paths, models, weights })
    }

    pub fn models(&self) -> &[Model] {
        &self.models
    }

    pub fn memory(&self) -> SessionMemory {
        self.weights.memory
    }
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
        let snapshots = if share { WeightSnapshots::capture(paths, models, &mut owners)? } else { None };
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

/// Model files are reopened one at a time. Check the extents and I/O before using the layout.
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
    /// Captured owner blobs. Size-unique weights need no snapshot.
    blobs: Vec<Option<SnapshotBlob>>,
    hasher: RandomState,
}

#[derive(Clone, Copy, Debug)]
struct SnapshotBlob {
    offset: u64,
    digest: u64,
}

impl WeightSnapshots {
    fn capture(paths: &[PathBuf], models: &[Model], owners: &mut [usize]) -> Result<Option<Self>> {
        let mut sizes = BTreeMap::<u32, Vec<usize>>::new();
        for (i, m) in models.iter().enumerate() {
            sizes.entry(m.weight.size).or_default().push(i);
        }
        sizes.retain(|_, indices| indices.len() > 1);
        if sizes.is_empty() {
            return Ok(None);
        }

        let file = snapshot_file()?;
        let mut blobs: Vec<Option<SnapshotBlob>> = vec![None; models.len()];
        let mut buffers = [vec![0; CHUNK_BYTES], vec![0; CHUNK_BYTES]];
        let hasher = RandomState::new();
        let mut end = 0;
        for (size, indices) in sizes {
            let mut by_digest = BTreeMap::<u64, Vec<usize>>::new();
            for i in indices {
                let mut source = reopen(&paths[i], &models[i])?;
                let mut hash = hasher.build_hasher();
                for (at, len) in chunks(size) {
                    let bytes = &mut buffers[0][..len];
                    read_chunk(&mut source, models[i].weight, at, bytes)?;
                    hash.write(bytes);
                    file.write_all_at(bytes, end + u64::from(at)).map_err(snapshot_error)?;
                }

                let digest = hash.finish();
                let candidates = by_digest.entry(digest).or_default();
                for &owner in candidates.iter() {
                    let offset = blobs[owner].expect("captured owner").offset;
                    if snapshots_equal(&file, offset, end, size, &mut buffers)? {
                        owners[i] = owner;
                        break;
                    }
                }
                if owners[i] == i {
                    candidates.push(i);
                    blobs[i] = Some(SnapshotBlob { offset: end, digest });
                    end += u64::from(size);
                } else {
                    file.set_len(end).map_err(snapshot_error)?;
                }
            }
        }
        Ok(Some(Self { file, blobs, hasher }))
    }
}

fn snapshots_equal(file: &File, a: u64, b: u64, size: u32, [left, right]: &mut [Vec<u8>; 2]) -> Result<bool> {
    for (at, len) in chunks(size) {
        let at = u64::from(at);
        file.read_exact_at(&mut left[..len], a + at).map_err(snapshot_error)?;
        file.read_exact_at(&mut right[..len], b + at).map_err(snapshot_error)?;
        if left[..len] != right[..len] {
            return Ok(false);
        }
    }
    Ok(true)
}

fn snapshot_error(error: std::io::Error) -> Error {
    Error::system("weight snapshot", &error)
}

fn snapshot_file() -> Result<File> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir();
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("dx-rt-weights-{}-{id}.tmp", std::process::id()));
        match OpenOptions::new().read(true).write(true).create_new(true).mode(0o600).open(&path) {
            Ok(file) => {
                // The snapshot is private to this plan and goes away when its descriptor closes.
                std::fs::remove_file(&path).map_err(snapshot_error)?;
                return Ok(file);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(snapshot_error(e)),
        }
    }
}
