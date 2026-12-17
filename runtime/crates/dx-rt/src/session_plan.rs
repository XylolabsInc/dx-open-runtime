// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Device-independent memory planning for a set of DXNN graphs.

use crate::{Error, Result};
use dx_uapi::PAGE;
use dxnn::{Blob, Container, Model};
use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::path::Path;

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

/// Open model files and their memory layout. The session uploads from these same files.
#[derive(Debug)]
pub struct SessionPlan {
    pub(crate) files: Vec<Container>,
    pub(crate) models: Vec<Model>,
    pub(crate) weights: WeightLayout,
}

impl SessionPlan {
    /// Inspect the graphs and identify byte-identical weight blobs without opening a device.
    /// Set `DX_NO_WEIGHT_SHARE=1` to allocate and upload each graph's weights separately.
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        if paths.is_empty() {
            return Err(Error::invalid("a session needs at least one graph"));
        }
        let mut files = paths.iter().map(|p| Container::open(p.as_ref())).collect::<dxnn::Result<Vec<_>>>()?;
        let models = files.iter_mut().map(dxnn::parse).collect::<dxnn::Result<_>>()?;
        Self::prepare(files, models)
    }

    pub(crate) fn prepare(mut files: Vec<Container>, models: Vec<Model>) -> Result<Self> {
        let share = std::env::var_os("DX_NO_WEIGHT_SHARE").as_deref() != Some("1".as_ref());
        let weights = WeightLayout::new(&mut files, &models, share)?;
        Ok(Self { files, models, weights })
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
}

impl WeightLayout {
    pub(crate) fn new(files: &mut [Container], models: &[Model], share: bool) -> Result<Self> {
        let mut owners: Vec<_> = (0..models.len()).collect();
        if share {
            find_shared_weights(files, models, &mut owners)?;
        }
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
        Ok(Self { owners, memory })
    }
}

const SAMPLE_BYTES: usize = 32;
const CHUNK_BYTES: usize = 256 << 10;

fn find_shared_weights(files: &mut [Container], models: &[Model], owners: &mut [usize]) -> Result<()> {
    let mut sizes = BTreeMap::<u32, Vec<usize>>::new();
    for (i, m) in models.iter().enumerate().filter(|(_, m)| m.weight.size != 0) {
        sizes.entry(m.weight.size).or_default().push(i);
    }
    let mut buffers = None;
    for (size, indices) in sizes.into_iter().filter(|(_, group)| group.len() > 1) {
        let mut samples = BTreeMap::<_, Vec<_>>::new();
        for i in indices {
            samples.entry(sample(&mut files[i], models[i].weight)?).or_default().push(i);
        }
        // A sample only rules out mismatches. Compare the whole blob for every surviving group.
        for group in samples.into_values().filter(|group| group.len() > 1) {
            let buffers = buffers.get_or_insert_with(|| [vec![0; CHUNK_BYTES], vec![0; CHUNK_BYTES]]);
            compare_group(files, models, group, size, owners, buffers)?;
        }
    }
    Ok(())
}

fn sample(file: &mut Container, weight: Blob) -> Result<[[u8; SAMPLE_BYTES]; 3]> {
    let mut sample = [[0; SAMPLE_BYTES]; 3];
    let len = weight.size.min(SAMPLE_BYTES as u32);
    let last = weight.size - len;
    for (bytes, at) in sample.iter_mut().zip([0, last / 2, last]) {
        read_chunk(file, weight, at, &mut bytes[..len as usize])?;
    }
    Ok(sample)
}

fn read_chunk(file: &mut Container, weight: Blob, at: u32, bytes: &mut [u8]) -> Result<()> {
    Ok(file.read(Blob { offset: weight.offset + u64::from(at), size: bytes.len() as u32 }, bytes)?)
}

fn compare_group(
    files: &mut [Container],
    models: &[Model],
    group: Vec<usize>,
    size: u32,
    owners: &mut [usize],
    [reference, candidate]: &mut [Vec<u8>; 2],
) -> Result<()> {
    let hasher = RandomState::new();
    let mut pending = vec![(group, 0)];
    while let Some((mut group, mut at)) = pending.pop() {
        while group.len() > 1 && at < size {
            let len = (size - at).min(CHUNK_BYTES as u32);
            let reference = &mut reference[..len as usize];
            let candidate = &mut candidate[..len as usize];
            let first = group[0];
            read_chunk(&mut files[first], models[first].weight, at, reference)?;
            let mut equal = 1;
            let mut different = BTreeMap::<_, Vec<_>>::new();
            for j in 1..group.len() {
                let i = group[j];
                read_chunk(&mut files[i], models[i].weight, at, candidate)?;
                if candidate == reference {
                    group[equal] = i;
                    equal += 1;
                } else {
                    different.entry(hasher.hash_one(&*candidate)).or_default().push(i);
                }
            }
            // The other groups start at this chunk to verify their hash matches byte for byte.
            pending.extend(different.into_values().filter(|g| g.len() > 1).map(|g| (g, at)));
            group.truncate(equal);
            at += len;
        }
        let first = *group.iter().min().expect("nonempty weight group");
        for i in group {
            owners[i] = first;
        }
    }
    Ok(())
}
