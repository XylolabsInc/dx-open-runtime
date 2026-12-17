// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{ResidentGraph, Session};
use crate::session_plan::{CHUNK_BYTES, WeightLayout, chunks};
use crate::{Error, Result};
use dx_uapi::Host;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

/// Weight payloads read back from the device and compared against the host snapshots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedWeightReport {
    pub regions: usize,
    pub bytes: u64,
    pub matches: usize,
    pub mismatches: usize,
}

impl SharedWeightReport {
    /// Print one line for a checkpoint and fail if any region differs from its snapshot.
    pub fn check(self, stage: &str) -> Result<()> {
        let Self { regions, bytes, matches, mismatches } = self;
        println!(
            "shared_weights stage={stage} regions={regions} bytes={bytes} matches={matches} mismatches={mismatches}"
        );
        if mismatches != 0 {
            return Err(Error::runtime("shared weights differ from the host snapshot"));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Region {
    offset: u32,
    bytes: u32,
    digest: u64,
}

#[derive(Debug)]
pub(super) struct SharedWeights {
    hasher: RandomState,
    regions: Vec<Region>,
}

impl SharedWeights {
    pub(super) fn new(graphs: &[ResidentGraph], weights: &WeightLayout) -> Option<Self> {
        let (hasher, digests) = weights.shared_digests()?;
        let regions = digests
            .into_iter()
            .map(|(i, digest)| Region {
                offset: graphs[i].request.weight_offset,
                bytes: graphs[i].model.weight.size,
                digest,
            })
            .collect();
        Some(Self { hasher, regions })
    }

    pub(super) fn verify(&self, mut read: impl FnMut(u32, &mut [u8]) -> Result<()>) -> Result<SharedWeightReport> {
        let mut report = SharedWeightReport { regions: self.regions.len(), ..SharedWeightReport::default() };
        let mut buffer = vec![0; CHUNK_BYTES];
        for region in &self.regions {
            let mut hash = self.hasher.build_hasher();
            for (at, len) in chunks(region.bytes) {
                let bytes = &mut buffer[..len];
                read(region.offset + at, bytes)?;
                hash.write(bytes);
            }
            report.bytes += u64::from(region.bytes);
            if hash.finish() == region.digest {
                report.matches += 1;
            } else {
                report.mismatches += 1;
            }
        }
        Ok(report)
    }
}

impl Session {
    /// Read every shared weight payload once and compare it with the hash captured at planning.
    /// Call after loading and again after running a workload on the same session.
    pub fn verify_shared_weights(&mut self) -> Result<SharedWeightReport> {
        if self.pending {
            return Err(Error::runtime("previous request incomplete"));
        }
        let Some(weights) = &self.shared_weights else {
            return Ok(SharedWeightReport::default());
        };
        let id = match self.weight_readback {
            Some(id) => id,
            None => {
                let id = self.device.os.alloc(CHUNK_BYTES).map_err(|e| Error::system("DMA allocation", &e))?;
                self.weight_readback = Some(id);
                id
            }
        };
        weights.verify(|offset, bytes| {
            self.device.read_mem(Host::Buffer(id, 0), offset, bytes.len() as u32)?;
            bytes.copy_from_slice(&self.device.os.buffer(id)[..bytes.len()]);
            Ok(())
        })
    }
}
