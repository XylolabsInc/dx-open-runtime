// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{ResidentGraph, Session};
use crate::device::{BufferId, Device, Host};
use crate::session_plan::{CHUNK_BYTES, WeightLayout, chunks};
use crate::{Error, Result};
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
            return Err(Error::runtime("device memory differs from what was sent (shared weights or arena tables)"));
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

/// Arena tables as they were sent, for one read-back after the upload.
#[derive(Debug, Default)]
pub(super) struct ArenaTables {
    hasher: RandomState,
    regions: Vec<Region>,
}

impl ArenaTables {
    pub(super) fn hasher(&self) -> impl Hasher + use<> {
        self.hasher.build_hasher()
    }

    pub(super) fn push(&mut self, offset: u32, bytes: u32, digest: u64) {
        self.regions.push(Region { offset, bytes, digest });
    }

    pub(super) fn verify(&self, device: &mut Device, staging: &mut Option<BufferId>) -> Result<SharedWeightReport> {
        verify_regions(&self.hasher, &self.regions, device, staging)
    }
}

fn verify_regions(
    hasher: &RandomState,
    regions: &[Region],
    device: &mut Device,
    staging: &mut Option<BufferId>,
) -> Result<SharedWeightReport> {
    let id = match *staging {
        Some(id) => id,
        None => {
            let id = device.os.alloc(CHUNK_BYTES).map_err(|e| Error::system("DMA allocation", &e))?;
            *staging = Some(id);
            id
        }
    };
    let mut report = SharedWeightReport { regions: regions.len(), ..SharedWeightReport::default() };
    for region in regions {
        let mut hash = hasher.build_hasher();
        for (at, len) in chunks(region.bytes) {
            device.read_mem(Host::Buffer(id, 0), region.offset + at, len as u32)?;
            hash.write(&device.os.buffer(id)[..len]);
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

    fn verify(&self, device: &mut Device, staging: &mut Option<BufferId>) -> Result<SharedWeightReport> {
        verify_regions(&self.hasher, &self.regions, device, staging)
    }
}

impl Session {
    /// The post-load read-back: every shared weight payload, then every arena table.
    pub(super) fn verify_loaded(&mut self, tables: &ArenaTables) -> Result<SharedWeightReport> {
        let (a, b) = (self.verify_shared_weights()?, tables.verify(&mut self.device, &mut self.weight_readback)?);
        Ok(SharedWeightReport {
            regions: a.regions + b.regions,
            bytes: a.bytes + b.bytes,
            matches: a.matches + b.matches,
            mismatches: a.mismatches + b.mismatches,
        })
    }

    /// Return the report captured at load by [`crate::SessionPlan::with_weight_verification`].
    pub fn post_load_weight_report(&self) -> Result<SharedWeightReport> {
        self.post_load_weight_report
            .ok_or_else(|| Error::runtime("enable shared-weight verification at load to get a post-load report"))
    }

    /// Read every shared weight payload once and compare it with the hash captured at planning.
    /// Available while the session uses legacy submission without an execution window.
    pub fn verify_shared_weights(&mut self) -> Result<SharedWeightReport> {
        if self.device.os.window_len() != 0 {
            return Err(Error::runtime(
                "shared-weight read-back is unavailable while the execution window is mapped. It runs after load and at exit",
            ));
        }
        if self.pending {
            return Err(Error::runtime("previous request incomplete"));
        }
        let Some(weights) = &self.shared_weights else {
            return Ok(SharedWeightReport::default());
        };
        weights.verify(&mut self.device, &mut self.weight_readback)
    }

    /// Release the execution window and device file, then verify resident weights on a fresh
    /// legacy file using the session's original planning hashes.
    pub fn close_and_verify_shared_weights(mut self) -> Result<SharedWeightReport> {
        let weights = self.shared_weights.take();
        if cfg!(all(not(test), feature = "sim")) {
            return match weights {
                Some(weights) => weights.verify(&mut self.device, &mut self.weight_readback),
                None => Ok(SharedWeightReport::default()),
            };
        }
        drop(self);
        match weights {
            Some(weights) => weights.verify(&mut Device::open()?, &mut None),
            None => Ok(SharedWeightReport::default()),
        }
    }
}
