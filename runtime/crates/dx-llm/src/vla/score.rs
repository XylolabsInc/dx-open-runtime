// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Fixed-episode comparison with FP32 and group-128 RTN4 action chunks.

use super::observation::{fingerprint, float_bytes};
use super::pack::{file_error, number, read_text};
use super::{CHUNK_ROWS, MAX_STEPS};
use crate::{Error, Result};
use dx_rt::Json;
use std::collections::HashSet;
use std::path::Path;

/// Content identity of a scored run. The output fingerprint belongs to this chunk only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunIdentity {
    pub observation: u64,
    pub noise: u64,
    pub steps: usize,
}

impl RunIdentity {
    pub fn sidecar(self, actions: &[u8]) -> String {
        let Self { observation, noise, steps } = self;
        let action_id = fingerprint(actions.iter().copied());
        format!("DXVLARUN1 {observation:016x} {noise:016x} {steps} {action_id:016x}\n")
    }
}

/// IDs can be used as file stems and unquoted CSV fields.
pub fn valid_case_id(id: &str) -> bool {
    !matches!(id, "" | "." | "..") && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

#[derive(Debug)]
struct Criteria {
    first_k: usize,
    tolerances: Vec<f64>,
    cases: Vec<String>,
}

impl Criteria {
    fn parse(text: &str) -> Result<Self> {
        let json = Json::parse(text)?;
        let first_k = json.get("first_k")?.u32()? as usize;
        let tolerances =
            json.get("tolerances")?.list()?.iter().map(Json::f64).collect::<std::result::Result<Vec<_>, _>>()?;
        let ids = json.get("cases")?.list()?;
        let mut seen = HashSet::new();
        let mut cases = Vec::with_capacity(ids.len());
        for id in ids {
            let id = id.str()?;
            if !valid_case_id(id) || !seen.insert(id.to_ascii_lowercase()) {
                return Err(Error::invalid(format!("invalid or duplicate score case {id}")));
            }
            cases.push(id.to_owned());
        }
        if !valid_criteria(first_k, &tolerances) || cases.is_empty() {
            return Err(Error::invalid(
                "score.json requires cases, first_k in 1..=50 and finite per-dimension tolerances",
            ));
        }
        Ok(Self { first_k, tolerances, cases })
    }
}

fn valid_criteria(first_k: usize, tolerances: &[f64]) -> bool {
    (1..=CHUNK_ROWS).contains(&first_k)
        && (1..=256).contains(&tolerances.len())
        && tolerances.iter().all(|t| t.is_finite() && *t >= 0.0)
}

#[derive(Debug, PartialEq)]
pub struct ChunkMetrics {
    pub normalized_l2: f64,
    pub max_abs: Vec<f64>,
    pub success: bool,
}

/// Error over all 50 action rows and success over the first `first_k` rows.
pub fn compare_chunk(reference: &[f32], actions: &[f32], first_k: usize, tolerances: &[f64]) -> Result<ChunkMetrics> {
    let dim = tolerances.len();
    if !valid_criteria(first_k, tolerances)
        || reference.len() != CHUNK_ROWS * dim
        || actions.len() != reference.len()
        || reference.iter().chain(actions).any(|v| !v.is_finite())
    {
        return Err(Error::invalid("invalid chunk shape, values or score tolerances"));
    }
    let (mut reference_sq, mut error_sq, mut success) = (0.0f64, 0.0f64, true);
    let mut max_abs = vec![0.0f64; dim];
    for (i, (&r, &a)) in reference.iter().zip(actions).enumerate() {
        let r = f64::from(r);
        let delta = (r - f64::from(a)).abs();
        reference_sq += r * r;
        error_sq += delta * delta;
        let d = i % dim;
        max_abs[d] = max_abs[d].max(delta);
        if i < first_k * dim && delta > tolerances[d] {
            success = false;
        }
    }
    Ok(ChunkMetrics { normalized_l2: error_sq.sqrt() / reference_sq.sqrt().max(1.0e-12), max_abs, success })
}

#[derive(Debug)]
pub struct CaseScore {
    pub id: String,
    pub candidate: ChunkMetrics,
    pub baseline: ChunkMetrics,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aggregate {
    pub mean_normalized_l2: f64,
    pub successful: usize,
}

#[derive(Debug)]
pub struct Report {
    pub candidates: Aggregate,
    pub baseline: Aggregate,
    pub cases: Vec<CaseScore>,
}

impl Report {
    pub fn passes(&self) -> bool {
        self.candidates.mean_normalized_l2 <= self.baseline.mean_normalized_l2
            && self.candidates.successful >= self.baseline.successful
    }
}

fn read_chunk(dir: &Path, id: &str) -> Result<(RunIdentity, Vec<f32>)> {
    let path = dir.join(format!("{id}.actions.f32"));
    let actions = std::fs::read(&path).map_err(|e| file_error(&path, &e))?;
    let marker = dir.join(format!("{id}.run.txt"));
    let text = read_text(&marker)?;
    let fields: Vec<_> = text.split_whitespace().collect();
    let invalid = || Error::invalid(format!("invalid run identity in {}", marker.display()));
    let ["DXVLARUN1", observation, noise, steps, output] = fields[..] else { return Err(invalid()) };
    let hex = |s: &str| u64::from_str_radix(s, 16).ok().filter(|_| s.len() == 16).ok_or_else(invalid);
    let identity = RunIdentity { observation: hex(observation)?, noise: hex(noise)?, steps: number(steps, "steps")? };
    if !(1..=MAX_STEPS).contains(&identity.steps) || hex(output)? != fingerprint(actions.iter().copied()) {
        return Err(invalid());
    }
    let actions = float_bytes(&actions).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))?;
    Ok((identity, actions))
}

/// Read the named FP32 cases in `reference` and their RTN4 counterparts in `reference/rtn4`.
pub fn score_directory(reference: &Path, produced: &Path) -> Result<Report> {
    let config = reference.join("score.json");
    let Criteria { first_k, tolerances, cases } =
        Criteria::parse(&read_text(&config)?).map_err(|e| Error::invalid(format!("{}: {e}", config.display())))?;
    let baseline = reference.join("rtn4");
    let mut scores = Vec::with_capacity(cases.len());
    for id in cases {
        let (identity, target) = read_chunk(reference, &id)?;
        let (candidate_id, candidate) = read_chunk(produced, &id)?;
        let (base_id, base) = read_chunk(&baseline, &id)?;
        if identity != candidate_id || identity != base_id {
            return Err(Error::invalid(format!("observation, noise or step mismatch for {id}")));
        }
        scores.push(CaseScore {
            id,
            candidate: compare_chunk(&target, &candidate, first_k, &tolerances)?,
            baseline: compare_chunk(&target, &base, first_k, &tolerances)?,
        });
    }
    let aggregate = |access: fn(&CaseScore) -> &ChunkMetrics| {
        let mut l2 = 0.0;
        let mut successful = 0;
        for row in &scores {
            let metrics = access(row);
            l2 += metrics.normalized_l2;
            successful += usize::from(metrics.success);
        }
        Aggregate { mean_normalized_l2: l2 / scores.len() as f64, successful }
    };
    Ok(Report { candidates: aggregate(|s| &s.candidate), baseline: aggregate(|s| &s.baseline), cases: scores })
}
