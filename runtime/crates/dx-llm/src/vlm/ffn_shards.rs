// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Three-core hidden-dimension-sharded fused FFNs for VLM decoders.
//!
//! With shard discovery enabled, fused FFN graphs `<stem>.dxnn` (`lLL_ffn.dxnn` or `lLL_ffn_p16.dxnn`) resolve
//! to contiguous shard files `<stem>_s0.dxnn .. <stem>_s{k-1}.dxnn` via directory scanning so
//! gaps, missing `_s0` orphans, singletons, missing tail shards across layers, and decode/prefill
//! shard count mismatches fail loudly at plan time. The shards register as shared-input `Session`
//! groups so all three DX-M1 cores execute them in one `EXEC_BATCH` call. Reduce each W2
//! plane in shard order before combining the planes, as the whole graph does.

use crate::quant::{fp24_add, fp24_down};
use crate::{Error, Result};
use dx_rt::{DType, Model};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// FFN shard discovery is enabled by default and can be disabled with `DX_VLM_SHARDED_FFN=0`.
pub(super) fn request() -> dx_rt::PathSwitch {
    dx_rt::PathSwitch::read("DX_VLM_SHARDED_FFN")
}

/// Compact decode group command streams by default when sharded FFNs are in use,
/// unless `DX_COMPACT_DECODE_GROUPS=0` explicitly turns compaction off for A/B checks.
pub(super) fn compact_decode_enabled() -> bool {
    std::env::var_os("DX_COMPACT_DECODE_GROUPS").as_deref() != Some("0".as_ref())
}

/// Compact multirow (prefill) group command streams by default when sharded FFNs are in use, unless `DX_COMPACT_PREFILL_GROUPS=0` explicitly turns compaction off for A/B checks.
pub(super) fn compact_prefill_enabled() -> bool {
    std::env::var_os("DX_COMPACT_PREFILL_GROUPS").as_deref() != Some("0".as_ref())
}

/// One candidate fused FFN graph in a VLM pack before shard discovery.
pub(super) struct FusedGraphSpec {
    pub(super) graph_idx: usize,
    pub(super) name: String,
    pub(super) seq: usize,
    pub(super) base_path: PathBuf,
}

fn scan_dir(dir: &Path) -> Result<Vec<String>> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|e| Error::system(&format!("read_dir {}", dir.display()), &e))?;
    for entry in entries {
        let entry = entry.map_err(|e| Error::system(&format!("read_dir {}", dir.display()), &e))?;
        let path = entry.path();
        if path.is_file()
            && let Some(name) = entry.file_name().to_str()
        {
            names.push(name.to_owned());
        }
    }
    Ok(names)
}

fn discover_one(base: &Path, dir_entries: &HashMap<PathBuf, Vec<String>>) -> Result<Option<Vec<PathBuf>>> {
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Error::runtime(format!("invalid FFN graph path {}", base.display())))?;
    let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("dxnn");
    let parent = base.parent().unwrap_or_else(|| Path::new("."));
    let Some(entries) = dir_entries.get(parent) else {
        return Ok(None);
    };
    let prefix = format!("{stem}_s");
    let suffix = format!(".{ext}");
    let mut indexed: Vec<(usize, PathBuf)> = Vec::new();
    for name in entries {
        let Some(mid) = name.strip_prefix(&prefix).and_then(|s| s.strip_suffix(&suffix)) else {
            continue;
        };
        if mid.is_empty() || !mid.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if mid.len() > 1 && mid.starts_with('0') {
            return Err(Error::runtime(format!(
                "non-canonical FFN shard name {} for {} (expected _s0, _s1, ...)",
                name,
                base.display()
            )));
        }
        let idx = mid
            .parse::<usize>()
            .map_err(|_| Error::runtime(format!("invalid FFN shard index in {} for {}", name, base.display())))?;
        indexed.push((idx, parent.join(name)));
    }
    if indexed.is_empty() {
        return Ok(None);
    }
    indexed.sort_unstable_by_key(|(idx, _)| *idx);
    if indexed[0].0 != 0 {
        return Err(Error::runtime(format!(
            "incomplete sharded FFN {} (missing _s0; found _s{})",
            base.display(),
            indexed[0].0
        )));
    }
    for (expected, &(actual, _)) in indexed.iter().enumerate() {
        if actual != expected {
            return Err(Error::runtime(format!(
                "gap in sharded FFN {} (missing _s{expected}, found _s{actual})",
                base.display()
            )));
        }
    }
    if indexed.len() < 2 {
        return Err(Error::runtime(format!("incomplete sharded FFN {} (found only _s0)", base.display())));
    }
    if indexed.len() == 2 {
        return Err(Error::runtime(format!("incomplete sharded FFN {} (missing _s2)", base.display())));
    }
    if indexed.len() > dx_uapi::MAX_OPS {
        return Err(Error::runtime(format!(
            "too many FFN shards for {} ({} exceeds MAX_OPS={})",
            base.display(),
            indexed.len(),
            dx_uapi::MAX_OPS
        )));
    }
    Ok(Some(indexed.into_iter().map(|(_, p)| p).collect()))
}

/// Discover `<stem>_s0.<ext> .. <stem>_s{k-1}.<ext>` beside `base` by scanning its parent directory.
/// Returns `Ok(None)` when no `<stem>_s<digits>.<ext>` shard files exist so unsharded graphs load unchanged.
#[cfg(test)]
pub(super) fn discover(base: &Path) -> Result<Option<Vec<PathBuf>>> {
    let parent = base.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
    let mut cache = HashMap::new();
    cache.insert(parent.clone(), scan_dir(&parent)?);
    discover_one(base, &cache)
}

fn fmt_count(count: Option<usize>) -> String {
    match count {
        Some(n) => format!("{n} shards"),
        None => "unsharded".to_owned(),
    }
}

/// Discover and cross-validate all candidate fused FFN shard sets in a pack.
///
/// Rejects:
/// - Gaps in shard indices (e.g., `_s0, _s1, _s3`),
/// - Orphan shards without `_s0` (e.g., `_s1, _s2`),
/// - Non-canonical zero-padded shard names (e.g., `_s00`),
/// - A nonempty set other than the three supported shards,
/// - Mixed shard counts or partially sharded layers across decode fused FFNs (catches missing tail shards),
/// - Mismatched shard counts between a decode fused FFN (`lLL_ffn`) and its prefill twin (`lLL_ffn_pS`),
/// - Mixed shard counts across prefill fused FFNs of the same sequence length.
pub(super) fn discover_all(specs: &[FusedGraphSpec]) -> Result<HashMap<usize, Vec<PathBuf>>> {
    let mut dir_cache: HashMap<PathBuf, Vec<String>> = HashMap::new();
    for spec in specs {
        let parent = spec.base_path.parent().unwrap_or_else(|| Path::new("."));
        if !dir_cache.contains_key(parent) {
            dir_cache.insert(parent.to_path_buf(), scan_dir(parent)?);
        }
    }
    let mut found: HashMap<usize, Vec<PathBuf>> = HashMap::new();
    for spec in specs {
        if let Some(shards) = discover_one(&spec.base_path, &dir_cache)? {
            found.insert(spec.graph_idx, shards);
        }
    }
    if found.is_empty() {
        return Ok(found);
    }

    // 1. Every decode fused FFN layer must agree on shard count (all unsharded, or all N shards).
    let mut decode_counts: HashMap<&str, Option<usize>> = HashMap::new();
    let mut decode_expected: Option<usize> = None;
    for spec in specs.iter().filter(|s| s.seq == 1) {
        let count = found.get(&spec.graph_idx).map(Vec::len);
        decode_counts.insert(spec.name.as_str(), count);
        if decode_expected.is_none() && count.is_some() {
            decode_expected = count;
        }
    }
    if let Some(expected) = decode_expected {
        for spec in specs.iter().filter(|s| s.seq == 1) {
            match decode_counts.get(spec.name.as_str()).copied().flatten() {
                Some(n) if n == expected => {}
                Some(n) => {
                    return Err(Error::runtime(format!(
                        "inconsistent FFN shard count for {}: found {n} shards, expected {expected}",
                        spec.name
                    )));
                }
                None => {
                    return Err(Error::runtime(format!(
                        "inconsistent sharded FFN pack: {} is unsharded while other fused FFN layers use {expected} shards",
                        spec.name
                    )));
                }
            }
        }
    }

    // 2. Every prefill fused FFN must match its decode twin (if present) and agree across the same seq.
    let mut prefill_expected: HashMap<usize, Option<usize>> = HashMap::new();
    for spec in specs.iter().filter(|s| s.seq > 1) {
        let pf_count = found.get(&spec.graph_idx).map(Vec::len);
        let suffix = format!("_p{}", spec.seq);
        if let Some(base_name) = spec.name.strip_suffix(&suffix)
            && let Some(&dec_count) = decode_counts.get(base_name)
            && pf_count != dec_count
        {
            return Err(Error::runtime(format!(
                "FFN shard count mismatch between {} ({}) and {} ({})",
                base_name,
                fmt_count(dec_count),
                spec.name,
                fmt_count(pf_count)
            )));
        }
        let entry = prefill_expected.entry(spec.seq).or_insert(None);
        if entry.is_none() && pf_count.is_some() {
            *entry = pf_count;
        }
    }
    for spec in specs.iter().filter(|s| s.seq > 1) {
        if let Some(Some(expected)) = prefill_expected.get(&spec.seq) {
            match found.get(&spec.graph_idx).map(Vec::len) {
                Some(n) if n == *expected => {}
                Some(n) => {
                    return Err(Error::runtime(format!(
                        "inconsistent FFN shard count for {}: found {n} shards, expected {expected}",
                        spec.name
                    )));
                }
                None => {
                    return Err(Error::runtime(format!(
                        "inconsistent sharded FFN pack: {} is unsharded while other p{} fused FFN layers use {expected} shards",
                        spec.name, spec.seq
                    )));
                }
            }
        }
    }

    Ok(found)
}

/// Check that every shard in a fused FFN group has identical input and output tensor layouts.
pub(super) fn validate_shard_models(name: &str, models: &[Model], width: usize, rows: usize) -> Result<()> {
    let Some((first, rest)) = models.split_first() else {
        return Err(Error::runtime(format!("empty FFN shard set for {name}")));
    };
    if rest.is_empty() {
        return Err(Error::runtime(format!("FFN shard set for {name} needs at least 2 shards")));
    }
    let ([input], [output]) = (first.inputs.as_slice(), first.outputs.as_slice()) else {
        return Err(Error::invalid(format!("expected one input and output for FFN shard {name}")));
    };
    for (t, channels) in [(input, width), (output, 2 * width)] {
        if t.dtype != DType::F32
            || t.blocked
            || t.batch != 1
            || t.rows != rows
            || t.channels != channels
            || !t.stride.is_multiple_of(4)
            || t.stride / 4 < channels
            || (rows > 1 && !t.transpose)
        {
            return Err(Error::invalid(format!("expected two-plane FFN shard layout for {name}")));
        }
    }
    for (idx, m) in rest.iter().enumerate() {
        if m.input_bytes != first.input_bytes || m.inputs != first.inputs {
            return Err(Error::runtime(format!("FFN shard {name}_s{} input layout differs from _s0", idx + 1)));
        }
        if m.output_bytes != first.output_bytes || m.outputs != first.outputs {
            return Err(Error::runtime(format!("FFN shard {name}_s{} output layout differs from _s0", idx + 1)));
        }
    }
    Ok(())
}

/// Copy one FP32 decode vector `[D]` into the shared group input area.
pub(super) fn write_f32_decode_input(m: &Model, x: &[f32], dst: &mut [u8]) -> Result<()> {
    let t = m.inputs.first().ok_or_else(|| Error::invalid("FFN shard missing input tensor"))?;
    if x.len() != t.elements() {
        return Err(Error::invalid(format!(
            "FFN shard input length mismatch: got {}, expected {}",
            x.len(),
            t.elements()
        )));
    }
    if t.dtype == DType::F32 && !t.blocked && t.plain() {
        let start = t.offset as usize;
        let len = x.len().checked_mul(4).ok_or_else(|| Error::runtime("FFN shard input size overflow"))?;
        let end = start.checked_add(len).ok_or_else(|| Error::runtime("FFN shard input offset overflow"))?;
        let slice = dst.get_mut(start..end).ok_or_else(|| Error::runtime("FFN shard input exceeds transfer buffer"))?;
        slice.copy_from_slice(bytemuck::cast_slice(x));
        return Ok(());
    }
    t.pack_f32(x, dst)?;
    Ok(())
}

/// Scratch for the two independent W2 sums. Each row in a shard output is
/// laid out as [high channels, low channels].
pub(super) struct DownPlanes<'a> {
    pub(super) high: &'a mut [f32],
    pub(super) low: &'a mut [f32],
    pub(super) width: usize,
}

impl DownPlanes<'_> {
    pub(super) fn add(&mut self, model: &Model, data: &[u8], first: bool) -> Result<()> {
        let out = &model.outputs[0];
        let stride = out.stride / 4;
        let begin = out.offset as usize;
        let end = begin.checked_add(out.bytes as usize).ok_or_else(|| Error::invalid("FFN shard output overflows"))?;
        let raw = data.get(begin..end).ok_or_else(|| Error::invalid("FFN shard output exceeds transfer"))?;
        let floats: &[f32] =
            bytemuck::try_cast_slice(raw).map_err(|_| Error::invalid("misaligned FP32 shard output"))?;
        for (r, (hi, lo)) in
            self.high.chunks_exact_mut(self.width).zip(self.low.chunks_exact_mut(self.width)).enumerate()
        {
            let begin = r * stride;
            let src = floats
                .get(begin..begin + 2 * self.width)
                .ok_or_else(|| Error::invalid("FFN shard output is missing a row"))?;
            let (src_hi, src_lo) = src.split_at(self.width);
            if first {
                hi.copy_from_slice(src_hi);
                lo.copy_from_slice(src_lo);
            } else {
                for (dst, &partial) in hi.iter_mut().zip(src_hi) {
                    *dst = fp24_add(fp24_add(*dst, 0.0), partial);
                }
                for (dst, &partial) in lo.iter_mut().zip(src_lo) {
                    *dst = fp24_add(fp24_add(*dst, 0.0), partial);
                }
            }
        }
        Ok(())
    }

    pub(super) fn group(&mut self, models: &[&Model], data: &[u8], offsets: &[usize]) -> Result<()> {
        if models.is_empty() || models.len() != offsets.len() {
            return Err(Error::invalid("FFN shard output count mismatch"));
        }
        for (i, (model, &at)) in models.iter().zip(offsets).enumerate() {
            let end = at
                .checked_add(model.output_bytes as usize)
                .ok_or_else(|| Error::invalid("FFN shard offset overflows"))?;
            let area = data.get(at..end).ok_or_else(|| Error::invalid("FFN shard output exceeds transfer"))?;
            self.add(model, area, i == 0)?;
        }
        Ok(())
    }

    pub(super) fn finish(self) {
        for (hi, &lo) in self.high.iter_mut().zip(self.low.iter()) {
            *hi = fp24_add(fp24_add(*hi, 0.0), fp24_down(lo));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dx_rt::Tensor;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "dx-vlm-ffn-shards-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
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

    fn plain_model(d: usize, rows: usize) -> Model {
        let stride = d * 4;
        let bytes = (stride * rows) as u32;
        let t = Tensor {
            name: "t".into(),
            shape: if rows == 1 { vec![1, d as u32] } else { vec![1, d as u32, 1, rows as u32] },
            offset: 0,
            bytes,
            batch: 1,
            rows,
            channels: d,
            stride,
            dtype: DType::F32,
            transpose: rows > 1,
            blocked: false,
        };
        Model {
            input_bytes: bytes,
            output_bytes: bytes,
            output_arena: bytes + 4096,
            inputs: vec![t.clone()],
            outputs: vec![t],
            ..Model::default()
        }
    }

    #[test]
    fn discover_finds_contiguous_shards_and_rejects_gaps_orphans_and_singletons() {
        let dir = TempDir::new("single");
        let base = dir.0.join("l00_ffn.dxnn");
        assert_eq!(discover(&base).unwrap(), None);

        // Orphan shards without _s0 must fail, not silently fall back to unsharded.
        fs::write(dir.0.join("l00_ffn_s1.dxnn"), b"").unwrap();
        fs::write(dir.0.join("l00_ffn_s2.dxnn"), b"").unwrap();
        assert!(discover(&base).unwrap_err().message.contains("missing _s0"));

        // Removing _s1 and adding _s0 leaves a gap [0, 2].
        fs::remove_file(dir.0.join("l00_ffn_s1.dxnn")).unwrap();
        fs::write(dir.0.join("l00_ffn_s0.dxnn"), b"").unwrap();
        assert!(discover(&base).unwrap_err().message.contains("gap in sharded FFN"));

        // Removing _s2 leaves singleton _s0.
        fs::remove_file(dir.0.join("l00_ffn_s2.dxnn")).unwrap();
        assert!(discover(&base).unwrap_err().message.contains("found only _s0"));

        // Contiguous _s0, _s1, _s2 succeeds.
        fs::write(dir.0.join("l00_ffn_s1.dxnn"), b"").unwrap();
        fs::write(dir.0.join("l00_ffn_s2.dxnn"), b"").unwrap();
        let found = discover(&base).unwrap().unwrap();
        assert_eq!(
            found,
            vec![dir.0.join("l00_ffn_s0.dxnn"), dir.0.join("l00_ffn_s1.dxnn"), dir.0.join("l00_ffn_s2.dxnn")]
        );

        // Non-canonical _s00 is rejected.
        fs::write(dir.0.join("l00_ffn_s00.dxnn"), b"").unwrap();
        assert!(discover(&base).unwrap_err().message.contains("non-canonical"));
    }

    #[test]
    fn discover_all_rejects_cross_layer_tail_loss_and_decode_prefill_mismatch() {
        let dir = TempDir::new("all");
        let specs = vec![
            FusedGraphSpec { graph_idx: 0, name: "l00_ffn".into(), seq: 1, base_path: dir.0.join("l00_ffn.dxnn") },
            FusedGraphSpec { graph_idx: 1, name: "l01_ffn".into(), seq: 1, base_path: dir.0.join("l01_ffn.dxnn") },
            FusedGraphSpec {
                graph_idx: 2,
                name: "l00_ffn_p16".into(),
                seq: 16,
                base_path: dir.0.join("l00_ffn_p16.dxnn"),
            },
            FusedGraphSpec {
                graph_idx: 3,
                name: "l01_ffn_p16".into(),
                seq: 16,
                base_path: dir.0.join("l01_ffn_p16.dxnn"),
            },
        ];
        // Unsharded pack returns empty map.
        assert!(discover_all(&specs).unwrap().is_empty());

        // Write 3 shards for all 4 graphs -> succeeds.
        for name in ["l00_ffn", "l01_ffn", "l00_ffn_p16", "l01_ffn_p16"] {
            for s in 0..3 {
                fs::write(dir.0.join(format!("{name}_s{s}.dxnn")), b"").unwrap();
            }
        }
        let found = discover_all(&specs).unwrap();
        assert_eq!(found.len(), 4);
        assert!(found.values().all(|v| v.len() == 3));

        // Missing tail shard on layer 1 decode -> rejected.
        fs::remove_file(dir.0.join("l01_ffn_s2.dxnn")).unwrap();
        assert!(discover_all(&specs).unwrap_err().message.contains("l01_ffn.dxnn (missing _s2)"));
        fs::write(dir.0.join("l01_ffn_s2.dxnn"), b"").unwrap();

        // Missing tail shard on layer 1 prefill -> decode/prefill mismatch rejected.
        fs::remove_file(dir.0.join("l01_ffn_p16_s2.dxnn")).unwrap();
        assert!(discover_all(&specs).unwrap_err().message.contains("l01_ffn_p16.dxnn (missing _s2)"));

        // Removing all prefill shards while decode is sharded -> decode/prefill mismatch rejected.
        for name in ["l00_ffn_p16", "l01_ffn_p16"] {
            for s in 0..3 {
                let _ = fs::remove_file(dir.0.join(format!("{name}_s{s}.dxnn")));
            }
        }
        assert!(discover_all(&specs).unwrap_err().message.contains("FFN shard count mismatch"));
    }

    #[test]
    fn reduces_w2_planes_before_combining_and_checks_bounds() {
        let mut m = plain_model(8, 2);
        m.inputs = plain_model(4, 2).inputs;
        validate_shard_models("l00_ffn", &[m.clone(), m.clone(), m.clone()], 4, 2).unwrap();
        assert!(validate_shard_models("l00_ffn", &[m.clone(), m.clone()], 4, 1).is_err());
        let mut bad_dtype = m.clone();
        bad_dtype.outputs[0].dtype = DType::I8;
        assert!(validate_shard_models("l00_ffn", &[bad_dtype, m.clone()], 4, 2).is_err());

        // An FP24 K-split tie (1 + 2^-16) rounds down before the third group.
        let a = [1.0f32, 2.0, 3.0, 4.0, 0.5, -1.0, 0.25, 2.0];
        let b = [1.0f32 / 65536.0, -1.0, 0.25, 2.0, 0.5, 1.0, -0.25, -2.0];
        let c = [-1.0f32, 3.0, -0.5, 1.0, 1.0, 0.0, 0.0, 0.0];
        let data: Vec<f32> = [a, a, b, b, c, c].into_iter().flatten().collect();
        let mut high = [0.0; 8];
        let mut low = [0.0; 8];
        let mut sums = DownPlanes { high: &mut high, low: &mut low, width: 4 };
        assert!(sums.group(&[&m, &m, &m], bytemuck::cast_slice(&data), &[0, 64, 132]).is_err());
        sums.group(&[&m, &m, &m], bytemuck::cast_slice(&data), &[0, 64, 128]).unwrap();
        sums.finish();
        let result = [2.0 / 256.0, 4.0, 2.75, 7.0];
        assert_eq!(&high[..4], &result);
        assert_eq!(&high[4..], &result);

        let x = [1.0f32, -2.0, 3.5, 0.25];
        let mut bytes = [0u8; 16];
        let decode = plain_model(4, 1);
        write_f32_decode_input(&decode, &x, &mut bytes).unwrap();
        assert_eq!(bytes, bytemuck::cast::<_, [u8; 16]>(x));
        assert!(write_f32_decode_input(&decode, &x[..2], &mut bytes).is_err());
    }
}
