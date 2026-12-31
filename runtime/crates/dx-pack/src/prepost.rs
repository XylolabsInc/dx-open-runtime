// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Declarative SIMD-friendly pre- and post-processing driven by [`IoHints`]:
//! RGB normalization, aspect-preserving letterbox resize, Softmax, Top-K, anchor-free YOLO
//! decode + NMS, and log-Mel spectrogram computation.

use crate::schema::{AudioMelHint, ClassificationHint, LetterboxHint, RgbNormalizeHint, TensorLayout, YoloHint};
use crate::{Error, Result};

/// Scale and padding transform recorded during [`PrePostProcessor::letterbox_rgb`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LetterboxTransform {
    pub src_width: u32,
    pub src_height: u32,
    pub dst_width: u32,
    pub dst_height: u32,
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

/// One decoded object detection box in XYXY pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub class_id: u32,
}

/// Stateless pre- and post-processor driven by [`crate::schema::IoHints`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PrePostProcessor;

const MAX_IMAGE_BYTES: usize = 256 * 1024 * 1024;
const MAX_TENSOR_ELEMS: usize = 64 * 1024 * 1024;
const MAX_FFT_SIZE: usize = 65_536;
const MAX_MELS: usize = 4_096;

impl PrePostProcessor {
    /// Resize packed `u8` RGB `[src_h, src_w, 3]` with aspect-preserving letterbox padding.
    pub fn letterbox_rgb(
        rgb: &[u8],
        src_w: u32,
        src_h: u32,
        hint: &LetterboxHint,
    ) -> Result<(Vec<u8>, LetterboxTransform)> {
        if src_w == 0 || src_h == 0 || hint.target_width == 0 || hint.target_height == 0 {
            return Err(Error::invalid("invalid RGB input or letterbox dimensions"));
        }
        let expected = (src_w as usize)
            .checked_mul(src_h as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::invalid("RGB input dimensions overflow"))?;
        if rgb.len() != expected {
            return Err(Error::invalid("invalid RGB input or letterbox dimensions"));
        }
        let scale = (hint.target_width as f32 / src_w as f32).min(hint.target_height as f32 / src_h as f32);
        let new_w = ((src_w as f32 * scale).round() as u32).clamp(1, hint.target_width);
        let new_h = ((src_h as f32 * scale).round() as u32).clamp(1, hint.target_height);
        let pad_x = (hint.target_width - new_w) / 2;
        let pad_y = (hint.target_height - new_h) / 2;

        let dst_w = hint.target_width as usize;
        let dst_h = hint.target_height as usize;
        let out_bytes = dst_w
            .checked_mul(dst_h)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::invalid("letterbox target dimensions overflow"))?;
        if out_bytes > MAX_IMAGE_BYTES {
            return Err(Error::invalid("letterbox target image exceeds size limit"));
        }
        let mut out = vec![hint.pad_value; out_bytes];

        // Bilinear resize into the centered ROI.
        let sw = src_w as usize;
        let sh = src_h as usize;
        let nw = new_w as usize;
        let nh = new_h as usize;
        for dy in 0..nh {
            let fy = ((dy as f32 + 0.5) * (sh as f32 / nh as f32) - 0.5).clamp(0.0, (sh - 1) as f32);
            // (sh - 1) as f32 can round up to sh for very tall images
            let y0 = (fy.floor() as usize).min(sh - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let dst_row = (pad_y as usize + dy) * dst_w;
            for dx in 0..nw {
                let fx = ((dx as f32 + 0.5) * (sw as f32 / nw as f32) - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = (fx.floor() as usize).min(sw - 1);
                let x1 = (x0 + 1).min(sw - 1);
                let wx = fx - x0 as f32;

                let i00 = (y0 * sw + x0) * 3;
                let i01 = (y0 * sw + x1) * 3;
                let i10 = (y1 * sw + x0) * 3;
                let i11 = (y1 * sw + x1) * 3;
                let o = (dst_row + pad_x as usize + dx) * 3;
                for c in 0..3 {
                    let top = f32::from(rgb[i00 + c]) * (1.0 - wx) + f32::from(rgb[i01 + c]) * wx;
                    let bot = f32::from(rgb[i10 + c]) * (1.0 - wx) + f32::from(rgb[i11 + c]) * wx;
                    let val = top * (1.0 - wy) + bot * wy;
                    out[o + c] = val.round().clamp(0.0, 255.0) as u8;
                }
            }
        }

        Ok((
            out,
            LetterboxTransform {
                src_width: src_w,
                src_height: src_h,
                dst_width: hint.target_width,
                dst_height: hint.target_height,
                scale,
                pad_x: pad_x as f32,
                pad_y: pad_y as f32,
            },
        ))
    }

    /// Normalize packed `u8` RGB/BGR `[height, width, 3]` to FP32 using `(x * scale - mean[c]) / std[c]`.
    pub fn rgb_normalize(rgb: &[u8], width: u32, height: u32, hint: &RgbNormalizeHint) -> Result<Vec<f32>> {
        if width == 0 || height == 0 {
            return Err(Error::invalid("RGB buffer length does not match width * height * 3"));
        }
        if !hint.scale.is_finite()
            || hint.mean.iter().any(|v| !v.is_finite())
            || hint.std.iter().any(|v| !v.is_finite() || *v == 0.0)
        {
            return Err(Error::invalid("invalid RGB normalization scale, mean, or std"));
        }
        let pixels =
            (width as usize).checked_mul(height as usize).ok_or_else(|| Error::invalid("RGB dimensions overflow"))?;
        let total = pixels.checked_mul(3).ok_or_else(|| Error::invalid("RGB buffer size overflow"))?;
        if rgb.len() != total {
            return Err(Error::invalid("RGB buffer length does not match width * height * 3"));
        }
        let inv_std = [1.0 / hint.std[0], 1.0 / hint.std[1], 1.0 / hint.std[2]];
        let mul = [hint.scale * inv_std[0], hint.scale * inv_std[1], hint.scale * inv_std[2]];
        let sub = [hint.mean[0] * inv_std[0], hint.mean[1] * inv_std[1], hint.mean[2] * inv_std[2]];
        let ch_map = if hint.bgr { [2usize, 1, 0] } else { [0, 1, 2] };

        match hint.output_layout {
            TensorLayout::Nchw => {
                if total > MAX_TENSOR_ELEMS {
                    return Err(Error::invalid("normalized RGB tensor exceeds size limit"));
                }
                let mut out = vec![0.0f32; total];
                let (c0, rest) = out.split_at_mut(pixels);
                let (c1, c2) = rest.split_at_mut(pixels);
                for (p, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
                    c0[p] = f32::from(px[ch_map[0]]).mul_add(mul[0], -sub[0]);
                    c1[p] = f32::from(px[ch_map[1]]).mul_add(mul[1], -sub[1]);
                    c2[p] = f32::from(px[ch_map[2]]).mul_add(mul[2], -sub[2]);
                }
                Ok(out)
            }
            TensorLayout::Nhwc => {
                let row_elems_unpadded =
                    (width as usize).checked_mul(3).ok_or_else(|| Error::invalid("RGB row width overflow"))?;
                let min_stride_bytes =
                    row_elems_unpadded.checked_mul(4).ok_or_else(|| Error::invalid("RGB row byte stride overflow"))?;
                let row_stride_elems = match hint.nhwc_stride_bytes {
                    Some(stride_b) if (stride_b as usize) >= min_stride_bytes && stride_b.is_multiple_of(4) => {
                        (stride_b as usize) / 4
                    }
                    _ => row_elems_unpadded,
                };
                let out_elems = (height as usize)
                    .checked_mul(row_stride_elems)
                    .ok_or_else(|| Error::invalid("NHWC output tensor size overflow"))?;
                if out_elems > MAX_TENSOR_ELEMS {
                    return Err(Error::invalid("NHWC normalized RGB tensor exceeds size limit"));
                }
                let mut out = vec![0.0f32; out_elems];
                for y in 0..height as usize {
                    let src_row = &rgb[y * row_elems_unpadded..(y + 1) * row_elems_unpadded];
                    let dst_row = &mut out[y * row_stride_elems..y * row_stride_elems + row_elems_unpadded];
                    for (px, dst) in src_row.as_chunks::<3>().0.iter().zip(dst_row.as_chunks_mut::<3>().0.iter_mut()) {
                        dst[0] = f32::from(px[ch_map[0]]).mul_add(mul[0], -sub[0]);
                        dst[1] = f32::from(px[ch_map[1]]).mul_add(mul[1], -sub[1]);
                        dst[2] = f32::from(px[ch_map[2]]).mul_add(mul[2], -sub[2]);
                    }
                }
                Ok(out)
            }
        }
    }

    /// Numerically stable Softmax with temperature scaling.
    pub fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
        if logits.is_empty() {
            return Vec::new();
        }
        let inv_t = if temperature > 0.0 && temperature.is_finite() { 1.0 / temperature } else { 1.0 };
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut out = vec![0.0f32; logits.len()];
        let mut sum = 0.0f64;
        for (dst, &x) in out.iter_mut().zip(logits) {
            let e = ((x - max_v) * inv_t).exp();
            *dst = e;
            sum += f64::from(e);
        }
        if sum > 0.0 {
            let inv_sum = (1.0 / sum) as f32;
            for v in &mut out {
                *v *= inv_sum;
            }
        }
        out
    }

    /// Return Top-K `(index, value)` pairs.
    pub fn top_k(values: &[f32], k: usize, largest: bool, sorted: bool) -> Vec<(usize, f32)> {
        let mut pairs: Vec<(usize, f32)> = values.iter().copied().enumerate().collect();
        let cmp = |a: &(usize, f32), b: &(usize, f32)| {
            let ord = a.1.total_cmp(&b.1);
            if largest { ord.reverse() } else { ord }.then_with(|| a.0.cmp(&b.0))
        };
        let keep = k.min(pairs.len());
        if keep < pairs.len() {
            pairs.select_nth_unstable_by(keep, cmp);
            pairs.truncate(keep);
        }
        if sorted {
            pairs.sort_by(cmp);
        }
        pairs
    }

    /// Run classification post-processing (optional Softmax + Top-K).
    pub fn classify(logits: &[f32], hint: &ClassificationHint) -> Vec<(usize, f32)> {
        if hint.apply_softmax {
            let probs = Self::softmax(logits, hint.temperature);
            Self::top_k(&probs, hint.top_k, true, true)
        } else {
            Self::top_k(logits, hint.top_k, true, true)
        }
    }

    /// Decode anchor-free YOLO predictions and apply IoU Non-Maximum Suppression.
    ///
    /// Supports both direct box format `[num_boxes, 4 + num_classes]` (`[cx, cy, w, h, cls...]`)
    /// and DFL format `[num_boxes, 4 * reg_max + num_classes]` when `reg_max > 0` and row width
    /// matches `4 * reg_max + num_classes`.
    pub fn yolo_decode_and_nms(
        raw: &[f32],
        num_boxes: usize,
        hint: &YoloHint,
        letterbox: Option<&LetterboxTransform>,
    ) -> Result<Vec<Detection>> {
        if num_boxes == 0 || hint.num_classes == 0 {
            return Ok(Vec::new());
        }
        let nc = hint.num_classes as usize;
        let direct_cols = nc.checked_add(4).ok_or_else(|| Error::invalid("YOLO class count overflow"))?;
        let dfl_cols = (hint.reg_max as usize)
            .checked_mul(4)
            .and_then(|v| v.checked_add(nc))
            .ok_or_else(|| Error::invalid("YOLO DFL column count overflow"))?;

        let direct_len = num_boxes.checked_mul(direct_cols);
        let dfl_len = num_boxes.checked_mul(dfl_cols);
        let is_dfl = hint.reg_max > 0 && dfl_len == Some(raw.len());
        let is_direct = direct_len == Some(raw.len());
        if !is_dfl && !is_direct {
            return Err(Error::invalid(format!(
                "YOLO output length {} matches neither direct ({:?}) nor DFL ({:?}) for {num_boxes} boxes",
                raw.len(),
                direct_len,
                dfl_len
            )));
        }

        let mut candidates = Vec::new();
        if is_direct {
            for row in raw.chunks_exact(direct_cols) {
                let (cx, cy, w, h) = (row[0], row[1], row[2], row[3]);
                let (best_cls, best_score) = best_class(&row[4..]);
                if best_score < hint.conf_threshold {
                    continue;
                }
                let (x1, y1, x2, y2) = unletterbox(cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h, letterbox);
                candidates.push(Detection { x1, y1, x2, y2, score: best_score, class_id: best_cls });
            }
        } else {
            let mut total_cells = 0usize;
            for &stride in &hint.strides {
                if stride == 0 {
                    return Err(Error::invalid("YOLO stride must be non-zero"));
                }
                let gw = (hint.input_width / stride) as usize;
                let gh = (hint.input_height / stride) as usize;
                let cells = gw.checked_mul(gh).ok_or_else(|| Error::invalid("YOLO grid dimensions overflow"))?;
                total_cells =
                    total_cells.checked_add(cells).ok_or_else(|| Error::invalid("YOLO total grid cells overflow"))?;
            }
            if total_cells != num_boxes {
                return Err(Error::invalid(format!(
                    "DFL grid size {total_cells} != num_boxes {num_boxes} for strides {:?}",
                    hint.strides
                )));
            }
            // Build multi-scale anchor grid centers from hint.strides.
            let mut grid: Vec<(f32, f32, f32)> = Vec::with_capacity(num_boxes);
            for &stride in &hint.strides {
                let gw = (hint.input_width / stride) as usize;
                let gh = (hint.input_height / stride) as usize;
                for y in 0..gh {
                    for x in 0..gw {
                        grid.push(((x as f32 + 0.5) * stride as f32, (y as f32 + 0.5) * stride as f32, stride as f32));
                    }
                }
            }
            let rm = hint.reg_max as usize;
            for (row, &(ax, ay, stride)) in raw.chunks_exact(dfl_cols).zip(&grid) {
                let (best_cls, best_score) = best_class(&row[4 * rm..]);
                if best_score < hint.conf_threshold {
                    continue;
                }
                let mut ltrb = [0.0f32; 4];
                for side in 0..4 {
                    let probs = Self::softmax(&row[side * rm..(side + 1) * rm], 1.0);
                    ltrb[side] = probs.iter().enumerate().map(|(i, &p)| i as f32 * p).sum::<f32>() * stride;
                }
                let (x1, y1, x2, y2) = unletterbox(ax - ltrb[0], ay - ltrb[1], ax + ltrb[2], ay + ltrb[3], letterbox);
                candidates.push(Detection { x1, y1, x2, y2, score: best_score, class_id: best_cls });
            }
        }

        // Sort descending by confidence and apply greedy IoU NMS.
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut kept: Vec<Detection> = Vec::with_capacity(candidates.len().min(hint.max_detections));
        for det in candidates {
            if kept.len() >= hint.max_detections {
                break;
            }
            let suppressed = kept
                .iter()
                .any(|k| (hint.class_agnostic || k.class_id == det.class_id) && box_iou(k, &det) > hint.iou_threshold);
            if !suppressed {
                kept.push(det);
            }
        }
        Ok(kept)
    }

    /// Compute log-Mel spectrogram `[n_frames, n_mels]` from mono PCM samples.
    pub fn audio_mel_spectrogram(pcm: &[f32], hint: &AudioMelHint) -> Result<Vec<f32>> {
        let n_fft = hint.n_fft as usize;
        let hop = hint.hop_length as usize;
        let win_len = hint.win_length as usize;
        let n_mels = hint.n_mels as usize;
        if hint.sample_rate == 0
            || n_fft == 0
            || n_fft > MAX_FFT_SIZE
            || hop == 0
            || win_len == 0
            || win_len > n_fft
            || n_mels == 0
            || n_mels > MAX_MELS
            || !hint.f_min.is_finite()
            || !hint.f_max.is_finite()
            || hint.f_min < 0.0
            || hint.f_max <= hint.f_min
            || !hint.log_floor.is_finite()
            || hint.log_floor <= 0.0
        {
            return Err(Error::invalid("invalid audio_mel parameters"));
        }
        let padded: Vec<f32> = if hint.center {
            let pad = n_fft / 2;
            let padded_len = pad
                .checked_mul(2)
                .and_then(|p| pcm.len().checked_add(p))
                .ok_or_else(|| Error::invalid("padded audio length overflow"))?;
            if padded_len > MAX_TENSOR_ELEMS {
                return Err(Error::invalid("padded audio length exceeds size limit"));
            }
            let mut v = vec![0.0f32; padded_len];
            v[pad..pad + pcm.len()].copy_from_slice(pcm);
            v
        } else {
            pcm.to_vec()
        };
        if padded.len() < n_fft {
            return Ok(Vec::new());
        }
        let n_frames = (padded.len() - n_fft) / hop + 1;
        let n_bins = n_fft / 2 + 1;
        let basis_len = n_bins.checked_mul(win_len).ok_or_else(|| Error::invalid("DFT basis size overflow"))?;
        let fb_len = n_mels.checked_mul(n_bins).ok_or_else(|| Error::invalid("Mel filterbank size overflow"))?;
        let out_len = n_frames.checked_mul(n_mels).ok_or_else(|| Error::invalid("Mel spectrogram size overflow"))?;
        if basis_len > MAX_TENSOR_ELEMS || fb_len > MAX_TENSOR_ELEMS || out_len > MAX_TENSOR_ELEMS {
            return Err(Error::invalid("Mel spectrogram workspace exceeds size limit"));
        }

        // Periodic Hann window folded into precomputed DFT basis rows [n_bins, win_len].
        let window: Vec<f32> = (0..win_len)
            .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / win_len as f32).cos()))
            .collect();
        let mut cos_basis = vec![0.0f32; basis_len];
        let mut sin_basis = vec![0.0f32; basis_len];
        for k in 0..n_bins {
            let freq = -2.0 * std::f32::consts::PI * k as f32 / n_fft as f32;
            let c_row = &mut cos_basis[k * win_len..(k + 1) * win_len];
            let s_row = &mut sin_basis[k * win_len..(k + 1) * win_len];
            for n in 0..win_len {
                let (sn, cs) = (freq * n as f32).sin_cos();
                c_row[n] = window[n] * cs;
                s_row[n] = window[n] * sn;
            }
        }
        let mel_fb = build_mel_filterbank(hint.sample_rate as f32, n_fft, n_mels, hint.f_min, hint.f_max);
        let mel_spans: Vec<(usize, usize)> = (0..n_mels)
            .map(|m| {
                let row = &mel_fb[m * n_bins..(m + 1) * n_bins];
                let first = row.iter().position(|&w| w > 0.0).unwrap_or(0);
                let last = row.iter().rposition(|&w| w > 0.0).map_or(first, |i| i + 1);
                (first, last)
            })
            .collect();

        let mut out = vec![0.0f32; out_len];
        let mut power = vec![0.0f32; n_bins];

        for f in 0..n_frames {
            let frame = &padded[f * hop..f * hop + win_len];
            let (f_chunks, f_tail) = frame.as_chunks::<8>();
            for (k, p_slot) in power.iter_mut().enumerate() {
                let c_row = &cos_basis[k * win_len..(k + 1) * win_len];
                let s_row = &sin_basis[k * win_len..(k + 1) * win_len];
                let (c_chunks, c_tail) = c_row.as_chunks::<8>();
                let (s_chunks, s_tail) = s_row.as_chunks::<8>();
                let mut re_acc = [0.0f32; 8];
                let mut im_acc = [0.0f32; 8];
                for ((fc, cc), sc) in f_chunks.iter().zip(c_chunks).zip(s_chunks) {
                    for l in 0..8 {
                        re_acc[l] = fc[l].mul_add(cc[l], re_acc[l]);
                        im_acc[l] = fc[l].mul_add(sc[l], im_acc[l]);
                    }
                }
                let mut re = (re_acc[0] + re_acc[4])
                    + (re_acc[2] + re_acc[6])
                    + (re_acc[1] + re_acc[5])
                    + (re_acc[3] + re_acc[7]);
                let mut im = (im_acc[0] + im_acc[4])
                    + (im_acc[2] + im_acc[6])
                    + (im_acc[1] + im_acc[5])
                    + (im_acc[3] + im_acc[7]);
                for ((&s, &c), &sn) in f_tail.iter().zip(c_tail).zip(s_tail) {
                    re = s.mul_add(c, re);
                    im = s.mul_add(sn, im);
                }
                *p_slot = re * re + im * im;
            }
            let out_frame = &mut out[f * n_mels..(f + 1) * n_mels];
            for (m, &(lo, hi)) in mel_spans.iter().enumerate() {
                let row = &mel_fb[m * n_bins + lo..m * n_bins + hi];
                let energy: f32 = row.iter().zip(&power[lo..hi]).fold(0.0f32, |acc, (&w, &p)| w.mul_add(p, acc));
                out_frame[m] = energy.max(hint.log_floor).ln();
            }
        }
        Ok(out)
    }
}

fn best_class(scores: &[f32]) -> (u32, f32) {
    let mut best_idx = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &s) in scores.iter().enumerate() {
        if s > best_val {
            best_val = s;
            best_idx = i as u32;
        }
    }
    (best_idx, best_val)
}

fn unletterbox(x1: f32, y1: f32, x2: f32, y2: f32, lb: Option<&LetterboxTransform>) -> (f32, f32, f32, f32) {
    if let Some(t) = lb {
        let inv = if t.scale > 0.0 { 1.0 / t.scale } else { 1.0 };
        let ux1 = ((x1 - t.pad_x) * inv).clamp(0.0, t.src_width as f32);
        let uy1 = ((y1 - t.pad_y) * inv).clamp(0.0, t.src_height as f32);
        let ux2 = ((x2 - t.pad_x) * inv).clamp(0.0, t.src_width as f32);
        let uy2 = ((y2 - t.pad_y) * inv).clamp(0.0, t.src_height as f32);
        (ux1, uy1, ux2, uy2)
    } else {
        (x1, y1, x2, y2)
    }
}

fn box_iou(a: &Detection, b: &Detection) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank(sr: f32, n_fft: usize, n_mels: usize, f_min: f32, f_max: f32) -> Vec<f32> {
    let n_bins = n_fft / 2 + 1;
    let m_min = hz_to_mel(f_min);
    let m_max = hz_to_mel(f_max);
    let pts: Vec<f32> =
        (0..n_mels + 2).map(|i| mel_to_hz(m_min + (m_max - m_min) * (i as f32 / (n_mels + 1) as f32))).collect();
    let bin_freqs: Vec<f32> = (0..n_bins).map(|k| (k as f32) * sr / (n_fft as f32)).collect();
    let mut fb = vec![0.0f32; n_mels * n_bins];
    for m in 0..n_mels {
        let (f_left, f_center, f_right) = (pts[m], pts[m + 1], pts[m + 2]);
        for (k, &freq) in bin_freqs.iter().enumerate() {
            let w = if freq >= f_left && freq <= f_center && f_center > f_left {
                (freq - f_left) / (f_center - f_left)
            } else if freq > f_center && freq <= f_right && f_right > f_center {
                (f_right - freq) / (f_right - f_center)
            } else {
                0.0
            };
            fb[m * n_bins + k] = w;
        }
    }
    fb
}
