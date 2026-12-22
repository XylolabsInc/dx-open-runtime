// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Image and state preprocessing of GR00T-N1.7's DROID embodiment: OpenCV's enlarging INTER_AREA
//! resize, centre crop, PyTorch's antialiased bicubic resize on U8, Qwen3-VL patch rows, state scaling.

use crate::{Error, Result};

pub const DROID_INPUT_HEIGHT: usize = 180;
pub const DROID_INPUT_WIDTH: usize = 320;
pub const DROID_SHORTEST_EDGE: usize = 256;
pub const DROID_CROP_FRACTION: f64 = 0.95;
pub const DROID_MIN_PIXELS: usize = 65_536;
pub const DROID_MAX_PIXELS: usize = 16_777_216;
pub const DROID_IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
pub const DROID_IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];
pub const DROID_RESCALE_FACTOR: f64 = 1.0 / 255.0;
pub const DROID_MAX_STATE_DIM: usize = 132;
pub const DROID_EMBODIMENT_ID: i32 = 24;

pub const DROID_PATCH_SPEC: PatchSpec = PatchSpec { patch_size: 16, temporal_patch_size: 2, merge_size: 2 };

/// Longest side over shortest. The short side is enlarged to 256, so a thin strip would need gigabytes.
const MAX_ASPECT: usize = 8;

const CV_INTER_RESIZE_COEF_BITS: i32 = 11;
const CV_INTER_RESIZE_COEF_SCALE: i32 = 1 << CV_INTER_RESIZE_COEF_BITS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchSpec {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
}

/// Follows Albumentations `_func_max_size` (`SmallestMaxSize`) + `py3round`.
#[must_use]
pub fn smallest_max_size_dims(height: usize, width: usize, max_size: usize) -> (usize, usize) {
    assert!(height > 0 && width > 0 && max_size > 0);
    if height.min(width) == max_size {
        return (height, width);
    }
    let scale = (max_size as f64) / (height.min(width) as f64);
    let new_h = (((height as f64) * scale).round_ties_even() as usize).max(1);
    let new_w = (((width as f64) * scale).round_ties_even() as usize).max(1);
    (new_h, new_w)
}

/// The crop window of Isaac-GR00T's `FractionalCenterCrop` (`image_augmentations.py`).
#[must_use]
pub fn fractional_center_crop_coords(height: usize, width: usize, crop_fraction: f64) -> (usize, usize, usize, usize) {
    assert!(height > 0 && width > 0);
    assert!(crop_fraction > 0.0 && crop_fraction <= 1.0);
    let crop_h = (((height as f64) * crop_fraction) as usize).max(1);
    let crop_w = (((width as f64) * crop_fraction) as usize).max(1);
    let y_min = (height - crop_h) / 2;
    let x_min = (width - crop_w) / 2;
    (x_min, y_min, crop_w, crop_h)
}

pub fn fractional_center_crop_u8(
    src: &[u8],
    height: usize,
    width: usize,
    crop_fraction: f64,
) -> Result<(Vec<u8>, usize, usize)> {
    check_rgb(src, height, width)?;
    if !(crop_fraction > 0.0 && crop_fraction <= 1.0) {
        return Err(Error::invalid("the crop fraction must be in (0, 1]"));
    }
    let (x_min, y_min, crop_w, crop_h) = fractional_center_crop_coords(height, width, crop_fraction);
    let mut dst = Vec::with_capacity(crop_h * crop_w * 3);
    for y in y_min..(y_min + crop_h) {
        let start = (y * width + x_min) * 3;
        dst.extend_from_slice(&src[start..start + crop_w * 3]);
    }
    Ok((dst, crop_h, crop_w))
}

/// `cv::resize(..., INTER_AREA)` of OpenCV (`modules/imgproc/src/resize.cpp`) for sides that grow or
/// stay: linear interpolation with INTER_AREA's coordinates and 11-bit weights. OpenCV averages
/// areas when a side shrinks; that case is refused.
pub fn cv_resize_inter_area_u8(src: &[u8], src_h: usize, src_w: usize, dst_h: usize, dst_w: usize) -> Result<Vec<u8>> {
    check_rgb(src, src_h, src_w)?;
    if dst_h < src_h || dst_w < src_w {
        return Err(Error::invalid(format!("INTER_AREA from {src_h}x{src_w} to {dst_h}x{dst_w} would shrink a side")));
    }
    if src_h == dst_h && src_w == dst_w {
        return Ok(src.to_vec());
    }

    let inv_scale_x = (dst_w as f64) / (src_w as f64);
    let inv_scale_y = (dst_h as f64) / (src_h as f64);
    let scale_x = 1.0 / inv_scale_x;
    let scale_y = 1.0 / inv_scale_y;

    let x_tab = cv_inter_area_linear_tab(src_w, dst_w, inv_scale_x, scale_x);
    let y_tab = cv_inter_area_linear_tab(src_h, dst_h, inv_scale_y, scale_y);

    let dst_row_len = dst_w * 3;
    let mut dst = vec![0_u8; dst_h * dst_row_len];
    let mut cache0: (Option<usize>, Vec<i32>) = (None, vec![0_i32; dst_row_len]);
    let mut cache1: (Option<usize>, Vec<i32>) = (None, vec![0_i32; dst_row_len]);

    for (dy, &(sy0, sy1, b0, b1)) in y_tab.iter().enumerate() {
        let row0_idx = ensure_h_row(src, src_w, sy0, &x_tab, &mut cache0, &mut cache1);
        let row1_idx = ensure_h_row(src, src_w, sy1, &x_tab, &mut cache0, &mut cache1);

        let s0 = if row0_idx == 0 { &cache0.1 } else { &cache1.1 };
        let s1 = if row1_idx == 0 { &cache0.1 } else { &cache1.1 };

        let b0_i32 = i32::from(b0);
        let b1_i32 = i32::from(b1);
        let dst_row = &mut dst[dy * dst_row_len..(dy + 1) * dst_row_len];
        for ((dst_px, &p0), &p1) in dst_row.iter_mut().zip(s0.iter()).zip(s1.iter()) {
            let v0 = (b0_i32 * (p0 >> 4)) >> 16;
            let v1 = (b1_i32 * (p1 >> 4)) >> 16;
            *dst_px = ((v0 + v1 + 2) >> 2).clamp(0, 255) as u8;
        }
    }

    Ok(dst)
}

/// An RGB U8 image of the given size.
fn check_rgb(src: &[u8], h: usize, w: usize) -> Result<()> {
    if h == 0 || w == 0 || h > 8192 || w > 8192 || src.len() != h * w * 3 {
        return Err(Error::invalid(format!("{} bytes are not a {h}x{w} RGB image", src.len())));
    }
    Ok(())
}

fn cv_inter_area_linear_tab(
    src_len: usize,
    dst_len: usize,
    inv_scale: f64,
    scale: f64,
) -> Vec<(usize, usize, i16, i16)> {
    let coef_scale = CV_INTER_RESIZE_COEF_SCALE as f32;
    let max_s = (src_len as isize) - 1;
    let mut tab = Vec::with_capacity(dst_len);
    for d in 0..dst_len {
        let mut s = ((d as f64) * scale).floor() as isize;
        let mut f = (((d + 1) as f64) - ((s + 1) as f64) * inv_scale) as f32;
        f = if f <= 0.0 { 0.0 } else { f - f.floor() };
        if s < 0 {
            f = 0.0;
            s = 0;
        }
        if s >= max_s {
            f = 0.0;
            s = max_s;
        }
        let s0 = s as usize;
        let s1 = (s0 + 1).min(src_len - 1);
        let c0 = ((1.0_f32 - f) * coef_scale).round_ties_even() as i16;
        let c1 = (f * coef_scale).round_ties_even() as i16;
        tab.push((s0, s1, c0, c1));
    }
    tab
}

fn ensure_h_row(
    src: &[u8],
    src_w: usize,
    sy: usize,
    x_tab: &[(usize, usize, i16, i16)],
    cache0: &mut (Option<usize>, Vec<i32>),
    cache1: &mut (Option<usize>, Vec<i32>),
) -> usize {
    if cache0.0 == Some(sy) {
        return 0;
    }
    if cache1.0 == Some(sy) {
        return 1;
    }
    let slot = match (cache0.0, cache1.0) {
        (None, _) => 0,
        (_, None) => 1,
        (Some(y0), Some(y1)) => usize::from(y0 > y1),
    };
    let target = if slot == 0 { cache0 } else { cache1 };
    let src_row = &src[sy * src_w * 3..(sy + 1) * src_w * 3];
    for (dx, &(sx0, sx1, a0, a1)) in x_tab.iter().enumerate() {
        let a0_i32 = i32::from(a0);
        let a1_i32 = i32::from(a1);
        let p0 = sx0 * 3;
        let p1 = sx1 * 3;
        let dst_p = dx * 3;
        target.1[dst_p] = a0_i32 * i32::from(src_row[p0]) + a1_i32 * i32::from(src_row[p1]);
        target.1[dst_p + 1] = a0_i32 * i32::from(src_row[p0 + 1]) + a1_i32 * i32::from(src_row[p1 + 1]);
        target.1[dst_p + 2] = a0_i32 * i32::from(src_row[p0 + 2]) + a1_i32 * i32::from(src_row[p1 + 2]);
    }
    target.0 = Some(sy);
    slot
}

/// Follows HuggingFace `transformers` `models/qwen2_vl/image_processing_qwen2_vl.py:smart_resize`.
#[must_use]
pub fn smart_resize_dims(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    assert!(height > 0 && width > 0 && factor > 0);
    assert!((height.max(width) as f64) / (height.min(width) as f64) <= 200.0, "aspect ratio must be <= 200");

    let f = factor as f64;
    let mut h_bar = ((height as f64) / f).round_ties_even() as usize * factor;
    let mut w_bar = ((width as f64) / f).round_ties_even() as usize * factor;

    if h_bar * w_bar > max_pixels {
        let beta = (((height as f64) * (width as f64)) / (max_pixels as f64)).sqrt();
        h_bar = (((height as f64) / beta / f).floor() as usize * factor).max(factor);
        w_bar = (((width as f64) / beta / f).floor() as usize * factor).max(factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / ((height as f64) * (width as f64))).sqrt();
        h_bar = ((height as f64) * beta / f).ceil() as usize * factor;
        w_bar = ((width as f64) * beta / f).ceil() as usize * factor;
    }

    (h_bar, w_bar)
}

/// PyTorch's antialiased bicubic resize of U8 images (`aten/src/ATen/native/cpu/UpSampleKernelAVXAntialias.h`),
/// as torchvision's `resize(..., BICUBIC, antialias=True)` runs it: rows first, then columns, with
/// weights rounded to 16-bit integers for each direction.
pub fn torch_bicubic_aa_resize_u8(
    src: &[u8],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Result<Vec<u8>> {
    check_rgb(src, src_h, src_w)?;
    if !(1..=8192).contains(&dst_h) || !(1..=8192).contains(&dst_w) {
        return Err(Error::invalid(format!("cannot resize to {dst_h}x{dst_w}")));
    }
    let mut rows = src.to_vec();
    if src_w != dst_w {
        let (spans, precision) = integer_weights(src_w, dst_w);
        rows = vec![0; src_h * dst_w * 3];
        for (src_row, dst_row) in src.chunks_exact(src_w * 3).zip(rows.chunks_exact_mut(dst_w * 3)) {
            for (span, dst) in spans.iter().zip(dst_row.as_chunks_mut::<3>().0) {
                for (c, d) in dst.iter_mut().enumerate() {
                    *d = weighted(span, precision, |i| src_row[i * 3 + c]);
                }
            }
        }
    }
    if src_h == dst_h {
        return Ok(rows);
    }
    let (spans, precision) = integer_weights(src_h, dst_h);
    let width = dst_w * 3;
    let mut dst = vec![0; dst_h * width];
    for (span, dst_row) in spans.iter().zip(dst.chunks_exact_mut(width)) {
        for (x, d) in dst_row.iter_mut().enumerate() {
            *d = weighted(span, precision, |i| rows[i * width + x]);
        }
    }
    Ok(dst)
}

struct IntegerSpan {
    start: usize,
    weights: Vec<i32>,
}

/// Weights as integers of `2^-precision`, with the largest precision up to 22 that keeps the largest
/// weight below 2^15.
fn integer_weights(src: usize, dst: usize) -> (Vec<IntegerSpan>, u32) {
    let spans = compute_bicubic_aa_weights(src, dst);
    let max = spans.iter().flat_map(|s| &s.weights).fold(0.0f64, |a, &b| a.max(b));
    let precision = (0..=22).rev().find(|&p| ((0.5 + max * f64::from(1u32 << p)) as i32) < 1 << 15).unwrap_or(0);
    let scale = f64::from(1u32 << precision);
    let round = |w: f64| (w * scale + if w < 0.0 { -0.5 } else { 0.5 }) as i32;
    let spans =
        spans.into_iter().map(|s| IntegerSpan { start: s.start, weights: s.weights.into_iter().map(round).collect() });
    (spans.collect(), precision)
}

fn weighted(span: &IntegerSpan, precision: u32, at: impl Fn(usize) -> u8) -> u8 {
    let half = 1i32 << precision >> 1;
    let sum = span.weights.iter().enumerate().fold(half, |sum, (j, &w)| sum + w * i32::from(at(span.start + j)));
    (sum >> precision).clamp(0, 255) as u8
}

struct WeightSpan {
    start: usize,
    weights: Vec<f64>,
}

fn bicubic_filter_keys(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((A * x - 5.0 * A) * x) + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

fn compute_bicubic_aa_weights(in_size: usize, out_size: usize) -> Vec<WeightSpan> {
    let scale = (in_size as f64) / (out_size as f64);
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };

    let mut spans = Vec::with_capacity(out_size);
    for i in 0..out_size {
        let center = ((i as f64) + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).clamp(0, in_size as isize) as usize;
        let len = xmax.saturating_sub(xmin);
        let mut weights = Vec::with_capacity(len);
        let mut total = 0.0_f64;
        for j in 0..len {
            let u = (((xmin + j) as f64) - center + 0.5) * invscale;
            let w = bicubic_filter_keys(u);
            total += w;
            weights.push(w);
        }
        if total != 0.0 {
            for w in &mut weights {
                *w /= total;
            }
        }
        spans.push(WeightSpan { start: xmin, weights });
    }
    spans
}

/// Follows `image_processing_qwen2_vl_fast.py` of transformers (`rescale_and_normalize` + temporal
/// repeat + `(grid_t, bh, bw, mh, mw, c, tp, ph, pw)` patch order).
pub fn rescale_normalize_and_patchify(
    rgb: &[u8],
    height: usize,
    width: usize,
    mean: [f32; 3],
    std: [f32; 3],
    rescale_factor: f64,
    spec: PatchSpec,
) -> Result<(Vec<f32>, [usize; 3])> {
    check_rgb(rgb, height, width)?;
    let factor = spec.patch_size * spec.merge_size;
    if factor == 0 || spec.temporal_patch_size == 0 || !height.is_multiple_of(factor) || !width.is_multiple_of(factor) {
        return Err(Error::invalid(format!("{height}x{width} is not a whole number of {factor}-pixel patch blocks")));
    }

    let grid_t = 1_usize;
    let grid_h = height / spec.patch_size;
    let grid_w = width / spec.patch_size;
    let blocks_h = grid_h / spec.merge_size;
    let blocks_w = grid_w / spec.merge_size;
    let num_patches = grid_t * grid_h * grid_w;
    let patch_area = spec.patch_size * spec.patch_size;
    let patch_dim = 3 * spec.temporal_patch_size * patch_area;

    let mean_scaled = [
        (f64::from(mean[0]) / rescale_factor) as f32,
        (f64::from(mean[1]) / rescale_factor) as f32,
        (f64::from(mean[2]) / rescale_factor) as f32,
    ];
    let std_scaled = [
        (f64::from(std[0]) / rescale_factor) as f32,
        (f64::from(std[1]) / rescale_factor) as f32,
        (f64::from(std[2]) / rescale_factor) as f32,
    ];

    let mut out = vec![0.0_f32; num_patches * patch_dim];
    let mut patch_idx = 0_usize;
    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            for mh in 0..spec.merge_size {
                let y0 = (bh * spec.merge_size + mh) * spec.patch_size;
                for mw in 0..spec.merge_size {
                    let x0 = (bw * spec.merge_size + mw) * spec.patch_size;
                    let patch = &mut out[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
                    for c in 0..3 {
                        let m = mean_scaled[c];
                        let s = std_scaled[c];
                        for tp in 0..spec.temporal_patch_size {
                            let dst_base = (c * spec.temporal_patch_size + tp) * patch_area;
                            for ph in 0..spec.patch_size {
                                let row_base = (y0 + ph) * width;
                                for pw in 0..spec.patch_size {
                                    let px = rgb[(row_base + x0 + pw) * 3 + c];
                                    patch[dst_base + ph * spec.patch_size + pw] = (f32::from(px) - m) / s;
                                }
                            }
                        }
                    }
                    patch_idx += 1;
                }
            }
        }
    }

    Ok((out, [grid_t, grid_h, grid_w]))
}

/// Runs the full DROID evaluation image path on one `180 x 320 x 3` RGB `u8` frame,
/// producing `[448, 1536]` normalized `f32` patches and grid `[1, 16, 28]`.
pub fn preprocess_droid_image_frame(
    rgb: &[u8],
    height: usize,
    width: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<(Vec<f32>, [usize; 3])> {
    check_rgb(rgb, height, width)?;
    if height.max(width) > MAX_ASPECT * height.min(width) {
        return Err(Error::invalid(format!("{height}x{width} is more than {MAX_ASPECT} times as long as wide")));
    }
    let (h1, w1) = smallest_max_size_dims(height, width, DROID_SHORTEST_EDGE);
    let r1 = cv_resize_inter_area_u8(rgb, height, width, h1, w1)?;

    let (cropped, hc, wc) = fractional_center_crop_u8(&r1, h1, w1, DROID_CROP_FRACTION)?;

    let (h2, w2) = smallest_max_size_dims(hc, wc, DROID_SHORTEST_EDGE);
    let r2 = cv_resize_inter_area_u8(&cropped, hc, wc, h2, w2)?;

    let factor = DROID_PATCH_SPEC.patch_size * DROID_PATCH_SPEC.merge_size;
    let (h3, w3) = smart_resize_dims(h2, w2, factor, DROID_MIN_PIXELS, DROID_MAX_PIXELS);
    let r3 = torch_bicubic_aa_resize_u8(&r2, h2, w2, h3, w3)?;

    rescale_normalize_and_patchify(&r3, h3, w3, mean, std, DROID_RESCALE_FACTOR, DROID_PATCH_SPEC)
}

/// Processes frames in `(T, V)` order (`[ext_{t-15}, wrist_{t-15}, ext_t, wrist_t]`)
/// into concatenated `[total_patches, 1536]` `f32` patches and per-image `image_grid_thw`.
pub fn preprocess_droid_images(
    frames_tv: &[&[u8]],
    height: usize,
    width: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<(Vec<f32>, Vec<[usize; 3]>)> {
    let mut pixel_values = Vec::new();
    let mut image_grid_thw = Vec::with_capacity(frames_tv.len());
    for frame in frames_tv {
        let (patches, grid) = preprocess_droid_image_frame(frame, height, width, mean, std)?;
        pixel_values.extend_from_slice(&patches);
        image_grid_thw.push(grid);
    }
    Ok((pixel_values, image_grid_thw))
}

/// Isaac-GR00T's `compute_eef_9d` (`droid_frame.py`).
///
/// `scipy.spatial.transform.Rotation.from_euler("XYZ", ...)` uses intrinsic XYZ
/// (`Rx(ex) * Ry(ey) * Rz(ez)`), post-multiplied by `DROID_EEF_ROTATION_CORRECT`.
#[must_use]
pub fn compute_eef_9d(cartesian_pose: &[f64; 6]) -> [f32; 9] {
    let (sx, cx) = cartesian_pose[3].sin_cos();
    let (sy, cy) = cartesian_pose[4].sin_cos();
    let (sz, cz) = cartesian_pose[5].sin_cos();

    let r00 = cy * cz;
    let r01 = -cy * sz;
    let r02 = sy;
    let r10 = cx * sz + sx * sy * cz;
    let r11 = cx * cz - sx * sy * sz;
    let r12 = -sx * cy;

    // Post-multiplying R by [[0, 0, -1], [-1, 0, 0], [0, 1, 0]] yields
    // row i = [-R[i, 1], R[i, 2], -R[i, 0]].
    [
        cartesian_pose[0] as f32,
        cartesian_pose[1] as f32,
        cartesian_pose[2] as f32,
        (-r01) as f32,
        r02 as f32,
        (-r00) as f32,
        (-r11) as f32,
        r12 as f32,
        (-r10) as f32,
    ]
}

/// Isaac-GR00T's state scaling (`normalize_values_minmax`, `state_action_processor.py`): each group in
/// `[eef_9d, gripper_position, joint_position]` order goes from its `[q01, q99]` range to `[-1, 1]`, is
/// clipped when `clip_outliers` is set, and the row is padded with zeros to `max_state_dim`.
pub fn scale_and_pad_state(
    groups: &[&[f32]],
    q01_groups: &[&[f64]],
    q99_groups: &[&[f64]],
    clip_outliers: bool,
    max_state_dim: usize,
) -> Result<Vec<f64>> {
    let total: usize = groups.iter().map(|g| g.len()).sum();
    let widths = |ranges: &[&[f64]]| ranges.iter().map(|g| g.len()).eq(groups.iter().map(|g| g.len()));
    if !widths(q01_groups) || !widths(q99_groups) || total > max_state_dim {
        return Err(Error::invalid(format!(
            "{total} state values do not match their ranges or {max_state_dim} columns"
        )));
    }
    let mut out = Vec::with_capacity(max_state_dim);
    for ((group, q01), q99) in groups.iter().zip(q01_groups).zip(q99_groups) {
        for ((&v, &lo), &hi) in group.iter().zip(*q01).zip(*q99) {
            if !v.is_finite() {
                return Err(Error::invalid("a state value is not finite"));
            }
            let span = hi - lo;
            let scaled = if span == 0.0 { 0.0 } else { 2.0 * (f64::from(v) - lo) / span - 1.0 };
            out.push(if clip_outliers { scaled.clamp(-1.0, 1.0) } else { scaled });
        }
    }
    out.resize(max_state_dim, 0.0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::FRAC_PI_2;

    #[test]
    fn test_droid_dimension_chain_and_bankers_rounding() {
        // 180 x 320 -> SmallestMaxSize(256):
        //   scale = 256 / 180 = 1.422222...
        //   h = round_ties_even(180 * scale) = 256
        //   w = round_ties_even(320 * scale) = round_ties_even(455.1111...) = 455
        assert_eq!(smallest_max_size_dims(180, 320, 256), (256, 455));

        // 256 x 455 -> FractionalCenterCrop(0.95):
        //   crop_h = trunc(256 * 0.95) = trunc(243.2) = 243, y_min = (256 - 243) / 2 = 6
        //   crop_w = trunc(455 * 0.95) = trunc(432.25) = 432, x_min = (455 - 432) / 2 = 11
        assert_eq!(fractional_center_crop_coords(256, 455, 0.95), (11, 6, 432, 243));

        // 243 x 432 -> SmallestMaxSize(256):
        //   scale = 256 / 243 = 1.0534979...
        //   h = 256, w = round_ties_even(432 * 256 / 243) = round_ties_even(455.1111...) = 455
        assert_eq!(smallest_max_size_dims(243, 432, 256), (256, 455));

        // 256 x 455 -> smart_resize(factor=32, min=65536, max=16777216):
        //   h_bar = round_ties_even(256 / 32) * 32 = 8 * 32 = 256
        //   w_bar = round_ties_even(455 / 32) * 32 = round_ties_even(14.21875) * 32 = 14 * 32 = 448
        //   256 * 448 = 114688 in [65536, 16777216]
        assert_eq!(smart_resize_dims(256, 455, 32, 65_536, 16_777_216), (256, 448));

        // py3round tie-to-even check:
        //   2 x 3 with max_size=5 -> scale = 2.5 -> 3 * 2.5 = 7.5 -> round_ties_even(7.5) = 8
        //   2 x 5 with max_size=5 -> scale = 2.5 -> 5 * 2.5 = 12.5 -> round_ties_even(12.5) = 12
        assert_eq!(smallest_max_size_dims(2, 3, 5), (5, 8));
        assert_eq!(smallest_max_size_dims(2, 5, 5), (5, 12));
    }

    #[test]
    fn test_cv_resize_inter_area_upscale_hand_computed() {
        // Input 2x2 RGB:
        //   (0,0)=[  0, 0, 255]  (0,1)=[100, 0, 255]
        //   (1,0)=[200, 0, 255]  (1,1)=[255, 0, 255]
        // Target 3x3: inv_scale = 3/2 = 1.5, scale = 2/3.
        // X and Y tabs (INTER_RESIZE_COEF_SCALE = 2048):
        //   d=0: s=floor(0)=0, f=1-1.5=-0.5<=0 -> f=0.0 -> (s0=0, s1=1, c0=2048, c1=0)
        //   d=1: s=floor(2/3)=0, f=2-1.5=0.5 -> f=0.5   -> (s0=0, s1=1, c0=1024, c1=1024)
        //   d=2: s=floor(4/3)=1 >= src_len-1 -> clamp   -> (s0=1, s1=1, c0=2048, c1=0)
        //
        // Horizontal pass H[sy][dx] on R:
        //   sy=0: [0, 102400, 204800]
        //   sy=1: [409600, 1024*200 + 1024*255 = 465920, 522240]
        //
        // Vertical pass (((b0*(S0>>4))>>16) + ((b1*(S1>>4))>>16) + 2) >> 2 on R:
        //   dy=0 (sy0=0, b0=2048, b1=0):
        //     dx=0: 0
        //     dx=1: ((2048 * 6400) >> 16) = 200 -> (200 + 2) >> 2 = 50
        //     dx=2: ((2048 * 12800) >> 16) = 400 -> (400 + 2) >> 2 = 100
        //   dy=1 (sy0=0, sy1=1, b0=1024, b1=1024):
        //     dx=0: (0 + ((1024 * 25600) >> 16) + 2) >> 2 = (0 + 400 + 2) >> 2 = 100
        //     dx=1: (((1024*6400)>>16)=100, ((1024*29120)>>16)=455) -> (100 + 455 + 2) >> 2 = 139
        //     dx=2: (((1024*12800)>>16)=200, ((1024*32640)>>16)=510) -> (200 + 510 + 2) >> 2 = 178
        //   dy=2 (sy0=1, b0=2048, b1=0):
        //     dx=0: 200
        //     dx=1: ((2048 * 29120) >> 16) = 910 -> (910 + 2) >> 2 = 228
        //     dx=2: 255
        let src: [u8; 12] = [0, 0, 255, 100, 0, 255, 200, 0, 255, 255, 0, 255];
        let out = cv_resize_inter_area_u8(&src, 2, 2, 3, 3).unwrap();
        let expected_r = [0, 50, 100, 100, 139, 178, 200, 228, 255];
        assert_eq!(out.len(), 27);
        for (idx, &r) in expected_r.iter().enumerate() {
            assert_eq!(out[idx * 3], r);
            assert_eq!(out[idx * 3 + 1], 0);
            assert_eq!(out[idx * 3 + 2], 255);
        }
    }

    #[test]
    fn test_fractional_center_crop_hand_computed() {
        // 4x5 RGB where pixel (y, x) = [y, x, 9], crop_fraction = 0.6:
        //   crop_h = trunc(4 * 0.6) = trunc(2.4) = 2, y_min = (4 - 2) / 2 = 1 -> rows 1, 2
        //   crop_w = trunc(5 * 0.6) = trunc(3.0) = 3, x_min = (5 - 3) / 2 = 1 -> cols 1, 2, 3
        let mut src = Vec::with_capacity(4 * 5 * 3);
        for y in 0_u8..4 {
            for x in 0_u8..5 {
                src.extend_from_slice(&[y, x, 9]);
            }
        }
        let (cropped, h, w) = fractional_center_crop_u8(&src, 4, 5, 0.6).unwrap();
        assert_eq!((h, w), (2, 3));
        assert_eq!(
            cropped,
            vec![
                1, 1, 9, 1, 2, 9, 1, 3, 9, // row 1
                2, 1, 9, 2, 2, 9, 2, 3, 9, // row 2
            ]
        );
    }

    #[test]
    fn test_torch_bicubic_aa_resize_hand_computed() {
        // 1x4 RGB -> 1x2 RGB (height 1 == 1 skipped; width 4 -> 2, scale = 2.0, support = 4.0, invscale = 0.5):
        //   Input R = [0, 100, 200, 255], G = [0; 4], B = [255; 4].
        //   Output i=0: center = 0.5 * 2.0 = 1.0, xmin = 0, xmax = 4.
        //     u(x) = (x - 0.5) * 0.5 -> [-0.25, +0.25, +0.75, +1.25]
        //     Keys cubic (a = -0.5):
        //       W(0.25) = (1.5*0.25 - 2.5)*0.0625 + 1 = 111/128
        //       W(0.75) = (1.5*0.75 - 2.5)*0.5625 + 1 =  29/128
        //       W(1.25) = (((-0.5*1.25 + 2.5)*1.25 - 4)*1.25) + 2 = -9/128
        //     sum = (111 + 111 + 29 - 9)/128 = 242/128
        //     R[0] = (111*0 + 111*100 + 29*200 - 9*255) / 242 = 14605 / 242 = 60.3512... -> 60
        //   Output i=1: center = 1.5 * 2.0 = 3.0, symmetric weights [-9, 29, 111, 111] / 242.
        //     R[1] = (-9*0 + 29*100 + 111*200 + 111*255) / 242 = 53405 / 242 = 220.6818... -> 221
        let src: [u8; 12] = [0, 0, 255, 100, 0, 255, 200, 0, 255, 255, 0, 255];
        let out = torch_bicubic_aa_resize_u8(&src, 1, 4, 1, 2).unwrap();
        assert_eq!(out, vec![60, 0, 255, 221, 0, 255]);
    }

    #[test]
    fn test_patchify_merge_block_order_hand_computed() {
        // 4x8 RGB with patch_size=2, merge_size=2, temporal_patch_size=2:
        //   grid_t=1, grid_h=2, grid_w=4 -> blocks_h=1, blocks_w=2 -> 8 patches of dim 3*2*2*2 = 24.
        //   Fill each 2x2 patch at raster (gy, gx) with a distinct R value:
        //     (gy=0, gx=0):   0  -> (  0 - 127.5) / 127.5 = -1.0
        //     (gy=0, gx=1):  51  -> ( 51 - 127.5) / 127.5 = -0.6
        //     (gy=0, gx=2): 102  -> (102 - 127.5) / 127.5 = -0.2
        //     (gy=0, gx=3): 153  -> (153 - 127.5) / 127.5 = +0.2
        //     (gy=1, gx=0): 204  -> (204 - 127.5) / 127.5 = +0.6
        //     (gy=1, gx=1): 255  -> (255 - 127.5) / 127.5 = +1.0
        //     (gy=1, gx=2): 127  -> (127 - 127.5) / 127.5 = -1/255
        //     (gy=1, gx=3): 128  -> (128 - 127.5) / 127.5 = +1/255
        //   G=0 (-1.0) and B=255 (+1.0) everywhere.
        //   Merge-block order (bh, bw, mh, mw) MUST yield (gy, gx) sequence:
        //     0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1), 4:(0,2), 5:(0,3), 6:(1,2), 7:(1,3)
        let r_grid: [[u8; 4]; 2] = [[0, 51, 102, 153], [204, 255, 127, 128]];
        let mut rgb = vec![0_u8; 4 * 8 * 3];
        for y in 0..4 {
            for x in 0..8 {
                let idx = (y * 8 + x) * 3;
                rgb[idx] = r_grid[y / 2][x / 2];
                rgb[idx + 1] = 0;
                rgb[idx + 2] = 255;
            }
        }
        let spec = PatchSpec { patch_size: 2, temporal_patch_size: 2, merge_size: 2 };
        let (patches, grid) =
            rescale_normalize_and_patchify(&rgb, 4, 8, DROID_IMAGE_MEAN, DROID_IMAGE_STD, DROID_RESCALE_FACTOR, spec)
                .unwrap();
        assert_eq!(grid, [1, 2, 4]);
        assert_eq!(patches.len(), 8 * 24);

        let expected_r: [f32; 8] = [-1.0, -0.6, 0.6, 1.0, -0.2, 0.2, -1.0 / 255.0, 1.0 / 255.0];
        for (p, &exp_r) in expected_r.iter().enumerate() {
            let row = &patches[p * 24..(p + 1) * 24];
            // Channel 0 (R): tp=0 is [0..4], tp=1 is [4..8] (identical temporal copy).
            for &v in &row[0..8] {
                assert!((v - exp_r).abs() < 1e-6);
            }
            // Channel 1 (G): [8..16] all -1.0; Channel 2 (B): [16..24] all +1.0.
            for &v in &row[8..16] {
                assert!((v + 1.0).abs() < 1e-6);
            }
            for &v in &row[16..24] {
                assert!((v - 1.0).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_compute_eef_9d_and_scale_and_pad_state_hand_computed() {
        // 1) Zero Euler: R = I, M = I * C = [[0,0,-1], [-1,0,0], [0,1,0]]
        //    -> rot6d = [0, 0, -1, -1, 0, 0].
        let eef0 = compute_eef_9d(&[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
        let exp0 = [1.0_f32, 2.0, 3.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0];
        for (a, b) in eef0.iter().zip(exp0.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // 2) Intrinsic XYZ [pi/2, pi/2, 0]:
        //    Rx(pi/2) = [[1,0,0],[0,0,-1],[0,1,0]], Ry(pi/2) = [[0,0,1],[0,1,0],[-1,0,0]]
        //    R = Rx * Ry = [[0,0,1],[1,0,0],[0,1,0]]
        //    M = R * C: row0=[-R01, R02, -R00]=[0,1,0], row1=[-R11, R12, -R10]=[0,0,-1]
        let eef1 = compute_eef_9d(&[0.5, -0.5, 0.25, FRAC_PI_2, FRAC_PI_2, 0.0]);
        let exp1 = [0.5_f32, -0.5, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0];
        for (a, b) in eef1.iter().zip(exp1.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // 3) State scaling, clipping, constant-dim handling, and zero-padding:
        //    Group 0 (2D): values [-2.0, 3.0], q01=[0.0, 2.0], q99=[4.0, 4.0]
        //      dim 0: 2*(-2 - 0)/4 - 1 = -2.0 -> clipped to -1.0
        //      dim 1: 2*( 3 - 2)/2 - 1 =  0.0
        //    Group 1 (1D): value [10.0], q01=[0.0], q99=[5.0]
        //      dim 2: 2*(10 - 0)/5 - 1 =  3.0 -> clipped to +1.0
        //    Group 2 (2D): values [7.0, 2.5], q01=[7.0, 2.0], q99=[7.0, 4.0]
        //      dim 3: q99 == q01 -> 0.0 (no division by zero)
        //      dim 4: 2*(2.5 - 2.0)/2.0 - 1 = -0.5
        //    Padded to max_state_dim = 8 -> dims 5..8 are 0.0.
        let g0 = [-2.0_f32, 3.0];
        let g1 = [10.0_f32];
        let g2 = [7.0_f32, 2.5];
        let q01_0 = [0.0_f64, 2.0];
        let q99_0 = [4.0_f64, 4.0];
        let q01_1 = [0.0_f64];
        let q99_1 = [5.0_f64];
        let q01_2 = [7.0_f64, 2.0];
        let q99_2 = [7.0_f64, 4.0];

        let state =
            scale_and_pad_state(&[&g0, &g1, &g2], &[&q01_0, &q01_1, &q01_2], &[&q99_0, &q99_1, &q99_2], true, 8)
                .unwrap();
        let expected = [-1.0_f64, 0.0, 1.0, 0.0, -0.5, 0.0, 0.0, 0.0];
        assert_eq!(state.len(), 8);
        for (a, b) in state.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn shrinking_sides_and_wrong_sizes_are_refused() {
        let src = vec![0u8; 4 * 6 * 3];
        for (h, w) in [(2, 3), (4, 5), (3, 8)] {
            assert!(cv_resize_inter_area_u8(&src, 4, 6, h, w).is_err(), "{h}x{w}");
        }
        assert!(cv_resize_inter_area_u8(&src, 4, 6, 4, 7).is_ok());
        assert!(cv_resize_inter_area_u8(&src, 4, 5, 8, 8).is_err());
        assert!(
            fractional_center_crop_u8(&src, 6, 6, 0.5).is_err() && fractional_center_crop_u8(&src, 4, 6, 0.0).is_err()
        );
        assert!(
            torch_bicubic_aa_resize_u8(&src, 4, 6, 0, 6).is_err()
                && torch_bicubic_aa_resize_u8(&src, 5, 6, 4, 6).is_err()
        );
        let mean = DROID_IMAGE_MEAN;
        assert!(preprocess_droid_images(&[&src], 180, 320, mean, DROID_IMAGE_STD).is_err());
        assert!(preprocess_droid_images(&[&vec![0; 480 * 640 * 3]], 480, 640, mean, DROID_IMAGE_STD).is_err());
        // a thin strip is refused before gigabytes are allocated
        let err =
            preprocess_droid_images(&[&vec![0; 8192 * 3]], 1, 8192, mean, DROID_IMAGE_STD).unwrap_err().to_string();
        assert!(err.contains("times as long as wide"), "{err}");
        assert!(
            rescale_normalize_and_patchify(&src, 4, 6, mean, DROID_IMAGE_STD, DROID_RESCALE_FACTOR, DROID_PATCH_SPEC)
                .is_err()
        );
        let range = [0.0f64; 2];
        assert!(scale_and_pad_state(&[&[1.0]], &[&range], &[&range], true, 8).is_err());
        assert!(scale_and_pad_state(&[&[1.0, 2.0]], &[&range], &[&range], true, 1).is_err());
        assert!(scale_and_pad_state(&[&[1.0, f32::NAN]], &[&range], &[&range], true, 8).is_err());
    }

    #[test]
    fn bicubic_weights_are_rounded_to_sixteen_bits_like_pytorch() {
        // 4 -> 2: largest weight 111 / 242 = 0.4587; 0.4587 * 2^16 = 30060 < 2^15, * 2^17 is not.
        let (spans, precision) = integer_weights(4, 2);
        assert_eq!(precision, 16);
        // 65536 * [111, 111, 29, -9] / 242 = [30059.9, 30059.9, 7853.5, -2437.3]
        assert_eq!(spans[0].weights, [30060, 30060, 7853, -2437]);
        let half = IntegerSpan { start: 0, weights: vec![1, 1] };
        // (255 + 0 + 1) >> 1 rounds the half up
        assert_eq!(weighted(&half, 1, |i| if i == 0 { 255 } else { 0 }), 128);
    }

    #[test]
    fn test_droid_four_frame_end_to_end_constant_image() {
        // Constant RGB [0, 128, 255] on 180x320 is preserved identically through both
        // OpenCV INTER_AREA upscales and PyTorch bicubic-aa resize:
        //   R =   0 -> (  0 - 127.5) / 127.5 = -1.0
        //   G = 128 -> (128 - 127.5) / 127.5 = +1.0 / 255.0
        //   B = 255 -> (255 - 127.5) / 127.5 = +1.0
        // 4 frames -> 4 * 448 = 1792 patches of width 1536, grid [[1, 16, 28]; 4].
        let mut frame = Vec::with_capacity(DROID_INPUT_HEIGHT * DROID_INPUT_WIDTH * 3);
        for _ in 0..(DROID_INPUT_HEIGHT * DROID_INPUT_WIDTH) {
            frame.extend_from_slice(&[0_u8, 128, 255]);
        }
        let frames: [&[u8]; 4] = [&frame, &frame, &frame, &frame];
        let (patches, grids) =
            preprocess_droid_images(&frames, DROID_INPUT_HEIGHT, DROID_INPUT_WIDTH, DROID_IMAGE_MEAN, DROID_IMAGE_STD)
                .unwrap();
        assert_eq!(grids, vec![[1, 16, 28]; 4]);
        assert_eq!(patches.len(), 1792 * 1536);

        let first = &patches[0..1536];
        for &v in &first[0..512] {
            assert!((v + 1.0).abs() < 1e-6);
        }
        for &v in &first[512..1024] {
            assert!((v - 1.0 / 255.0).abs() < 1e-6);
        }
        for &v in &first[1024..1536] {
            assert!((v - 1.0).abs() < 1e-6);
        }
    }
}
