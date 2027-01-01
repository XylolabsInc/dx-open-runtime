// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Multimodal soft-token injection, media preprocessing, and scoped encoder execution
//! shared by the VLM (`qwen3`, `qwen35`, `gemma4`) and LLM (`dense`, `lfm3`) decoders.
//!
//! Supports:
//! - Precomputed soft-token tables in `.f32`, `.bf16`, or NumPy `.npy` (`<f4`, `<f2`, `|u2`).
//! - Multi-modality splicing in one prompt (for example, image and audio placeholder spans).
//! - Per-layer additive DeepStack visual residuals (Qwen3-VL).
//! - Built-in PPM RGB image loading and RIFF PCM/IEEE-float WAV audio loading backed by
//!   `dx_pack::prepost` normalization and Mel spectrogram extraction.
//! - Scoped DX-M1 encoder graph execution that releases encoder DRAM before LLM load.

use crate::kernels::{bf16, f16};
use crate::{Error, Result};
use dx_pack::prepost::PrePostProcessor;
use dx_pack::schema::{AudioMelHint, LetterboxHint, RgbNormalizeHint, TensorLayout};
use dx_rt::{DType, Session, Submission};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// A contiguous sequence of soft-token embeddings (`[rows, width]`) plus optional
/// per-layer additive residual tables (such as Qwen3-VL DeepStack visual features).
#[derive(Clone, Debug, PartialEq)]
pub struct SoftTokens {
    pub rows: usize,
    pub width: usize,
    pub data: Vec<f32>,
    pub deepstack: Vec<(usize, Vec<f32>)>,
}

const MAX_RESAMPLED_SAMPLES: usize = 64 * 1024 * 1024;

impl SoftTokens {
    /// Construct from validated row-major FP32 embeddings `[rows, width]`.
    pub fn new(rows: usize, width: usize, data: Vec<f32>) -> Result<Self> {
        if rows == 0 || width == 0 || rows.checked_mul(width) != Some(data.len()) {
            return Err(Error::invalid(format!(
                "soft-token shape mismatch: got {} floats for {rows}x{width}",
                data.len()
            )));
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("non-finite value in soft-token embeddings"));
        }
        Ok(Self { rows, width, data, deepstack: Vec::new() })
    }

    /// Load `[rows, width]` soft tokens from `.npy`, `.bf16`, or raw little-endian `.f32`.
    pub fn load(path: &Path, width: usize) -> Result<Self> {
        let data = load_tensor_f32(path)?;
        if width == 0 || data.is_empty() || !data.len().is_multiple_of(width) {
            return Err(Error::invalid(format!(
                "{}: {} floats is not a non-empty multiple of model width {width}",
                path.display(),
                data.len()
            )));
        }
        Self::new(data.len() / width, width, data)
    }

    /// Attach a per-layer DeepStack residual table `[rows, width]` for transformer `layer`.
    pub fn with_deepstack(mut self, layer: usize, data: Vec<f32>) -> Result<Self> {
        self.attach_deepstack(layer, data)?;
        Ok(self)
    }

    /// Attach a per-layer DeepStack residual table `[rows, width]` in place.
    pub fn attach_deepstack(&mut self, layer: usize, data: Vec<f32>) -> Result<()> {
        if data.len() != self.data.len() {
            return Err(Error::invalid(format!(
                "deepstack layer {layer} has {} floats, expected {} ({}x{})",
                data.len(),
                self.data.len(),
                self.rows,
                self.width
            )));
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(format!("non-finite value in deepstack layer {layer}")));
        }
        if self.deepstack.iter().any(|&(l, _)| l == layer) {
            return Err(Error::invalid(format!("duplicate deepstack layer {layer}")));
        }
        self.deepstack.push((layer, data));
        Ok(())
    }

    /// Load a DeepStack residual file (`.f32`, `.bf16`, or `.npy`) and attach it to `layer`.
    pub fn attach_deepstack_file(&mut self, layer: usize, path: &Path) -> Result<()> {
        let data = load_tensor_f32(path)?;
        self.attach_deepstack(layer, data)
    }

    /// Embedding slice for soft-token `row`.
    #[inline]
    pub fn row(&self, row: usize) -> &[f32] {
        assert!(row < self.rows, "soft-token row {row} out of range ({})", self.rows);
        let at = row * self.width;
        &self.data[at..at + self.width]
    }

    /// Optional DeepStack residual slice for `(layer, row)`.
    #[inline]
    pub fn deepstack_row(&self, layer: usize, row: usize) -> Option<&[f32]> {
        if row >= self.rows {
            return None;
        }
        self.deepstack.iter().find(|&&(l, _)| l == layer).map(|(_, data)| {
            let at = row * self.width;
            &data[at..at + self.width]
        })
    }
}

/// Replaces every occurrence of `token_id` in a prompt with the rows of `tokens` in order.
#[derive(Clone, Debug, PartialEq)]
pub struct Splice {
    pub token_id: i64,
    pub tokens: SoftTokens,
}

/// Validated O(1) lookup plan mapping prompt positions to spliced soft-token embeddings
/// and optional per-layer DeepStack residuals.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PromptPlan {
    splices: Vec<Splice>,
    /// Per prompt position `0..prompt_len`: `Some((splice_index, row_index))` if spliced.
    slots: Vec<Option<(usize, usize)>>,
    has_deepstack: bool,
    total_spliced: usize,
}

impl PromptPlan {
    /// Empty plan: every prompt position uses standard token embeddings.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Validate `splices` against `prompt` and build an O(1) position lookup table.
    pub fn new(prompt: &[i64], splices: Vec<Splice>, width: usize) -> Result<Self> {
        if splices.is_empty() {
            return Ok(Self::empty());
        }
        let mut seen = HashSet::with_capacity(splices.len());
        for s in &splices {
            if s.tokens.width != width {
                return Err(Error::invalid(format!(
                    "splice for token {} has width {}, model width is {width}",
                    s.token_id, s.tokens.width
                )));
            }
            if !seen.insert(s.token_id) {
                return Err(Error::invalid(format!("duplicate splice token id {}", s.token_id)));
            }
        }
        let mut cursors = vec![0usize; splices.len()];
        let mut slots = vec![None; prompt.len()];
        let mut total_spliced = 0usize;
        for (pos, &tok) in prompt.iter().enumerate() {
            if let Some(si) = splices.iter().position(|s| s.token_id == tok) {
                let row = cursors[si];
                if row >= splices[si].tokens.rows {
                    return Err(Error::invalid(format!(
                        "prompt has more occurrences of splice token {} than the {} provided embeddings",
                        tok, splices[si].tokens.rows
                    )));
                }
                slots[pos] = Some((si, row));
                cursors[si] = row + 1;
                total_spliced += 1;
            }
        }
        for (si, &used) in cursors.iter().enumerate() {
            let expected = splices[si].tokens.rows;
            if used != expected {
                return Err(Error::invalid(format!(
                    "prompt has {used} occurrences of splice token {}, expected {expected}",
                    splices[si].token_id
                )));
            }
        }
        let has_deepstack = splices.iter().any(|s| !s.tokens.deepstack.is_empty());
        Ok(Self { splices, slots, has_deepstack, total_spliced })
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_spliced == 0
    }

    #[inline]
    pub fn total_spliced(&self) -> usize {
        self.total_spliced
    }

    #[inline]
    pub fn has_deepstack(&self) -> bool {
        self.has_deepstack
    }

    /// Whether prompt position `pos` has any attached DeepStack layer residual.
    #[inline]
    pub fn has_deepstack_at(&self, pos: usize) -> bool {
        if !self.has_deepstack {
            return false;
        }
        self.slots.get(pos).and_then(|s| *s).is_some_and(|(si, _)| !self.splices[si].tokens.deepstack.is_empty())
    }

    /// Soft-token embedding replacing the token at prompt position `pos`, if any.
    #[inline]
    pub fn embed(&self, pos: usize) -> Option<&[f32]> {
        let (si, row) = (*self.slots.get(pos)?)?;
        Some(self.splices[si].tokens.row(row))
    }

    /// Optional DeepStack residual added to hidden state after transformer `layer` at `pos`.
    #[inline]
    pub fn deepstack(&self, pos: usize, layer: usize) -> Option<&[f32]> {
        if !self.has_deepstack {
            return None;
        }
        let (si, row) = (*self.slots.get(pos)?)?;
        self.splices[si].tokens.deepstack_row(layer, row)
    }
}

/// Model-family vision preprocessing preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionPreset {
    Qwen3Vl,
    Lfm3Vl,
    Lfm25Vl,
    Gemma4,
    Siglip,
}

impl VisionPreset {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "qwen3-vl" | "qwen3_vl" | "qwen3vl" => Ok(Self::Qwen3Vl),
            "lfm3-vl" | "lfm3_vl" | "lfm3vl" => Ok(Self::Lfm3Vl),
            "lfm25-vl" | "lfm2.5-vl" | "lfm25_vl" => Ok(Self::Lfm25Vl),
            "gemma4" | "gemma-4" => Ok(Self::Gemma4),
            "siglip" => Ok(Self::Siglip),
            _ => Err(Error::invalid(format!(
                "unknown vision preset {name} (expected qwen3-vl, lfm3-vl, lfm25-vl, gemma4, or siglip)"
            ))),
        }
    }

    pub fn rgb_hint(self) -> RgbNormalizeHint {
        let side = match self {
            Self::Qwen3Vl => 448,
            Self::Lfm3Vl | Self::Lfm25Vl | Self::Gemma4 | Self::Siglip => 384,
        };
        RgbNormalizeHint {
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            scale: 1.0 / 255.0,
            bgr: false,
            output_layout: TensorLayout::Nchw,
            nhwc_stride_bytes: None,
            letterbox: Some(LetterboxHint { target_width: side, target_height: side, pad_value: 0, stride_align: 16 }),
        }
    }

    /// Default transformer layer indices receiving auxiliary outputs `1..` (DeepStack).
    pub fn deepstack_layers(self) -> &'static [usize] {
        match self {
            Self::Qwen3Vl => &[0, 1, 2],
            Self::Lfm3Vl | Self::Lfm25Vl | Self::Gemma4 | Self::Siglip => &[],
        }
    }

    /// Default placeholder token ID for this family when `--image-token` is omitted.
    pub fn default_token_id(self) -> Option<i64> {
        match self {
            Self::Qwen3Vl => Some(151_655),
            Self::Lfm3Vl | Self::Lfm25Vl | Self::Gemma4 | Self::Siglip => None,
        }
    }
}

/// Model-family audio preprocessing preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioPreset {
    Qwen3Asr,
    Whisper,
    Gemma4,
}

impl AudioPreset {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "qwen3-asr" | "qwen3_asr" | "qwen3asr" => Ok(Self::Qwen3Asr),
            "whisper" => Ok(Self::Whisper),
            "gemma4" | "gemma-4" => Ok(Self::Gemma4),
            _ => Err(Error::invalid(format!("unknown audio preset {name} (expected qwen3-asr, whisper, or gemma4)"))),
        }
    }

    pub fn mel_hint(self) -> AudioMelHint {
        match self {
            Self::Qwen3Asr => AudioMelHint {
                sample_rate: 16_000,
                n_fft: 400,
                hop_length: 160,
                win_length: 400,
                n_mels: 128,
                f_min: 0.0,
                f_max: 8_000.0,
                log_floor: 1e-10,
                center: true,
            },
            Self::Whisper => AudioMelHint {
                sample_rate: 16_000,
                n_fft: 400,
                hop_length: 160,
                win_length: 400,
                n_mels: 80,
                f_min: 0.0,
                f_max: 8_000.0,
                log_floor: 1e-10,
                center: true,
            },
            Self::Gemma4 => AudioMelHint {
                sample_rate: 16_000,
                n_fft: 512,
                hop_length: 160,
                win_length: 400,
                n_mels: 128,
                f_min: 0.0,
                f_max: 8_000.0,
                log_floor: 1e-10,
                center: true,
            },
        }
    }

    /// Default placeholder token ID for this family when `--audio-token` is omitted.
    pub fn default_token_id(self) -> Option<i64> {
        match self {
            Self::Qwen3Asr => Some(151_676),
            Self::Whisper | Self::Gemma4 => None,
        }
    }
}

/// Packed RGB8 image `[height, width, 3]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl RgbImage {
    /// Parse a binary PPM (`P6`) image file.
    pub fn from_ppm(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
        Self::parse_ppm(&bytes)
    }

    pub fn parse_ppm(bytes: &[u8]) -> Result<Self> {
        let mut cursor = 0usize;
        let next_token = |pos: &mut usize| -> Result<&str> {
            while *pos < bytes.len() {
                let b = bytes[*pos];
                if b == b'#' {
                    while *pos < bytes.len() && bytes[*pos] != b'\n' {
                        *pos += 1;
                    }
                } else if b.is_ascii_whitespace() {
                    *pos += 1;
                } else {
                    break;
                }
            }
            let start = *pos;
            while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
                *pos += 1;
            }
            if *pos == start {
                return Err(Error::invalid("truncated PPM header"));
            }
            std::str::from_utf8(&bytes[start..*pos]).map_err(|_| Error::invalid("invalid UTF-8 in PPM header"))
        };
        let magic = next_token(&mut cursor)?;
        if magic != "P6" {
            return Err(Error::invalid(format!("unsupported PPM magic {magic} (expected P6)")));
        }
        let width: u32 = next_token(&mut cursor)?.parse().map_err(|_| Error::invalid("invalid PPM width"))?;
        let height: u32 = next_token(&mut cursor)?.parse().map_err(|_| Error::invalid("invalid PPM height"))?;
        let maxval: u32 = next_token(&mut cursor)?.parse().map_err(|_| Error::invalid("invalid PPM maxval"))?;
        if width == 0 || height == 0 || maxval != 255 {
            return Err(Error::invalid("PPM requires positive dimensions and maxval 255"));
        }
        // PPM specifies a single whitespace byte between maxval and pixel data.
        if cursor >= bytes.len() || !bytes[cursor].is_ascii_whitespace() {
            return Err(Error::invalid("missing separator byte after PPM header"));
        }
        cursor += 1;
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::invalid("PPM image dimensions overflow"))?;
        let end = cursor.checked_add(expected).ok_or_else(|| Error::invalid("PPM image dimensions overflow"))?;
        let rgb = bytes.get(cursor..end).ok_or_else(|| Error::invalid("truncated PPM pixel payload"))?;
        Ok(Self { width, height, rgb: rgb.to_vec() })
    }
}

/// Mono FP32 audio waveform in `[-1, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioWaveform {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

impl AudioWaveform {
    /// Load a RIFF/WAVE file (16-bit signed PCM or 32-bit IEEE float; multi-channel is averaged to mono).
    pub fn from_wav(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
        Self::parse_wav(&bytes)
    }

    pub fn parse_wav(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(Error::invalid("not a RIFF/WAVE file"));
        }
        let mut cursor = 12usize;
        let mut fmt: Option<(u16, u16, u32, u16)> = None;
        let mut data: Option<&[u8]> = None;
        while cursor + 8 <= bytes.len() {
            let id = &bytes[cursor..cursor + 4];
            let size = u32::from_le_bytes([bytes[cursor + 4], bytes[cursor + 5], bytes[cursor + 6], bytes[cursor + 7]])
                as usize;
            cursor += 8;
            let end = cursor.checked_add(size).ok_or_else(|| Error::invalid("WAV chunk size overflow"))?;
            let chunk = bytes.get(cursor..end).ok_or_else(|| Error::invalid("truncated WAV chunk"))?;
            match id {
                b"fmt " if chunk.len() >= 16 => {
                    let format = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let channels = u16::from_le_bytes([chunk[2], chunk[3]]);
                    let sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    let bits = u16::from_le_bytes([chunk[14], chunk[15]]);
                    fmt = Some((format, channels, sample_rate, bits));
                }
                b"data" => data = Some(chunk),
                _ => {}
            }
            cursor = end.checked_add(size & 1).ok_or_else(|| Error::invalid("WAV chunk offset overflow"))?;
        }
        let (format, channels, sample_rate, bits) = fmt.ok_or_else(|| Error::invalid("WAV missing fmt chunk"))?;
        let raw = data.ok_or_else(|| Error::invalid("WAV missing data chunk"))?;
        if channels == 0 || sample_rate == 0 {
            return Err(Error::invalid("invalid WAV channels or sample rate"));
        }
        let ch = channels as usize;
        let samples: Vec<f32> = match (format, bits) {
            (1, 16) => {
                let frame_bytes = ch.checked_mul(2).ok_or_else(|| Error::invalid("WAV frame size overflow"))?;
                if !raw.len().is_multiple_of(frame_bytes) {
                    return Err(Error::invalid("misaligned 16-bit PCM WAV data"));
                }
                let inv = 1.0 / (f32::from(channels) * 32768.0);
                raw.chunks_exact(frame_bytes)
                    .map(|frame| {
                        let sum: f32 = frame.as_chunks::<2>().0.iter().map(|&c| f32::from(i16::from_le_bytes(c))).sum();
                        sum * inv
                    })
                    .collect()
            }
            (3, 32) => {
                let frame_bytes = ch.checked_mul(4).ok_or_else(|| Error::invalid("WAV frame size overflow"))?;
                if !raw.len().is_multiple_of(frame_bytes) {
                    return Err(Error::invalid("misaligned 32-bit float WAV data"));
                }
                let inv = 1.0 / f32::from(channels);
                let out: Vec<f32> = raw
                    .chunks_exact(frame_bytes)
                    .map(|frame| {
                        let sum: f32 = frame.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).sum();
                        sum * inv
                    })
                    .collect();
                if out.iter().any(|v| !v.is_finite()) {
                    return Err(Error::invalid("non-finite sample in 32-bit float WAV data"));
                }
                out
            }
            _ => {
                return Err(Error::invalid(format!(
                    "unsupported WAV encoding format={format} bits={bits} (supported: 16-bit PCM, 32-bit IEEE float)"
                )));
            }
        };
        Ok(Self { sample_rate, samples })
    }

    /// Checked linear resampling to `target_rate` Hz with bounded output allocation.
    pub fn try_resample_linear(&self, target_rate: u32) -> Result<Self> {
        if self.sample_rate == 0 || target_rate == 0 {
            return Err(Error::invalid("audio resample requires non-zero source and target sample rates"));
        }
        if self.sample_rate == target_rate || self.samples.is_empty() {
            return Ok(self.clone());
        }
        let ratio = self.sample_rate as f64 / target_rate as f64;
        let out_f = (self.samples.len() as f64 / ratio).round();
        if !out_f.is_finite() || out_f < 0.0 || out_f > MAX_RESAMPLED_SAMPLES as f64 {
            return Err(Error::invalid(format!(
                "resampled audio length exceeds limit ({MAX_RESAMPLED_SAMPLES} samples)"
            )));
        }
        let out_len = (out_f as usize).max(1);
        let last = self.samples.len() - 1;
        let mut out = Vec::new();
        out.try_reserve_exact(out_len).map_err(|_| Error::invalid("failed to allocate resampled audio buffer"))?;
        for i in 0..out_len {
            let pos = i as f64 * ratio;
            let idx = (pos.floor() as usize).min(last);
            let next = (idx + 1).min(last);
            let frac = (pos - idx as f64) as f32;
            out.push(self.samples[idx] + (self.samples[next] - self.samples[idx]) * frac);
        }
        Ok(Self { sample_rate: target_rate, samples: out })
    }

    /// Linearly resample to `target_rate` Hz (no-op clone when rates match, are zero, or overflow).
    pub fn resample_linear(&self, target_rate: u32) -> Self {
        self.try_resample_linear(target_rate).unwrap_or_else(|_| self.clone())
    }
}

/// Preprocess an RGB image into a normalized FP32 tensor using `dx-pack`'s letterbox and
/// channel-normalization pipeline.
pub fn preprocess_image(image: &RgbImage, hint: &RgbNormalizeHint) -> Result<Vec<f32>> {
    if let Some(lb) = &hint.letterbox {
        let (resized, _) = PrePostProcessor::letterbox_rgb(&image.rgb, image.width, image.height, lb)
            .map_err(|e| Error::invalid(e.to_string()))?;
        PrePostProcessor::rgb_normalize(&resized, lb.target_width, lb.target_height, hint)
            .map_err(|e| Error::invalid(e.to_string()))
    } else {
        PrePostProcessor::rgb_normalize(&image.rgb, image.width, image.height, hint)
            .map_err(|e| Error::invalid(e.to_string()))
    }
}

/// Arrange raw `u8` RGB pixels into the target tensor layout (`NCHW` or `NHWC`) as unnormalized
/// `[0.0, 255.0]` FP32 values without applying host mean/std/scale arithmetic (for Step-A NPU
/// graphs that fuse image normalization on-device).
pub fn raw_image_f32(rgb: &[u8], width: u32, height: u32, hint: &RgbNormalizeHint) -> Result<Vec<f32>> {
    if width == 0 || height == 0 {
        return Err(Error::invalid("RGB buffer length does not match width * height * 3"));
    }
    let pixels =
        (width as usize).checked_mul(height as usize).ok_or_else(|| Error::invalid("RGB dimensions overflow"))?;
    let total = pixels.checked_mul(3).ok_or_else(|| Error::invalid("RGB buffer size overflow"))?;
    if rgb.len() != total {
        return Err(Error::invalid("RGB buffer length does not match width * height * 3"));
    }
    let ch_map = if hint.bgr { [2usize, 1, 0] } else { [0, 1, 2] };
    match hint.output_layout {
        TensorLayout::Nchw => {
            let mut out = vec![0.0f32; total];
            let (c0, rest) = out.split_at_mut(pixels);
            let (c1, c2) = rest.split_at_mut(pixels);
            for (p, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
                c0[p] = f32::from(px[ch_map[0]]);
                c1[p] = f32::from(px[ch_map[1]]);
                c2[p] = f32::from(px[ch_map[2]]);
            }
            Ok(out)
        }
        TensorLayout::Nhwc => {
            let row_elems =
                (width as usize).checked_mul(3).ok_or_else(|| Error::invalid("RGB row width overflow"))?;
            let min_stride_bytes =
                row_elems.checked_mul(4).ok_or_else(|| Error::invalid("RGB row byte stride overflow"))?;
            let row_stride = match hint.nhwc_stride_bytes {
                Some(b) if (b as usize) >= min_stride_bytes && b.is_multiple_of(4) => (b as usize) / 4,
                _ => row_elems,
            };
            let out_elems = (height as usize)
                .checked_mul(row_stride)
                .ok_or_else(|| Error::invalid("NHWC output tensor size overflow"))?;
            let mut out = vec![0.0f32; out_elems];
            for y in 0..height as usize {
                let src = &rgb[y * row_elems..(y + 1) * row_elems];
                let dst = &mut out[y * row_stride..y * row_stride + row_elems];
                for (px, d) in src.as_chunks::<3>().0.iter().zip(dst.as_chunks_mut::<3>().0.iter_mut()) {
                    d[0] = f32::from(px[ch_map[0]]);
                    d[1] = f32::from(px[ch_map[1]]);
                    d[2] = f32::from(px[ch_map[2]]);
                }
            }
            Ok(out)
        }
    }
}

/// Preprocess an audio waveform into a log-Mel spectrogram `[n_frames, n_mels]` using
/// `dx-pack`'s Mel pipeline (resampling if the WAV rate differs from `hint.sample_rate`).
pub fn preprocess_audio(wav: &AudioWaveform, hint: &AudioMelHint) -> Result<Vec<f32>> {
    if wav.sample_rate == 0 || hint.sample_rate == 0 {
        return Err(Error::invalid("audio preprocessing requires non-zero sample rates"));
    }
    let aligned = if wav.sample_rate == hint.sample_rate {
        std::borrow::Cow::Borrowed(wav)
    } else {
        std::borrow::Cow::Owned(wav.try_resample_linear(hint.sample_rate)?)
    };
    PrePostProcessor::audio_mel_spectrogram(&aligned.samples, hint).map_err(|e| Error::invalid(e.to_string()))
}

/// Convert raw FP32 encoder graph outputs (`outputs[0]` = base embeddings, `outputs[1..]` =
/// optional DeepStack visual residuals) into [`SoftTokens`].
pub fn outputs_to_soft_tokens(outputs: Vec<Vec<f32>>, width: usize, deepstack_layers: &[usize]) -> Result<SoftTokens> {
    let mut iter = outputs.into_iter();
    let base = iter.next().ok_or_else(|| Error::invalid("encoder produced no outputs"))?;
    if width == 0 || base.is_empty() || !base.len().is_multiple_of(width) {
        return Err(Error::invalid(format!(
            "encoder output length {} is not a non-empty multiple of model width {width}",
            base.len()
        )));
    }
    let mut soft = SoftTokens::new(base.len() / width, width, base)?;
    for (idx, extra) in iter.enumerate() {
        if let Some(&layer) = deepstack_layers.get(idx) {
            soft.attach_deepstack(layer, extra)?;
        }
    }
    Ok(soft)
}

fn read_io_hints(graph: &Path) -> Option<dx_pack::schema::IoHints> {
    let mut container = dxnn::Container::open(graph).ok()?;
    dx_pack::xylo_ext::read_xylo_ext(&mut container).ok().flatten().and_then(|ext| ext.io_hints)
}

/// Run a standalone DX-M1 vision encoder `.dxnn` on an image (`.ppm` or pre-normalized
/// `.f32`/`.npy` tensor) in a scoped session, returning soft tokens (+ DeepStack outputs
/// when present) and releasing device DRAM before the LLM session opens.
pub fn encode_vision_graph(
    graph: &Path,
    image: &Path,
    width: usize,
    preset: VisionPreset,
    submission: Submission,
    spin_us: u32,
) -> Result<SoftTokens> {
    encode_vision_graph_with_step_a(graph, image, width, preset, false, submission, spin_us)
}

/// Like [`encode_vision_graph`], with opt-in `npu_step_a` mode (`--npu-vision-step-a`, off by
/// default). When `npu_step_a` is `true`, host RGB mean/std/scale normalization is skipped: `.ppm`
/// inputs are passed directly as raw `u8` bytes (for `DType::U8` NPU graphs) or unnormalized
/// `[0, 255]` FP32 values (for `DType::F32` Step-A graphs that fuse image normalization on-device).
pub fn encode_vision_graph_with_step_a(
    graph: &Path,
    image: &Path,
    width: usize,
    preset: VisionPreset,
    npu_step_a: bool,
    submission: Submission,
    spin_us: u32,
) -> Result<SoftTokens> {
    let model = dx_rt::inspect(graph)?;
    if model.inputs.len() != 1 {
        return Err(Error::invalid(format!("vision encoder {} must take one input", graph.display())));
    }
    let dtype = model.inputs[0].dtype;
    if !npu_step_a && dtype != DType::F32 {
        return Err(Error::invalid(format!("vision encoder {} must take one FP32 input", graph.display())));
    }
    if npu_step_a && !matches!(dtype, DType::F32 | DType::U8) {
        return Err(Error::invalid(format!(
            "Step-A vision encoder {} must take one FP32 or UINT8 input",
            graph.display()
        )));
    }
    let hint = read_io_hints(graph).and_then(|io| io.rgb_normalize).unwrap_or_else(|| preset.rgb_hint());
    if npu_step_a && dtype == DType::U8 {
        if !is_ppm_path(image) {
            return Err(Error::invalid(format!(
                "UINT8 Step-A vision encoder {} requires a .ppm RGB image input",
                graph.display()
            )));
        }
        let rgb = RgbImage::from_ppm(image)?;
        let raw = if let Some(lb) = &hint.letterbox {
            PrePostProcessor::letterbox_rgb(&rgb.rgb, rgb.width, rgb.height, lb)
                .map_err(|e| Error::invalid(e.to_string()))?
                .0
        } else {
            rgb.rgb
        };
        let expected = model.inputs[0].logical_bytes();
        if raw.len() != expected {
            return Err(Error::invalid(format!(
                "vision input has {} bytes, encoder {} expects {expected}",
                raw.len(),
                graph.display()
            )));
        }
        let outputs = run_single_graph_raw(graph, &raw, submission, spin_us)?;
        return outputs_to_soft_tokens(outputs, width, preset.deepstack_layers());
    }
    let input = if is_ppm_path(image) {
        let rgb = RgbImage::from_ppm(image)?;
        if npu_step_a {
            if let Some(lb) = &hint.letterbox {
                let (resized, _) = PrePostProcessor::letterbox_rgb(&rgb.rgb, rgb.width, rgb.height, lb)
                    .map_err(|e| Error::invalid(e.to_string()))?;
                raw_image_f32(&resized, lb.target_width, lb.target_height, &hint)?
            } else {
                raw_image_f32(&rgb.rgb, rgb.width, rgb.height, &hint)?
            }
        } else {
            preprocess_image(&rgb, &hint)?
        }
    } else {
        load_tensor_f32(image)?
    };
    let expected = model.inputs[0].elements();
    if input.len() != expected {
        return Err(Error::invalid(format!(
            "vision input has {} floats, encoder {} expects {expected}",
            input.len(),
            graph.display()
        )));
    }
    let outputs = run_single_graph_f32(graph, &input, submission, spin_us)?;
    outputs_to_soft_tokens(outputs, width, preset.deepstack_layers())
}

/// Run a standalone DX-M1 audio encoder `.dxnn` on a `.wav` file (or precomputed Mel `.f32`/`.npy`)
/// in a scoped session, returning soft tokens and releasing device DRAM before the LLM loads.
pub fn encode_audio_graph(
    graph: &Path,
    audio: &Path,
    width: usize,
    preset: AudioPreset,
    submission: Submission,
    spin_us: u32,
) -> Result<SoftTokens> {
    let model = dx_rt::inspect(graph)?;
    if model.inputs.len() != 1 || model.inputs[0].dtype != DType::F32 {
        return Err(Error::invalid(format!("audio encoder {} must take one FP32 input", graph.display())));
    }
    let hint = read_io_hints(graph).and_then(|io| io.audio_mel).unwrap_or_else(|| preset.mel_hint());
    let mut input = if is_wav_path(audio) {
        let wav = AudioWaveform::from_wav(audio)?;
        preprocess_audio(&wav, &hint)?
    } else {
        load_tensor_f32(audio)?
    };
    let expected = model.inputs[0].elements();
    if input.len() < expected {
        if !hint.log_floor.is_finite() || hint.log_floor <= 0.0 {
            return Err(Error::invalid("audio encoder log_floor must be finite and positive"));
        }
        input.resize(expected, hint.log_floor.ln());
    } else if input.len() > expected {
        input.truncate(expected);
    }
    let outputs = run_single_graph_f32(graph, &input, submission, spin_us)?;
    outputs_to_soft_tokens(outputs, width, &[])
}

fn run_single_graph_f32(graph: &Path, input: &[f32], submission: Submission, spin_us: u32) -> Result<Vec<Vec<f32>>> {
    run_single_graph_raw(graph, bytemuck::cast_slice(input), submission, spin_us)
}

fn run_single_graph_raw(graph: &Path, input: &[u8], submission: Submission, spin_us: u32) -> Result<Vec<Vec<f32>>> {
    crate::check_graphs([graph])?;
    let mut session = Session::new(&[graph], submission, spin_us)?;
    let model = session.model(0)?;
    if model.outputs.is_empty() || model.outputs.iter().any(|o| o.dtype != DType::F32) {
        return Err(Error::invalid(format!("encoder {} must produce FP32 outputs", graph.display())));
    }
    let mut outputs: Vec<Vec<f32>> = model.outputs.iter().map(|o| vec![0.0f32; o.elements()]).collect();
    let mut out_bytes: Vec<&mut [u8]> =
        outputs.iter_mut().map(|v| bytemuck::cast_slice_mut(v.as_mut_slice())).collect();
    session.run(0, &[input], &mut out_bytes)?;
    Ok(outputs)
}

fn is_ppm_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("ppm"))
}

fn is_wav_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("wav"))
}

/// Load a tensor file as FP32 values: `.npy` (NumPy v1/v2/v3 `<f4`, `<f2`, `|u2`/`<u2` bf16),
/// `.bf16` (raw LE bfloat16), or raw LE `.f32`.
pub fn load_tensor_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("npy") || bytes.starts_with(b"\x93NUMPY") {
        return parse_npy_f32(&bytes);
    }
    if ext.eq_ignore_ascii_case("bf16") {
        if !bytes.len().is_multiple_of(2) {
            return Err(Error::invalid(format!("odd byte count in BF16 file {}", path.display())));
        }
        return Ok(bytes.as_chunks::<2>().0.iter().map(|&c| bf16(u16::from_le_bytes(c))).collect());
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::invalid(format!("byte count not divisible by 4 in FP32 file {}", path.display())));
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
}

/// Minimal NumPy `.npy` v1/v2/v3 parser for C-contiguous `<f4`, `<f2`, or `<u2` (bfloat16) arrays.
pub fn parse_npy_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(Error::invalid("invalid .npy magic"));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(Error::invalid("truncated .npy v2 header"));
            }
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12usize)
        }
        _ => return Err(Error::invalid(format!("unsupported .npy version {major}"))),
    };
    let data_start = hdr_start.checked_add(hdr_len).ok_or_else(|| Error::invalid(".npy header overflow"))?;
    let hdr_bytes = bytes.get(hdr_start..data_start).ok_or_else(|| Error::invalid("truncated .npy header"))?;
    let hdr = std::str::from_utf8(hdr_bytes).map_err(|_| Error::invalid("non-UTF-8 .npy header"))?;
    if hdr.contains("'fortran_order': True") || hdr.contains("\"fortran_order\": True") {
        return Err(Error::invalid("Fortran-ordered .npy arrays are unsupported"));
    }
    let payload = &bytes[data_start..];
    if hdr.contains("'<f4'") || hdr.contains("\"<f4\"") || hdr.contains("'f4'") {
        if !payload.len().is_multiple_of(4) {
            return Err(Error::invalid("truncated <f4 .npy payload"));
        }
        Ok(payload.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
    } else if hdr.contains("'<f2'") || hdr.contains("\"<f2\"") || hdr.contains("'f2'") {
        if !payload.len().is_multiple_of(2) {
            return Err(Error::invalid("truncated <f2 .npy payload"));
        }
        Ok(payload.as_chunks::<2>().0.iter().map(|&c| f16(u16::from_le_bytes(c))).collect())
    } else if hdr.contains("'<u2'") || hdr.contains("\"<u2\"") || hdr.contains("'|u2'") {
        if !payload.len().is_multiple_of(2) {
            return Err(Error::invalid("truncated <u2 .npy payload"));
        }
        Ok(payload.as_chunks::<2>().0.iter().map(|&c| bf16(u16::from_le_bytes(c))).collect())
    } else {
        Err(Error::invalid(format!("unsupported .npy dtype in header: {}", hdr.trim())))
    }
}

/// CLI-specified precomputed embedding splice (`--splice ID:FILE` or `--embeds FILE --splice-token ID`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbedSpec {
    pub token_id: Option<i64>,
    pub path: PathBuf,
    pub deepstack: Vec<(usize, PathBuf)>,
}

/// CLI-specified vision encoder job (`--vision-graph FILE --image FILE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionSpec {
    pub graph: PathBuf,
    pub image: PathBuf,
    pub token_id: Option<i64>,
    pub preset: VisionPreset,
    /// Opt-in Step-A mode (`--npu-vision-step-a`, default `false`): skip host image normalization.
    pub npu_step_a: bool,
}

/// CLI-specified audio encoder job (`--audio-graph FILE --audio FILE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioSpec {
    pub graph: PathBuf,
    pub audio: PathBuf,
    pub token_id: Option<i64>,
    pub preset: AudioPreset,
}

/// Collected multimodal CLI inputs resolved before opening the LLM decoder session.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MediaInputs {
    pub embeds: Vec<EmbedSpec>,
    pub vision: Option<VisionSpec>,
    pub audio: Option<AudioSpec>,
}

/// Parse `ID:PATH` for `--splice` (splits on the first `:`).
pub fn parse_splice_arg(value: &str) -> Result<(i64, PathBuf)> {
    let (id, path) =
        value.split_once(':').ok_or_else(|| Error::invalid(format!("--splice expects TOKEN_ID:PATH, got {value}")))?;
    let token_id: i64 = id.parse().map_err(|_| Error::invalid(format!("invalid splice token id in {value}")))?;
    if path.is_empty() {
        return Err(Error::invalid(format!("missing file path in --splice {value}")));
    }
    Ok((token_id, PathBuf::from(path)))
}

/// Parse `LAYER:PATH` for `--deepstack` (splits on the first `:`).
pub fn parse_deepstack_arg(value: &str) -> Result<(usize, PathBuf)> {
    let (layer, path) =
        value.split_once(':').ok_or_else(|| Error::invalid(format!("--deepstack expects LAYER:PATH, got {value}")))?;
    let layer: usize = layer.parse().map_err(|_| Error::invalid(format!("invalid layer index in {value}")))?;
    if path.is_empty() {
        return Err(Error::invalid(format!("missing file path in --deepstack {value}")));
    }
    Ok((layer, PathBuf::from(path)))
}

impl MediaInputs {
    pub fn is_empty(&self) -> bool {
        self.embeds.is_empty() && self.vision.is_none() && self.audio.is_none()
    }

    /// Load precomputed embeddings and run any scoped vision/audio DX-M1 encoder graphs,
    /// returning validated [`Splice`] entries ready for [`PromptPlan::new`].
    pub fn resolve(&self, width: usize, submission: Submission, spin_us: u32) -> Result<Vec<Splice>> {
        let mut out = Vec::new();
        for spec in &self.embeds {
            let token_id = spec
                .token_id
                .ok_or_else(|| Error::invalid("--embeds requires --splice-token ID (or use --splice ID:FILE)"))?;
            let mut tokens = SoftTokens::load(&spec.path, width)?;
            for (layer, path) in &spec.deepstack {
                tokens.attach_deepstack_file(*layer, path)?;
            }
            out.push(Splice { token_id, tokens });
        }
        if let Some(v) = &self.vision {
            let token_id = v
                .token_id
                .or_else(|| v.preset.default_token_id())
                .ok_or_else(|| Error::invalid("--vision-graph requires --image-token ID for this vision preset"))?;
            let tokens =
                encode_vision_graph_with_step_a(&v.graph, &v.image, width, v.preset, v.npu_step_a, submission, spin_us)?;
            out.push(Splice { token_id, tokens });
        }
        if let Some(a) = &self.audio {
            let token_id = a
                .token_id
                .or_else(|| a.preset.default_token_id())
                .ok_or_else(|| Error::invalid("--audio-graph requires --audio-token ID for this audio preset"))?;
            let tokens = encode_audio_graph(&a.graph, &a.audio, width, a.preset, submission, spin_us)?;
            out.push(Splice { token_id, tokens });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_npy(descr: &str, shape: &str, payload: &[u8]) -> Vec<u8> {
        let mut hdr = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        let pad = (16 - ((10 + hdr.len() + 1) % 16)) % 16;
        hdr.extend(std::iter::repeat_n(' ', pad));
        hdr.push('\n');
        let mut out = Vec::with_capacity(10 + hdr.len() + payload.len());
        out.extend_from_slice(b"\x93NUMPY");
        out.push(1);
        out.push(0);
        out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn prompt_plan_maps_multiple_modalities_and_deepstack() {
        let img = SoftTokens::new(2, 4, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .unwrap()
            .with_deepstack(0, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
            .unwrap()
            .with_deepstack(2, vec![1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8])
            .unwrap();
        let aud = SoftTokens::new(1, 4, vec![-1.0, -2.0, -3.0, -4.0]).unwrap();
        let prompt = [10, 151_655, 151_655, 20, 151_676, 30];
        let plan = PromptPlan::new(
            &prompt,
            vec![Splice { token_id: 151_655, tokens: img }, Splice { token_id: 151_676, tokens: aud }],
            4,
        )
        .unwrap();
        assert_eq!(plan.total_spliced(), 3);
        assert!(plan.has_deepstack());
        assert_eq!(plan.embed(0), None);
        assert_eq!(plan.embed(1), Some(&[1.0, 2.0, 3.0, 4.0][..]));
        assert_eq!(plan.embed(2), Some(&[5.0, 6.0, 7.0, 8.0][..]));
        assert_eq!(plan.embed(4), Some(&[-1.0, -2.0, -3.0, -4.0][..]));
        assert_eq!(plan.deepstack(1, 0), Some(&[0.1, 0.2, 0.3, 0.4][..]));
        assert_eq!(plan.deepstack(1, 1), None);
        assert_eq!(plan.deepstack(2, 2), Some(&[1.5, 1.6, 1.7, 1.8][..]));
        assert_eq!(plan.deepstack(4, 0), None);
    }

    #[test]
    fn prompt_plan_rejects_mismatched_counts_and_duplicates() {
        let tok = SoftTokens::new(2, 4, vec![1.0; 8]).unwrap();
        assert!(PromptPlan::new(&[10, 99, 20], vec![Splice { token_id: 99, tokens: tok.clone() }], 4).is_err());
        assert!(
            PromptPlan::new(
                &[99, 99],
                vec![Splice { token_id: 99, tokens: tok.clone() }, Splice { token_id: 99, tokens: tok }],
                4,
            )
            .is_err()
        );
    }

    #[test]
    fn ppm_wav_and_npy_parsers_round_trip() {
        let mut ppm = b"P6\n# test comment\n2 2\n255\n".to_vec();
        ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128]);
        let img = RgbImage::parse_ppm(&ppm).unwrap();
        assert_eq!((img.width, img.height, img.rgb.len()), (2, 2, 12));
        let norm = preprocess_image(&img, &VisionPreset::Qwen3Vl.rgb_hint()).unwrap();
        assert_eq!(norm.len(), 3 * 448 * 448);
        assert!(norm.iter().all(|v| v.is_finite()));

        // Minimal 16-bit stereo 8 kHz WAV resampled to 16 kHz and converted to Mel spectrogram.
        let mut wav = Vec::new();
        let samples_i16: Vec<i16> = (0..1600).map(|i| ((i as f32 * 0.1).sin() * 16000.0) as i16).collect();
        let data_bytes: Vec<u8> = samples_i16.iter().flat_map(|s| s.to_le_bytes()).collect();
        let riff_size = (36 + data_bytes.len()) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&riff_size.to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav.extend_from_slice(&8_000u32.to_le_bytes());
        wav.extend_from_slice(&32_000u32.to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data_bytes.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data_bytes);
        let parsed = AudioWaveform::parse_wav(&wav).unwrap();
        assert_eq!((parsed.sample_rate, parsed.samples.len()), (8_000, 800));
        let mel = preprocess_audio(&parsed, &AudioPreset::Qwen3Asr.mel_hint()).unwrap();
        assert!(!mel.is_empty() && mel.len().is_multiple_of(128) && mel.iter().all(|v| v.is_finite()));

        let vals = [1.5f32, -2.25, 0.0, 4.0];
        let raw_f32: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(parse_npy_f32(&make_npy("<f4", "(1, 4)", &raw_f32)).unwrap(), vals);
        let raw_bf16: Vec<u8> = vals.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        assert_eq!(parse_npy_f32(&make_npy("<u2", "(1, 4)", &raw_bf16)).unwrap(), vals);
    }

    #[test]
    fn multi_output_encoder_populates_deepstack() {
        let out = outputs_to_soft_tokens(
            vec![vec![1.0; 12], vec![2.0; 12], vec![3.0; 12], vec![4.0; 12]],
            4,
            VisionPreset::Qwen3Vl.deepstack_layers(),
        )
        .unwrap();
        assert_eq!((out.rows, out.width, out.deepstack.len()), (3, 4, 3));
        assert_eq!(out.deepstack_row(0, 1), Some(&[2.0; 4][..]));
        assert_eq!(out.deepstack_row(1, 2), Some(&[3.0; 4][..]));
        assert_eq!(out.deepstack_row(2, 0), Some(&[4.0; 4][..]));
    }

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            for _ in 0..64 {
                let seq = SEQ.fetch_add(1, Ordering::Relaxed);
                let dir = std::env::temp_dir().join(format!("{prefix}-{}-{nanos}-{seq}", std::process::id()));
                if builder.create(&dir).is_ok() {
                    return Self(dir);
                }
            }
            panic!("failed to create unique temporary directory");
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_new_file(path: &Path, bytes: &[u8]) {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(path).unwrap();
        file.write_all(bytes).unwrap();
    }

    #[test]
    fn media_inputs_resolve_files_and_deepstack_on_disk() {
        let guard = TempDirGuard::new("dx-mm-test");
        let dir = guard.path();
        let img_vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let ds0_vals = [0.25f32; 8];
        let aud_vals = [-1.0f32, -0.5, 0.5, 1.0];
        let img_path = dir.join("img.f32");
        let ds0_path = dir.join("ds0.bf16");
        let aud_path = dir.join("aud.npy");
        write_new_file(&img_path, &img_vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        write_new_file(
            &ds0_path,
            &ds0_vals.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<_>>(),
        );
        let aud_raw: Vec<u8> = aud_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_new_file(&aud_path, &make_npy("<f4", "(1, 4)", &aud_raw));

        let (tok, parsed_path) = parse_splice_arg(&format!("151655:{}", img_path.display())).unwrap();
        assert_eq!((tok, parsed_path), (151_655, img_path.clone()));
        let (layer, parsed_ds) = parse_deepstack_arg(&format!("0:{}", ds0_path.display())).unwrap();
        assert_eq!((layer, parsed_ds), (0, ds0_path.clone()));

        let inputs = MediaInputs {
            embeds: vec![
                EmbedSpec { token_id: Some(151_655), path: img_path, deepstack: vec![(0, ds0_path)] },
                EmbedSpec { token_id: Some(151_676), path: aud_path, deepstack: vec![] },
            ],
            vision: None,
            audio: None,
        };
        let splices = inputs.resolve(4, Submission::Automatic, 0).unwrap();
        assert_eq!(splices.len(), 2);
        assert_eq!(splices[0].tokens.rows, 2);
        assert_eq!(splices[0].tokens.deepstack_row(0, 1), Some(&[0.25f32; 4][..]));
        assert_eq!(splices[1].tokens.rows, 1);
        assert_eq!(splices[1].tokens.row(0), &aud_vals);
    }

    #[test]
    fn adversarial_media_parsers_reject_overflow_zero_rate_and_non_finite() {
        // SoftTokens multiplication overflow.
        assert!(SoftTokens::new(usize::MAX, 2, vec![0.0; 2]).is_err());

        // PPM overflow (both w*h*3 overflow and cursor + expected wrap).
        assert!(RgbImage::parse_ppm(b"P6\n4294967295 4294967295\n255\n").is_err());
        assert!(RgbImage::parse_ppm(b"P6\n2479700525 2479700525\n255\n").is_err());

        // WAV with sample_rate = 0 and channels = 0.
        let build_wav = |format: u16, ch: u16, sr: u32, bits: u16, payload: &[u8]| {
            let mut wav = Vec::new();
            wav.extend_from_slice(b"RIFF");
            wav.extend_from_slice(&((36 + payload.len()) as u32).to_le_bytes());
            wav.extend_from_slice(b"WAVEfmt ");
            wav.extend_from_slice(&16u32.to_le_bytes());
            wav.extend_from_slice(&format.to_le_bytes());
            wav.extend_from_slice(&ch.to_le_bytes());
            wav.extend_from_slice(&sr.to_le_bytes());
            wav.extend_from_slice(&sr.to_le_bytes());
            wav.extend_from_slice(&4u16.to_le_bytes());
            wav.extend_from_slice(&bits.to_le_bytes());
            wav.extend_from_slice(b"data");
            wav.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            wav.extend_from_slice(payload);
            wav
        };
        assert!(AudioWaveform::parse_wav(&build_wav(1, 1, 0, 16, &[0, 0])).is_err());
        assert!(AudioWaveform::parse_wav(&build_wav(1, 0, 16_000, 16, &[0, 0])).is_err());
        assert!(AudioWaveform::parse_wav(&build_wav(3, 1, 16_000, 32, &f32::NAN.to_le_bytes())).is_err());
        assert!(AudioWaveform::parse_wav(&build_wav(3, 1, 16_000, 32, &f32::INFINITY.to_le_bytes())).is_err());

        // Resampler with sample_rate == 0 or extreme upsampling ratio must not OOM or panic.
        let zero_sr = AudioWaveform { sample_rate: 0, samples: vec![0.1, 0.2, 0.3] };
        assert!(zero_sr.try_resample_linear(16_000).is_err());
        assert_eq!(zero_sr.resample_linear(16_000), zero_sr);
        assert!(preprocess_audio(&zero_sr, &AudioPreset::Qwen3Asr.mel_hint()).is_err());

        let extreme = AudioWaveform { sample_rate: 1, samples: vec![0.0; 10_000] };
        assert!(extreme.try_resample_linear(u32::MAX).is_err());
        assert_eq!(extreme.resample_linear(u32::MAX), extreme);
        assert!(preprocess_audio(&extreme, &AudioPreset::Qwen3Asr.mel_hint()).is_err());

        // Truncated/overflowing .npy v2 header.
        let mut bad_npy = b"\x93NUMPY\x02\x00".to_vec();
        bad_npy.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_npy_f32(&bad_npy).is_err());
    }

    #[test]
    fn raw_image_f32_skips_host_normalization_in_nchw_and_nhwc() {
        let rgb = [10u8, 20, 30, 40, 50, 60]; // 2x1 RGB
        let mut hint = VisionPreset::Qwen3Vl.rgb_hint();
        hint.letterbox = None;
        let nchw = raw_image_f32(&rgb, 2, 1, &hint).unwrap();
        assert_eq!(nchw, [10.0, 40.0, 20.0, 50.0, 30.0, 60.0]);

        hint.output_layout = TensorLayout::Nhwc;
        hint.bgr = true;
        let nhwc_bgr = raw_image_f32(&rgb, 2, 1, &hint).unwrap();
        assert_eq!(nhwc_bgr, [30.0, 20.0, 10.0, 60.0, 50.0, 40.0]);
    }
}
