// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Whisper 16 kHz log-mel spectrogram extraction.

use crate::{Error, Result};
use rayon::ThreadPool;
use rayon::prelude::*;
use std::f64::consts::TAU;
use std::path::Path;

/// Audio sample rate expected by Whisper (Hz).
pub const SAMPLE_RATE: usize = 16_000;
/// Maximum audio window (30 seconds at 16 kHz).
pub const MAX_AUDIO_SAMPLES: usize = 480_000;
/// STFT window length (25 ms at 16 kHz).
pub const N_FFT: usize = 400;
/// STFT hop length (10 ms at 16 kHz).
pub const HOP_LENGTH: usize = 160;
/// One-sided STFT frequency bins (`N_FFT / 2 + 1`).
pub const N_FREQ: usize = N_FFT / 2 + 1;
/// Number of log-mel frames in one 30-second window.
pub const MEL_FRAMES: usize = 3000;

#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    #[inline]
    fn add(self, o: Self) -> Self {
        Self { re: self.re + o.re, im: self.im + o.im }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self { re: self.re - o.re, im: self.im - o.im }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Validate raw 16 kHz mono PCM samples before opening the card or running STFT.
pub fn validate_audio(audio: &[f32]) -> Result<()> {
    if audio.is_empty() {
        return Err(Error::invalid("no audio: input contains 0 samples"));
    }
    if audio.len() > MAX_AUDIO_SAMPLES {
        let secs = audio.len() as f64 / SAMPLE_RATE as f64;
        return Err(Error::invalid(format!(
            "audio is longer than 30 s: {} samples ({secs:.2} s at {SAMPLE_RATE} Hz; maximum is {MAX_AUDIO_SAMPLES} samples)",
            audio.len()
        )));
    }
    if audio.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("audio contains non-finite (NaN or infinite) samples"));
    }
    Ok(())
}

/// Read a raw little-endian FP32 mono 16 kHz PCM file and validate its length and values.
pub fn read_audio_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            Error::invalid(format!("no audio: file not found: {}", path.display()))
        } else {
            Error::system(&format!("read audio {}", path.display()), &e)
        }
    })?;
    if bytes.is_empty() {
        return Err(Error::invalid(format!("no audio: {} is empty (0 bytes)", path.display())));
    }
    let (chunks, tail) = bytes.as_chunks::<4>();
    if !tail.is_empty() {
        return Err(Error::invalid(format!(
            "invalid audio {}: byte length {} is not a multiple of 4 (expected little-endian f32 PCM)",
            path.display(),
            bytes.len()
        )));
    }
    let audio: Vec<f32> = chunks.iter().map(|&word| f32::from_le_bytes(word)).collect();
    validate_audio(&audio)?;
    Ok(audio)
}

/// Log-mel extractor with reusable padded-audio and spectrogram buffers.
#[derive(Debug)]
pub struct MelExtractor {
    n_mels: usize,
    filters: Vec<f32>,
    k0: Vec<usize>,
    k1: Vec<usize>,
    win: [f64; N_FFT],
    tw: [Complex; N_FFT],
    padded: Vec<f32>,
    frame_mel: Vec<f32>,
}

impl MelExtractor {
    /// Build an extractor from a `[201, n_mels]` row-major mel filterbank.
    pub fn new(n_mels: usize, filters: Vec<f32>) -> Result<Self> {
        if n_mels == 0 {
            return Err(Error::invalid("n_mels must be positive"));
        }
        let expected_filters =
            N_FREQ.checked_mul(n_mels).ok_or_else(|| Error::invalid("mel_filters.f32 dimensions overflow"))?;
        let mel_len =
            MEL_FRAMES.checked_mul(n_mels).ok_or_else(|| Error::invalid("mel spectrogram dimensions overflow"))?;
        if filters.len() != expected_filters {
            return Err(Error::invalid(format!("mel_filters.f32 length {} != {} * {n_mels}", filters.len(), N_FREQ)));
        }
        let win = std::array::from_fn(|n| 0.5 - 0.5 * (TAU * n as f64 / N_FFT as f64).cos());
        let tw = std::array::from_fn(|n| {
            let angle = -TAU * n as f64 / N_FFT as f64;
            Complex { re: angle.cos(), im: angle.sin() }
        });
        let mut k0 = vec![N_FREQ; n_mels];
        let mut k1 = vec![0usize; n_mels];
        for m in 0..n_mels {
            for k in 0..N_FREQ {
                if filters[k * n_mels + m] != 0.0 {
                    k0[m] = k0[m].min(k);
                    k1[m] = k + 1;
                }
            }
        }
        Ok(Self {
            n_mels,
            filters,
            k0,
            k1,
            win,
            tw,
            padded: vec![0.0; MAX_AUDIO_SAMPLES + N_FFT],
            frame_mel: vec![0.0; mel_len],
        })
    }

    /// Load `mel_filters.f32` from `pack_dir`.
    pub fn from_pack_dir(pack_dir: &Path, n_mels: usize) -> Result<Self> {
        let path = pack_dir.join("mel_filters.f32");
        let bytes = std::fs::read(&path)
            .map_err(|e| Error::invalid(format!("wrong pack: cannot read {}: {e}", path.display())))?;
        let (words, tail) = bytes.as_chunks::<4>();
        if !tail.is_empty() {
            return Err(Error::invalid(format!("wrong pack: {} byte length is not a multiple of 4", path.display())));
        }
        let filters: Vec<f32> = words.iter().map(|&w| f32::from_le_bytes(w)).collect();
        Self::new(n_mels, filters)
    }

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    /// Compute log-mel features as frame-major `[3000, n_mels]` (input layout of the three-core encoder).
    pub fn compute_frame_major(&mut self, audio: &[f32], pool: Option<&ThreadPool>) -> Result<&[f32]> {
        validate_audio(audio)?;
        let n = audio.len();
        self.padded.fill(0.0);
        let half = N_FFT / 2;
        self.padded[half..half + n].copy_from_slice(audio);
        for i in 1..=half {
            self.padded[half - i] = self.padded[half + i];
            self.padded[half + MAX_AUDIO_SAMPLES - 1 + i] = self.padded[half + MAX_AUDIO_SAMPLES - 1 - i];
        }
        let last = (n + half + N_FFT - 1) / HOP_LENGTH + 1;
        let (n_mels, filters, k0, k1, win, tw, padded) =
            (self.n_mels, &self.filters, &self.k0, &self.k1, &self.win, &self.tw, &self.padded);

        let compute_frame = |(f, dst): (usize, &mut [f32])| -> f32 {
            let mut power = [0.0f64; N_FREQ];
            if f <= last {
                let mut frame = [0.0f64; N_FFT];
                let mut spec = [Complex::default(); N_FFT];
                let start = f * HOP_LENGTH;
                for ((slot, &sample), &w) in frame.iter_mut().zip(&padded[start..start + N_FFT]).zip(win) {
                    *slot = f64::from(sample) * w;
                }
                dft(&frame, 1, &mut spec, N_FFT, tw);
                for (p, &s) in power.iter_mut().zip(&spec[..N_FREQ]) {
                    *p = s.norm_sq();
                }
            }
            let mut local_max = -1e30f32;
            for (m, out) in dst.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for (k, &pk) in power.iter().enumerate().take(k1[m]).skip(k0[m]) {
                    acc += f64::from(filters[k * n_mels + m]) * pk;
                }
                let v = (acc as f32).max(1e-10f32).log10();
                *out = v;
                if v > local_max {
                    local_max = v;
                }
            }
            local_max
        };

        let mx = if let Some(pool) = pool {
            pool.install(|| {
                self.frame_mel.par_chunks_exact_mut(n_mels).enumerate().map(compute_frame).reduce(|| -1e30f32, f32::max)
            })
        } else {
            self.frame_mel.chunks_exact_mut(n_mels).enumerate().map(compute_frame).fold(-1e30f32, f32::max)
        };

        let floor = mx - 8.0;
        let scale = |chunk: &mut [f32]| {
            for v in chunk.iter_mut() {
                *v = (v.max(floor) + 4.0) / 4.0;
            }
        };
        if let Some(pool) = pool {
            pool.install(|| self.frame_mel.par_chunks_mut(16 * n_mels).for_each(scale));
        } else {
            scale(&mut self.frame_mel);
        }
        Ok(&self.frame_mel)
    }

    /// Compute log-mel features as channel-major `[n_mels, 3000]` (the input layout of `enc.front`).
    pub fn compute_channel_major(&mut self, audio: &[f32], pool: Option<&ThreadPool>) -> Result<Vec<f32>> {
        let n_mels = self.n_mels;
        let fm = self.compute_frame_major(audio, pool)?;
        Ok(to_channel_major(fm, n_mels))
    }
}

/// Transpose frame-major `[3000, n_mels]` log-mel to channel-major `[n_mels, 3000]`.
pub fn to_channel_major(frame_major: &[f32], n_mels: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_mels * MEL_FRAMES];
    for (f, row) in frame_major.chunks_exact(n_mels).enumerate() {
        for (m, &v) in row.iter().enumerate() {
            out[m * MEL_FRAMES + f] = v;
        }
    }
    out
}

/// Mixed-radix (4, 5) decimation-in-time DFT of a real sequence of length `n | 400`.
fn dft(input: &[f64], stride: usize, out: &mut [Complex], n: usize, tw: &[Complex; N_FFT]) {
    if n == 1 {
        out[0] = Complex { re: input[0], im: 0.0 };
        return;
    }
    let r = if n.is_multiple_of(4) {
        4
    } else if n.is_multiple_of(5) {
        5
    } else if n.is_multiple_of(2) {
        2
    } else {
        n
    };
    let m = n / r;
    let step = N_FFT / n;
    for q in 0..r {
        dft(&input[q * stride..], stride * r, &mut out[q * m..(q + 1) * m], m, tw);
    }
    let mut t = [Complex::default(); 5];
    for k in 0..m {
        t[0] = out[k];
        for q in 1..r {
            t[q] = out[q * m + k].mul(tw[q * k * step]);
        }
        if r == 4 {
            let a = t[0].add(t[2]);
            let b = t[0].sub(t[2]);
            let c = t[1].add(t[3]);
            let e = t[1].sub(t[3]);
            let ie = Complex { re: e.im, im: -e.re };
            out[k] = a.add(c);
            out[k + m] = b.add(ie);
            out[k + 2 * m] = a.sub(c);
            out[k + 3 * m] = b.sub(ie);
        } else {
            let r_step = N_FFT / r;
            for s in 0..r {
                let mut acc = t[0];
                for (q, &tq) in t.iter().enumerate().take(r).skip(1) {
                    acc = acc.add(tq.mul(tw[((q * s) % r) * r_step]));
                }
                out[k + m * s] = acc;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_audio_rejects_empty_overlong_and_non_finite() {
        let empty = validate_audio(&[]).unwrap_err();
        assert!(empty.message.contains("no audio"), "{empty}");
        let over = validate_audio(&vec![0.0; MAX_AUDIO_SAMPLES + 1]).unwrap_err();
        assert!(over.message.contains("longer than 30 s"), "{over}");
        assert!(validate_audio(&[0.0, f32::NAN]).is_err());
        assert!(validate_audio(&[0.0, f32::INFINITY]).is_err());
        assert!(validate_audio(&[0.0; 160]).is_ok());
        assert!(validate_audio(&vec![0.0; MAX_AUDIO_SAMPLES]).is_ok());
    }

    #[test]
    fn dft400_matches_direct_reference() {
        let tw = std::array::from_fn(|n| {
            let angle = -TAU * n as f64 / N_FFT as f64;
            Complex { re: angle.cos(), im: angle.sin() }
        });
        let signal: [f64; N_FFT] = std::array::from_fn(|n| ((n as f64) * 0.37).sin() + 0.5 * ((n as f64) * 1.13).cos());
        let mut fast = [Complex::default(); N_FFT];
        dft(&signal, 1, &mut fast, N_FFT, &tw);
        for (k, &got) in fast.iter().enumerate().take(N_FREQ) {
            let (mut re, mut im) = (0.0, 0.0);
            for (n, &x) in signal.iter().enumerate() {
                let angle = -TAU * (k * n) as f64 / N_FFT as f64;
                re += x * angle.cos();
                im += x * angle.sin();
            }
            assert!((got.re - re).abs() < 1e-10 && (got.im - im).abs() < 1e-10, "bin {k}");
        }
    }

    #[test]
    fn mel_silence_tone_and_thread_invariance() {
        let n_mels = 4;
        let mut filters = vec![0.0f32; N_FREQ * n_mels];
        // Four disjoint single-bin filters at FFT bins 10, 20, 40, 80 (400 Hz, 800 Hz, 1600 Hz, 3200 Hz).
        for (m, &bin) in [10usize, 20, 40, 80].iter().enumerate() {
            filters[bin * n_mels + m] = 1.0;
        }
        let mut extractor = MelExtractor::new(n_mels, filters).unwrap();

        // Silence hits the -10 floor everywhere: (max(-10, -18) + 4) / 4 = -1.5.
        let silent = extractor.compute_frame_major(&vec![0.0; 1600], None).unwrap().to_vec();
        assert_eq!(silent.len(), MEL_FRAMES * n_mels);
        assert!(silent.iter().all(|&v| (v - (-1.5)).abs() < 1e-6));

        // Pure 800 Hz sine (bin 20 = 20 * 16000 / 400) for 1 second lights up mel band 1.
        let tone: Vec<f32> = (0..16_000).map(|i| (TAU * 800.0 * i as f64 / SAMPLE_RATE as f64).sin() as f32).collect();
        let m1 = extractor.compute_frame_major(&tone, None).unwrap().to_vec();
        let p2 = crate::pool(2).unwrap();
        let m2 = extractor.compute_frame_major(&tone, p2.as_ref()).unwrap().to_vec();
        assert_eq!(
            m1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            m2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // Frame 50 (0.5 s, middle of tone): band 1 must be strictly dominant.
        let row = &m1[50 * n_mels..(50 + 1) * n_mels];
        assert!(row[1] > row[0] + 0.5 && row[1] > row[2] + 0.5 && row[1] > row[3] + 0.5, "row={row:?}");
        // Channel-major layout matches frame-major transpose.
        let cm = to_channel_major(&m1, n_mels);
        for f in [0, 50, 2999] {
            for m in 0..n_mels {
                assert_eq!(cm[m * MEL_FRAMES + f].to_bits(), m1[f * n_mels + m].to_bits());
            }
        }
    }

    #[test]
    fn mel_extractor_rejects_overflowing_n_mels() {
        let n_mels = usize::MAX / N_FREQ + 1;
        let wrapped = N_FREQ.wrapping_mul(n_mels);
        assert!(MelExtractor::new(n_mels, vec![0.0; wrapped]).is_err());
    }
}
