// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Bit-exact host model of one DX-M1 INT8 row linear with single-rounding FP24 arithmetic.

use crate::{Error, Result};
use dxnn::json::Json;
use rayon::prelude::*;
use std::fs;
use std::path::Path;

/// Maximum dot-product length guaranteed not to overflow `i32`.
/// Each `i8 * i8` product is in `[-16256, 16384]`, so `65536 * 16384 = 2^30 <= i32::MAX`
/// and `65536 * -16256 = -1_065_353_216 >= i32::MIN`.
const MAX_I32_DOT_LEN: usize = 65_536;

/// Truncate an `f32` to 15 mantissa bits (FP24) by clearing its low 8 mantissa bits.
#[inline]
pub fn t15(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0xFFFF_FF00)
}

/// Round an `f64` to 15 mantissa bits, ties to even, and narrow to `f32`.
#[inline]
pub fn r24(x: f64) -> f32 {
    let u = x.to_bits();
    let lsb = (u >> 37) & 1;
    let rounded = u.wrapping_add((1u64 << 36) - 1 + lsb) & !((1u64 << 37) - 1);
    f64::from_bits(rounded) as f32
}

/// FP24 multiply rounded once from the exact `f64` product.
#[inline]
pub fn mul24(a: f32, b: f32) -> f32 {
    r24(f64::from(a) * f64::from(b))
}

/// FP24 add rounded once from the exact `f64` sum.
#[inline]
pub fn add24(a: f32, b: f32) -> f32 {
    r24(f64::from(a) + f64::from(b))
}

#[derive(Debug)]
pub struct HostGroup {
    name: String,
    k: usize,
    n: usize,
    kpad: usize,
    npad: usize,
    clip: f32,
    t_inv: f32,
    t_off: f32,
    zero_code: i8,
    q: Vec<i8>,
    t_s: Vec<f32>,
    t_b: Vec<f32>,
    in_scale: Vec<f32>,
    bias: Vec<f32>,
}

impl HostGroup {
    pub fn open(dir: &Path, name: &str) -> Result<Self> {
        let info_path = dir.join(format!("{name}.info.json"));
        let scales_path = dir.join(format!("{name}.scales.json"));
        let q_path = dir.join(format!("{name}.q.i8"));
        let s_path = dir.join(format!("{name}.S.f32"));
        let b_path = dir.join(format!("{name}.B.f32"));

        let info = parse_info(&read_text(&info_path)?, &info_path)?;
        if info.k == 0 || info.n == 0 || info.k > info.kpad || info.n > info.npad {
            return Err(Error::invalid(format!(
                "{}: invalid dimensions k={}, n={}, kpad={}, npad={}",
                info_path.display(),
                info.k,
                info.n,
                info.kpad,
                info.npad
            )));
        }
        let q_len = info
            .npad
            .checked_mul(info.kpad)
            .ok_or_else(|| Error::invalid(format!("{}: npad * kpad overflows usize", info_path.display())))?;

        let scales = parse_scales(&read_text(&scales_path)?, &scales_path)?;
        if scales.in_scale.len() != info.kpad {
            return Err(Error::invalid(format!(
                "{}: expected in_scale length {}, got {}",
                scales_path.display(),
                info.kpad,
                scales.in_scale.len()
            )));
        }
        let bias = match scales.bias {
            Some(b) => {
                if b.len() != info.npad {
                    return Err(Error::invalid(format!(
                        "{}: expected bias length {}, got {}",
                        scales_path.display(),
                        info.npad,
                        b.len()
                    )));
                }
                b
            }
            None => vec![0.0; info.npad],
        };

        let q = read_i8(&q_path, q_len)?;
        let s = read_f32_le(&s_path, info.npad)?;
        let b = read_f32_le(&b_path, info.npad)?;

        let t_inv = t15(scales.inv);
        let t_off = t15(scales.off);
        let zero_code = add24(mul24(t15(0.0), t_inv), t_off).round_ties_even().clamp(-128.0, 127.0) as i8;
        let t_s = s.into_iter().map(t15).collect();
        let t_b = b.into_iter().map(t15).collect();

        Ok(Self {
            name: name.to_owned(),
            k: info.k,
            n: info.n,
            kpad: info.kpad,
            npad: info.npad,
            clip: scales.clip,
            t_inv,
            t_off,
            zero_code,
            q,
            t_s,
            t_b,
            in_scale: scales.in_scale,
            bias,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn kpad(&self) -> usize {
        self.kpad
    }

    pub fn npad(&self) -> usize {
        self.npad
    }

    /// Quantize `[rows][k]` FP32 activations into `[rows][kpad]` INT8 codes and per-row gains.
    /// Refuses input that is not finite: the codes would hide it.
    pub fn encode(&self, x: &[f32], codes: &mut Vec<i8>, gains: &mut Vec<f32>) -> Result<()> {
        if !x.len().is_multiple_of(self.k) {
            return Err(Error::invalid(format!("{}: {} input values for K = {}", self.name, x.len(), self.k)));
        }
        if x.par_iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(format!("{}: the input is not finite", self.name)));
        }
        let rows = x.len() / self.k;
        codes.resize(rows * self.kpad, 0);
        gains.resize(rows, 0.0);
        if rows == 0 {
            return Ok(());
        }
        let in_scale = &self.in_scale[..self.k];
        let clip = self.clip;
        let t_inv = self.t_inv;
        let t_off = self.t_off;
        let zero_code = self.zero_code;
        x.par_chunks_exact(self.k).zip(codes.par_chunks_exact_mut(self.kpad)).zip(gains.par_iter_mut()).for_each(
            |((row, code_row), gain)| {
                let mut amax = 0.0f32;
                for (&v, &s) in row.iter().zip(in_scale) {
                    amax = amax.max((v * s).abs());
                }
                let g = (amax * clip).max(1e-8_f32);
                *gain = g;
                let (live, pad) = code_row.split_at_mut(self.k);
                for ((dst, &v), &s) in live.iter_mut().zip(row).zip(in_scale) {
                    let xn = (v * s) / g;
                    let t = add24(mul24(t15(xn), t_inv), t_off);
                    *dst = t.round_ties_even().clamp(-128.0, 127.0) as i8;
                }
                // `in_scale` is validated finite at open, so padded zeros always map to `zero_code`.
                pad.fill(zero_code);
            },
        );
        Ok(())
    }

    /// Execute the device matmul + FP24 affine on `[rows][kpad]` codes into `[rows][npad]`.
    pub fn device(&self, codes: &[i8], out: &mut Vec<f32>) -> Result<()> {
        if !codes.len().is_multiple_of(self.kpad) {
            return Err(Error::invalid(format!("{}: {} codes for K = {}", self.name, codes.len(), self.kpad)));
        }
        let rows = codes.len() / self.kpad;
        out.resize(rows * self.npad, 0.0);
        if rows == 0 {
            return Ok(());
        }
        if rows == 1 {
            self.device_one_row(codes, out);
            return Ok(());
        }
        // Group up to 4 rows per rayon task so each weight row stays in L1d across those rows.
        let block = (rows / rayon::current_num_threads().max(1)).clamp(1, 4);
        codes.par_chunks(block * self.kpad).zip(out.par_chunks_mut(block * self.npad)).for_each(|(c_blk, o_blk)| {
            for (n, ((w, &ts), &tb)) in self.q.chunks_exact(self.kpad).zip(&self.t_s).zip(&self.t_b).enumerate() {
                for (code_row, out_row) in c_blk.chunks_exact(self.kpad).zip(o_blk.chunks_exact_mut(self.npad)) {
                    let acc = dot_i8(code_row, w);
                    out_row[n] = add24(mul24(r24(acc as f64), ts), tb);
                }
            }
        });
        Ok(())
    }

    fn device_one_row(&self, code_row: &[i8], out_row: &mut [f32]) {
        const CHANNEL_CHUNK: usize = 64;
        out_row
            .par_chunks_mut(CHANNEL_CHUNK)
            .zip(self.q.par_chunks(CHANNEL_CHUNK * self.kpad))
            .zip(self.t_s.par_chunks(CHANNEL_CHUNK))
            .zip(self.t_b.par_chunks(CHANNEL_CHUNK))
            .for_each(|(((dst, q_blk), ts_blk), tb_blk)| {
                for (((d, w), &ts), &tb) in dst.iter_mut().zip(q_blk.chunks_exact(self.kpad)).zip(ts_blk).zip(tb_blk) {
                    let acc = dot_i8(code_row, w);
                    *d = add24(mul24(r24(acc as f64), ts), tb);
                }
            });
    }

    /// Encode, run the device model, rescale by row gain, add bias, and slice `[rows][n]`.
    pub fn run(&self, x: &[f32]) -> Result<Vec<f32>> {
        let rows = x.len() / self.k;
        if rows == 0 {
            return if x.is_empty() {
                Ok(Vec::new())
            } else {
                Err(Error::invalid(format!("{}: short row", self.name)))
            };
        }
        let mut codes = Vec::with_capacity(rows * self.kpad);
        let mut gains = Vec::with_capacity(rows);
        self.encode(x, &mut codes, &mut gains)?;
        let mut dev = Vec::with_capacity(rows * self.npad);
        self.device(&codes, &mut dev)?;
        let mut out = vec![0.0f32; rows * self.n];
        let bias = &self.bias[..self.n];
        out.par_chunks_exact_mut(self.n).zip(dev.par_chunks_exact(self.npad)).zip(gains.par_iter()).for_each(
            |((dst, src), &g)| {
                for ((d, &v), &b) in dst.iter_mut().zip(&src[..self.n]).zip(bias) {
                    *d = v * g + b;
                }
            },
        );
        Ok(out)
    }
}

#[inline]
fn dot_i8_i32(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(a.len() <= MAX_I32_DOT_LEN);
    let (a_chunks, a_rem) = a.as_chunks::<32>();
    let (b_chunks, b_rem) = b.as_chunks::<32>();
    let mut sum = 0i32;
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        let mut part = 0i32;
        for (&x, &y) in ac.iter().zip(bc) {
            part += i32::from(x) * i32::from(y);
        }
        sum += part;
    }
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        sum += i32::from(x) * i32::from(y);
    }
    sum
}

#[inline]
pub(crate) fn dot_i8(a: &[i8], b: &[i8]) -> i64 {
    debug_assert_eq!(a.len(), b.len());
    if a.len() <= MAX_I32_DOT_LEN {
        i64::from(dot_i8_i32(a, b))
    } else {
        a.chunks(MAX_I32_DOT_LEN).zip(b.chunks(MAX_I32_DOT_LEN)).map(|(ac, bc)| i64::from(dot_i8_i32(ac, bc))).sum()
    }
}

fn read_file(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(|e| Error::invalid(format!("failed to read {}: {e}", path.display())))
}

fn read_text(path: &Path) -> Result<String> {
    fs::read_to_string(path).map_err(|e| Error::invalid(format!("failed to read {}: {e}", path.display())))
}

fn read_i8(path: &Path, expected: usize) -> Result<Vec<i8>> {
    let bytes = read_file(path)?;
    if bytes.len() != expected {
        return Err(Error::invalid(format!("{}: expected {expected} bytes, got {}", path.display(), bytes.len())));
    }
    Ok(bytes.into_iter().map(|b| b as i8).collect())
}

fn read_f32_le(path: &Path, expected: usize) -> Result<Vec<f32>> {
    let expected_bytes = expected
        .checked_mul(4)
        .ok_or_else(|| Error::invalid(format!("{}: byte size overflow for {expected} f32 values", path.display())))?;
    let bytes = read_file(path)?;
    if bytes.len() != expected_bytes {
        return Err(Error::invalid(format!(
            "{}: expected {expected_bytes} bytes, got {}",
            path.display(),
            bytes.len()
        )));
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
}

struct GroupInfo {
    k: usize,
    n: usize,
    kpad: usize,
    npad: usize,
}

fn parse_info(src: &str, path: &Path) -> Result<GroupInfo> {
    let json = parse_json(src, path)?;
    let size = |key: &str| -> Result<usize> {
        Ok(json.get(key).and_then(Json::u32).map_err(|e| json_err(path, key, &e))? as usize)
    };
    Ok(GroupInfo { k: size("k")?, n: size("n")?, kpad: size("kpad")?, npad: size("npad")? })
}

struct GroupScales {
    inv: f32,
    off: f32,
    clip: f32,
    in_scale: Vec<f32>,
    bias: Option<Vec<f32>>,
}

fn parse_scales(src: &str, path: &Path) -> Result<GroupScales> {
    let json = parse_json(src, path)?;
    let finite = |key: &str, value: &Json| -> Result<f32> {
        let v = value.f64().map_err(|e| json_err(path, key, &e))? as f32;
        if v.is_finite() { Ok(v) } else { Err(Error::invalid(format!("{}: {key} is not finite", path.display()))) }
    };
    let number = |key: &str| finite(key, json.get(key).map_err(|e| json_err(path, key, &e))?);
    let array = |key: &str| -> Result<Vec<f32>> {
        json.field(key).list().map_err(|e| json_err(path, key, &e))?.iter().map(|v| finite(key, v)).collect()
    };
    let bias = if json.field("bias").is_null() { Vec::new() } else { array("bias")? };
    Ok(GroupScales {
        inv: number("inv")?,
        off: number("off")?,
        clip: number("clip")?,
        in_scale: array("in_scale")?,
        bias: (!bias.is_empty()).then_some(bias),
    })
}

fn parse_json(src: &str, path: &Path) -> Result<Json> {
    Json::parse(src).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))
}

fn json_err(path: &Path, key: &str, e: &dyn std::fmt::Display) -> Error {
    Error::invalid(format!("{}: {key}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("dx_host_model_test_{}_{}_{tag}", std::process::id(), id));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_f32_le(path: &Path, values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(path, bytes).unwrap();
    }

    fn write_i8(path: &Path, values: &[i8]) {
        let bytes: Vec<u8> = values.iter().map(|&v| v as u8).collect();
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn r24_ties_down_ties_up_negative_carry_and_zero() {
        // At exponent 0 (1.0 <= x < 2.0):
        //   FP24 ULP = 2^-15 (f64 bit 37, f32 bit 8 = 0x100)
        //   half-ULP = 2^-16 (f64 bit 36)

        // Zero: +0.0 and -0.0 preserve their sign bit.
        assert_eq!(r24(0.0).to_bits(), 0x0000_0000);
        assert_eq!(r24(-0.0).to_bits(), 0x8000_0000);

        // Ties down (LSB = 0, even):
        // 1.0 + 2^-16 has f64 bits 0x3FF0_0010_0000_0000; bit 37 (lsb) = 0 -> rounds down to 1.0 (0x3F80_0000).
        let tie_down_zero = f64::from_bits(0x3FF0_0010_0000_0000);
        assert_eq!(r24(tie_down_zero).to_bits(), 0x3F80_0000);
        // 1.0 + 2*2^-15 + 2^-16 has f64 bits 0x3FF0_0050_0000_0000; bit 37 = 0 -> rounds down to 1.0 + 2^-14 (0x3F80_0200).
        let tie_down_even = f64::from_bits(0x3FF0_0050_0000_0000);
        assert_eq!(r24(tie_down_even).to_bits(), 0x3F80_0200);

        // Just above the even tie: 1.0 + 2^-16 + 2^-52 (0x3FF0_0010_0000_0001) rounds up to 1.0 + 2^-15 (0x3F80_0100).
        let above_tie = f64::from_bits(0x3FF0_0010_0000_0001);
        assert_eq!(r24(above_tie).to_bits(), 0x3F80_0100);

        // Ties up (LSB = 1, odd):
        // 1.0 + 2^-15 + 2^-16 has f64 bits 0x3FF0_0030_0000_0000; bit 37 (lsb) = 1 -> rounds up to 1.0 + 2^-14 (0x3F80_0200).
        let tie_up = f64::from_bits(0x3FF0_0030_0000_0000);
        assert_eq!(r24(tie_up).to_bits(), 0x3F80_0200);

        // Negative: IEEE sign-magnitude mirrors positive rounding (ties to even magnitude).
        // -(1.0 + 2^-16) -> -1.0 (0xBF80_0000); -(1.0 + 3*2^-16) -> -(1.0 + 2^-14) (0xBF80_0200).
        assert_eq!(r24(-tie_down_zero).to_bits(), 0xBF80_0000);
        assert_eq!(r24(-tie_up).to_bits(), 0xBF80_0200);

        // Carry into exponent:
        // Largest 15-bit mantissa at exp 0 is 2.0 - 2^-15 (all 15 kept bits = 1, so lsb = 1).
        // Adding half-ULP 2^-16 gives 2.0 - 2^-16 (f64 bits 0x3FFF_FFF0_0000_0000):
        //   0x3FFF_FFF0_0000_0000 + 0x0000_0010_0000_0000 = 0x4000_0000_0000_0000 = 2.0 (f32 0x4000_0000).
        let carry_pos = f64::from_bits(0x3FFF_FFF0_0000_0000);
        assert_eq!(r24(carry_pos).to_bits(), 0x4000_0000);
        assert_eq!(r24(-carry_pos).to_bits(), 0xC000_0000);
        // One f64 ULP below the tie (0x3FFF_FFEF_FFFF_FFFF) does not carry and stays 2.0 - 2^-15 (f32 0x3FFF_FF00).
        let below_carry = f64::from_bits(0x3FFF_FFEF_FFFF_FFFF);
        assert_eq!(r24(below_carry).to_bits(), 0x3FFF_FF00);
    }

    #[test]
    fn t15_mul24_and_add24_single_rounding() {
        // t15 truncates the low 8 mantissa bits toward zero without rounding up.
        assert_eq!(t15(f32::from_bits(0x3F80_00FF)).to_bits(), 0x3F80_0000);
        assert_eq!(t15(f32::from_bits(0xBF80_00FF)).to_bits(), 0xBF80_0000);

        // mul24 exact tie down: (1 + 2^-8)^2 = 1 + 2^-7 + 2^-16; bit 37 is 0 -> 1 + 2^-7 (0x3F81_0000).
        let a = 1.0f32 + 1.0f32 / 256.0;
        assert_eq!(mul24(a, a).to_bits(), 0x3F81_0000);

        // mul24 exact tie up: (1 + 3*2^-8)*(1 + 2^-8) = 1 + 2^-6 + 2^-15 + 2^-16; bit 37 is 1 -> 1 + 2^-6 + 2^-14 (0x3F82_0200).
        let b = 1.0f32 + 3.0f32 / 256.0;
        assert_eq!(mul24(b, a).to_bits(), 0x3F82_0200);

        // add24 single rounding: 1.0 + (2^-16 + 2^-24).
        // Naive f32 addition double-rounds 1.0 + (2^-16 + 2^-24) down to 1.0 + 2^-16, then r24 down to 1.0.
        // Single-rounding add24 keeps the exact f64 sum > 1.0 + 2^-16 and rounds up to 1.0 + 2^-15 (0x3F80_0100).
        let delta = f32::from_bits(0x3780_8000);
        assert_eq!(r24(f64::from(1.0f32 + delta)).to_bits(), 0x3F80_0000);
        assert_eq!(add24(1.0, delta).to_bits(), 0x3F80_0100);
    }

    #[test]
    fn hand_computed_2x3_group_with_padding() {
        // Group dimensions: n=2, k=3 padded to npad=3, kpad=4.
        // in_scale = [0.5, 2.0, 1.0, 1.5], clip = 0.25, inv = 64.0, off = 1.5 -> pad code = round_ties_even(1.5) = 2.
        // q = [[ 2, -3,  4,  3],
        //      [-1,  5, -2, -2],
        //      [ 7,  7,  7,  7]]
        // S = [0.25, -0.5, 0.125], B = [1.0, -0.75, 2.0], bias = [0.5, -1.25, 99.0].
        let dir = TestDir::new("2x3");
        let name = "g2x3";
        fs::write(
            dir.0.join(format!("{name}.info.json")),
            r#"{"k": 3, "n": 2, "kpad": 4, "npad": 3, "extra": {"tag": "v1", "ok": true, "arr": [1, null]}}"#,
        )
        .unwrap();
        fs::write(
            dir.0.join(format!("{name}.scales.json")),
            r#"{"inv": 64.0, "off": 1.5, "clip": 0.25, "in_scale": [0.5, 2.0, 1.0, 1.5], "bias": [0.5, -1.25, 99.0]}"#,
        )
        .unwrap();
        write_i8(&dir.0.join(format!("{name}.q.i8")), &[2, -3, 4, 3, -1, 5, -2, -2, 7, 7, 7, 7]);
        write_f32_le(&dir.0.join(format!("{name}.S.f32")), &[0.25, -0.5, 0.125]);
        write_f32_le(&dir.0.join(format!("{name}.B.f32")), &[1.0, -0.75, 2.0]);

        let group = HostGroup::open(&dir.0, name).unwrap();
        assert_eq!((group.k(), group.n(), group.kpad(), group.npad()), (3, 2, 4, 3));

        // Row 0: x = [16.0, -0.125, 0.375]
        //   a = [8.0, -0.25, 0.375, 0.0], amax = 8.0, g = max(8.0 * 0.25, 1e-8) = 2.0
        //   xn = [4.0, -0.125, 0.1875, 0.0]
        //   t = [257.5, -6.5, 13.5, 1.5] -> round_ties_even + clamp = [127, -6, 14, 2]
        //   acc = [334, -189, 959] -> device = [84.5, 93.75, 121.875]
        //   run = [84.5*2.0 + 0.5, 93.75*2.0 - 1.25] = [169.5, 186.25]
        //
        // Row 1: x = [-8.0, 0.0625, 0.0]
        //   a = [-4.0, 0.125, 0.0, 0.0], amax = 4.0, g = 1.0
        //   xn = [-4.0, 0.125, 0.0, 0.0]
        //   t = [-254.5, 9.5, 1.5, 1.5] -> round_ties_even + clamp = [-128, 10, 2, 2]
        //   acc = [-272, 170, -798] -> device = [-67.0, -85.75, -97.75]
        //   run = [-67.0*1.0 + 0.5, -85.75*1.0 - 1.25] = [-66.5, -87.0]
        //
        // Row 2: x = [0.0, 0.0, 0.0] (exercises the 1e-8 gain floor)
        //   g = 1e-8, codes = [2, 2, 2, 2]
        //   acc = [12, 0, 56] -> device = [4.0, -0.75, 9.0]
        //   run = [4.0*1e-8 + 0.5 (0x3F00_0001), -0.75*1e-8 - 1.25 (-1.25)]
        let x = [16.0, -0.125, 0.375, -8.0, 0.0625, 0.0, 0.0, 0.0, 0.0];
        let mut codes = Vec::new();
        let mut gains = Vec::new();
        group.encode(&x, &mut codes, &mut gains).unwrap();
        assert_eq!(codes, vec![127, -6, 14, 2, -128, 10, 2, 2, 2, 2, 2, 2]);
        assert_eq!(
            gains.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            vec![2.0f32.to_bits(), 1.0f32.to_bits(), 1e-8_f32.to_bits()]
        );

        let mut dev = Vec::new();
        group.device(&codes, &mut dev).unwrap();
        assert_eq!(
            dev.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            [84.5f32, 93.75, 121.875, -67.0, -85.75, -97.75, 4.0, -0.75, 9.0]
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );

        let y = group.run(&x).unwrap();
        assert_eq!(
            y.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            vec![
                169.5f32.to_bits(),
                186.25f32.to_bits(),
                (-66.5f32).to_bits(),
                (-87.0f32).to_bits(),
                0x3F00_0001,
                (-1.25f32).to_bits(),
            ]
        );

        for bad in [f32::NAN, f32::INFINITY] {
            assert!(group.run(&[1.0, bad, 0.0]).is_err(), "{bad} must not vanish in the codes");
        }
        assert!(
            group.run(&x[..4]).is_err() && group.run(&x[..2]).is_err() && group.device(&codes[..3], &mut dev).is_err()
        );

        // Single-row path must match row 0 bit-for-bit.
        assert_eq!(
            group.run(&x[..3]).unwrap().iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            vec![169.5f32.to_bits(), 186.25f32.to_bits()]
        );
    }

    #[test]
    fn encode_uses_division_not_reciprocal_multiply_and_truncates_s_b() {
        // 41.0f32 * (1.0f32 / 41.0f32) = 0x3F7F_FFFF -> t15 = 1 - 2^-16 -> 2*(1-2^-16) - 0.5 = 1.5 - 2^-15 -> 1.
        // 41.0f32 / 41.0f32 = 1.0 -> t15 = 1.0 -> 2*1.0 - 0.5 = 1.5 -> round_ties_even = 2.
        let dir = TestDir::new("div_t15");
        let name = "g1x1";
        fs::write(dir.0.join(format!("{name}.info.json")), r#"{"k": 1, "n": 1, "kpad": 1, "npad": 1}"#).unwrap();
        fs::write(
            dir.0.join(format!("{name}.scales.json")),
            r#"{"inv": 2.0, "off": -0.5, "clip": 1.0, "in_scale": [1.0], "bias": null}"#,
        )
        .unwrap();
        write_i8(&dir.0.join(format!("{name}.q.i8")), &[3]);
        // S = 1.0 + 255*2^-23 (t15 -> 1.0), B = 2.0 + 255*2^-22 (t15 -> 2.0).
        write_f32_le(&dir.0.join(format!("{name}.S.f32")), &[f32::from_bits(0x3F80_00FF)]);
        write_f32_le(&dir.0.join(format!("{name}.B.f32")), &[f32::from_bits(0x4000_00FF)]);

        let group = HostGroup::open(&dir.0, name).unwrap();
        let mut codes = Vec::new();
        let mut gains = Vec::new();
        group.encode(&[41.0], &mut codes, &mut gains).unwrap();
        assert_eq!(codes, vec![2]);
        assert_eq!(gains[0].to_bits(), 41.0f32.to_bits());

        // acc = 2 * 3 = 6; mul24(6.0, 1.0) = 6.0; add24(6.0, 2.0) = 8.0; 8.0 * 41.0 + 0.0 = 328.0.
        assert_eq!(group.run(&[41.0]).unwrap()[0].to_bits(), 328.0f32.to_bits());
    }

    #[test]
    fn open_rejects_malformed_json_and_size_mismatches() {
        let dir = TestDir::new("err");
        let name = "bad";
        let write_valid = || {
            fs::write(dir.0.join(format!("{name}.info.json")), r#"{"k": 1, "n": 1, "kpad": 1, "npad": 1}"#).unwrap();
            fs::write(
                dir.0.join(format!("{name}.scales.json")),
                r#"{"inv": 1.0, "off": 0.0, "clip": 1.0, "in_scale": [1.0]}"#,
            )
            .unwrap();
            write_i8(&dir.0.join(format!("{name}.q.i8")), &[1]);
            write_f32_le(&dir.0.join(format!("{name}.S.f32")), &[1.0]);
            write_f32_le(&dir.0.join(format!("{name}.B.f32")), &[0.0]);
        };

        write_valid();
        assert!(HostGroup::open(&dir.0, name).is_ok());

        // Empty bias array defaults to zeros, matching Python `if b else zeros`.
        fs::write(
            dir.0.join(format!("{name}.scales.json")),
            r#"{"inv": 1.0, "off": 0.0, "clip": 1.0, "in_scale": [1.0], "bias": []}"#,
        )
        .unwrap();
        assert!(HostGroup::open(&dir.0, name).is_ok());

        for bad_info in [
            r#"{"k": 1, "n": 1, "kpad": 1, "npad": 1,}"#,
            r#"{"k": 1, "n": 1, "kpad": 1, "npad": 1} trailing"#,
            r#"{"k": 1, "k": 1, "n": 1, "kpad": 1, "npad": 1}"#,
            r#"{"k": 01, "n": 1, "kpad": 1, "npad": 1}"#,
            r#"{"k": 1.0, "n": 1, "kpad": 1, "npad": 1}"#,
            r#"{"k": 2, "n": 1, "kpad": 1, "npad": 1}"#,
            r#"{"k": 1, "n": 1, "kpad": 1}"#,
        ] {
            write_valid();
            fs::write(dir.0.join(format!("{name}.info.json")), bad_info).unwrap();
            assert!(HostGroup::open(&dir.0, name).is_err(), "accepted bad info: {bad_info}");
        }

        for bad_scales in [
            r#"{"inv": 1.0, "off": 0.0, "clip": 1.0, "in_scale": [1.0, 2.0]}"#,
            r#"{"inv": 1.0, "off": 0.0, "clip": 1.0, "in_scale": [1.0], "bias": [1.0, 2.0]}"#,
            r#"{"inv": 1.0, "off": 0.0, "clip": 1.0, "in_scale": [1.0], "bias": 1.0}"#,
            r#"{"inv": NaN, "off": 0.0, "clip": 1.0, "in_scale": [1.0]}"#,
        ] {
            write_valid();
            fs::write(dir.0.join(format!("{name}.scales.json")), bad_scales).unwrap();
            assert!(HostGroup::open(&dir.0, name).is_err(), "accepted bad scales: {bad_scales}");
        }

        write_valid();
        fs::write(dir.0.join(format!("{name}.q.i8")), [1u8, 2]).unwrap();
        assert!(HostGroup::open(&dir.0, name).is_err());

        write_valid();
        fs::write(dir.0.join(format!("{name}.S.f32")), [0u8; 3]).unwrap();
        assert!(HostGroup::open(&dir.0, name).is_err());

        write_valid();
        fs::write(dir.0.join(format!("{name}.B.f32")), [0u8; 8]).unwrap();
        assert!(HostGroup::open(&dir.0, name).is_err());
    }
}
