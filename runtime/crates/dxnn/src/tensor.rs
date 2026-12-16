// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Tensor encodings and the host-side packing into device activation memory.
//!
//! Logical (raw) tensors use the shape from the model. Encoded tensors put channels last
//! when the model asks for a transpose and pad each channel row to the 64-byte device
//! alignment. FP32 tensors are `ALIGNED`. RGB image inputs are UINT8: `PRE_IM2COL` pads each
//! image row to the alignment, `PRE_FORMATTER` holds the packed `[H][W][3]` bytes unchanged
//! (the stem's formatter does the rest on the device).
//!
//! An NPU input fed by a CPU `Cast` group (a uint8 model input) is `FORMATTED`: INT8 encoded
//! with scale 1 and bias -128, so the host writes the device's own INT8 input values. Its bytes
//! sit in blocks of 64 channels: byte `((c / 64) * rows + r) * 64 + c % 64` holds row `r`,
//! channel `c` ([`Tensor::blocked`]).

use crate::json::Json;
use crate::{Error, Result, require};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    U8,
    /// A `FORMATTED` INT8 input: the device's own quantized values, one byte each.
    I8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<u32>,
    /// Byte offset and size of the encoded tensor in its activation region.
    pub offset: u32,
    pub bytes: u32,
    pub batch: usize,
    pub rows: usize,
    pub channels: usize,
    /// Encoded bytes per row.
    pub stride: usize,
    pub dtype: DType,
    pub transpose: bool,
    /// `FORMATTED` layout: rows interleaved in blocks of 64 channels (see the module notes).
    pub blocked: bool,
}

#[cfg(test)]
fn align64(n: usize) -> usize {
    n.div_ceil(64) * 64
}

/// Largest channel alignment accepted. DX-COM 2.5.1 writes 64, and 16 for narrow outputs.
pub const MAX_ALIGN_UNIT: u32 = 64;

impl Tensor {
    pub fn elements(&self) -> usize {
        self.batch * self.rows * self.channels
    }

    pub fn element_bytes(&self) -> usize {
        match self.dtype {
            DType::F32 => 4,
            DType::U8 | DType::I8 => 1,
        }
    }

    pub fn logical_bytes(&self) -> usize {
        self.elements() * self.element_bytes()
    }

    fn check(&self, raw: usize, dma: usize) -> Result<()> {
        if raw != self.logical_bytes() || dma < self.offset as usize + self.bytes as usize {
            return Err(Error::invalid(format!("tensor size mismatch: {}", self.name)));
        }
        Ok(())
    }

    fn width(&self) -> usize {
        self.channels * self.element_bytes()
    }

    pub fn plain(&self) -> bool {
        (!self.transpose || self.rows == 1) && self.stride == self.width()
    }

    /// Encoded byte index of logical element (`row`, `channel`) in a [`Tensor::blocked`] tensor.
    pub fn blocked_index(&self, row: usize, channel: usize) -> usize {
        ((channel / 64) * self.rows + row) * 64 + channel % 64
    }

    /// Logical byte index of (`row`, `channel`): channel-major when transposed.
    fn logical_index(&self, row: usize, channel: usize) -> usize {
        if self.transpose { channel * self.rows + row } else { row * self.channels + channel }
    }

    /// Encode a logical tensor into `dma` at this tensor's offset.
    pub fn pack(&self, raw: &[u8], dma: &mut [u8]) -> Result<()> {
        self.check(raw.len(), dma.len())?;
        let region = &mut dma[self.offset as usize..self.offset as usize + self.bytes as usize];
        if self.blocked {
            for r in 0..self.rows {
                for c in 0..self.channels {
                    region[self.blocked_index(r, c)] = raw[self.logical_index(r, c)];
                }
            }
            return Ok(());
        }
        if self.plain() {
            region.copy_from_slice(raw);
            return Ok(());
        }
        let (width, plane) = (self.width(), self.rows * self.width());
        for (n, encoded) in region.chunks_exact_mut(self.rows * self.stride).enumerate() {
            let raw = &raw[n * plane..(n + 1) * plane];
            if self.transpose && self.rows > 1 {
                if aligned(raw) && aligned(encoded) {
                    transpose_in(
                        bytemuck::cast_slice(raw),
                        bytemuck::cast_slice_mut(encoded),
                        self.rows,
                        self.channels,
                        self.stride / 4,
                    );
                } else {
                    let mut src = raw.to_vec();
                    transpose_bytes(&mut src, encoded, self.rows, self.channels, self.stride, true);
                    for row in encoded.chunks_exact_mut(self.stride) {
                        row[width..].fill(0);
                    }
                }
            } else {
                for (row, src) in encoded.chunks_exact_mut(self.stride).zip(raw.chunks_exact(width)) {
                    row[..width].copy_from_slice(src);
                    row[width..].fill(0);
                }
            }
        }
        Ok(())
    }

    /// Decode this tensor from `dma` into a logical tensor.
    pub fn unpack(&self, dma: &[u8], raw: &mut [u8]) -> Result<()> {
        self.check(raw.len(), dma.len())?;
        let region = &dma[self.offset as usize..self.offset as usize + self.bytes as usize];
        if self.blocked {
            for r in 0..self.rows {
                for c in 0..self.channels {
                    raw[self.logical_index(r, c)] = region[self.blocked_index(r, c)];
                }
            }
            return Ok(());
        }
        if self.plain() {
            raw.copy_from_slice(region);
            return Ok(());
        }
        let (width, plane) = (self.width(), self.rows * self.width());
        for (n, encoded) in region.chunks_exact(self.rows * self.stride).enumerate() {
            let raw = &mut raw[n * plane..(n + 1) * plane];
            if self.transpose && self.rows > 1 {
                if aligned(raw) && aligned(encoded) {
                    transpose_out(
                        bytemuck::cast_slice(encoded),
                        bytemuck::cast_slice_mut(raw),
                        self.rows,
                        self.channels,
                        self.stride / 4,
                    );
                } else {
                    let mut tmp = encoded.to_vec();
                    transpose_bytes(raw, &mut tmp, self.rows, self.channels, self.stride, false);
                }
            } else {
                for (row, dst) in encoded.chunks_exact(self.stride).zip(raw.chunks_exact_mut(width)) {
                    dst.copy_from_slice(&row[..width]);
                }
            }
        }
        Ok(())
    }

    /// Like [`pack`](Self::pack) for one FP32 tensor.
    pub fn pack_f32(&self, raw: &[f32], dma: &mut [u8]) -> Result<()> {
        self.pack(bytemuck::cast_slice(raw), dma)
    }

    /// Like [`unpack`](Self::unpack) for one FP32 tensor.
    pub fn unpack_f32(&self, dma: &[u8], raw: &mut [f32]) -> Result<()> {
        self.unpack(dma, bytemuck::cast_slice_mut(raw))
    }
}

/// Channels per tile: keeps the strided side of a transpose within a few cache lines.
const TILE: usize = 16;

fn aligned(bytes: &[u8]) -> bool {
    bytes.as_ptr().align_offset(4) == 0
}

/// Four consecutive values starting at `at`.
#[inline(always)]
fn quad(src: &[f32], at: usize) -> [f32; 4] {
    src[at..at + 4].try_into().expect("four values")
}

/// 4x4 transpose: `t[k][j] = v[j][k]`.
#[inline(always)]
fn transpose4(v: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    std::array::from_fn(|k| [v[0][k], v[1][k], v[2][k], v[3][k]])
}

/// Channel-first plane (`channels` x `rows`) to channel-last rows of `stride` floats,
/// zeroing each row's padding. Works in 4-row by 4-channel register blocks.
fn transpose_in(src: &[f32], dst: &mut [f32], rows: usize, channels: usize, stride: usize) {
    let quads = channels / 4 * 4;
    for c0 in (0..channels).step_by(TILE) {
        let c1 = (c0 + TILE).min(channels);
        let q1 = c1.min(quads).max(c0);
        let mut blocks = dst.chunks_exact_mut(4 * stride);
        let mut r0 = 0;
        for block in blocks.by_ref() {
            let (a, rest) = block.split_at_mut(stride);
            let (b, rest) = rest.split_at_mut(stride);
            let (c, d) = rest.split_at_mut(stride);
            for ch in (c0..q1).step_by(4) {
                let t = transpose4(std::array::from_fn(|j| quad(src, (ch + j) * rows + r0)));
                a[ch..ch + 4].copy_from_slice(&t[0]);
                b[ch..ch + 4].copy_from_slice(&t[1]);
                c[ch..ch + 4].copy_from_slice(&t[2]);
                d[ch..ch + 4].copy_from_slice(&t[3]);
            }
            for ch in q1..c1 {
                let v = quad(src, ch * rows + r0);
                (a[ch], b[ch], c[ch], d[ch]) = (v[0], v[1], v[2], v[3]);
            }
            if c1 == channels {
                for row in [a, b, c, d] {
                    row[channels..].fill(0.0);
                }
            }
            r0 += 4;
        }
        for (k, row) in blocks.into_remainder().chunks_exact_mut(stride).enumerate() {
            for ch in c0..c1 {
                row[ch] = src[ch * rows + r0 + k];
            }
            if c1 == channels {
                row[channels..].fill(0.0);
            }
        }
    }
}

/// Inverse of [`transpose_in`] (padding ignored).
fn transpose_out(src: &[f32], dst: &mut [f32], rows: usize, channels: usize, stride: usize) {
    let quads = channels / 4 * 4;
    for c0 in (0..channels).step_by(TILE) {
        let c1 = (c0 + TILE).min(channels);
        let q1 = c1.min(quads).max(c0);
        let mut blocks = src.chunks_exact(4 * stride);
        let mut r0 = 0;
        for block in blocks.by_ref() {
            let (a, rest) = block.split_at(stride);
            let (b, rest) = rest.split_at(stride);
            let (c, d) = rest.split_at(stride);
            for ch in (c0..q1).step_by(4) {
                let t = transpose4([quad(a, ch), quad(b, ch), quad(c, ch), quad(d, ch)]);
                for (j, values) in t.iter().enumerate() {
                    let at = (ch + j) * rows + r0;
                    dst[at..at + 4].copy_from_slice(values);
                }
            }
            for ch in q1..c1 {
                let at = ch * rows + r0;
                dst[at..at + 4].copy_from_slice(&[a[ch], b[ch], c[ch], d[ch]]);
            }
            r0 += 4;
        }
        for (k, row) in blocks.remainder().chunks_exact(stride).enumerate() {
            for ch in c0..c1 {
                dst[ch * rows + r0 + k] = row[ch];
            }
        }
    }
}

/// Unaligned fallback: element-wise 4-byte transpose (`pack` selects the direction).
fn transpose_bytes(raw: &mut [u8], encoded: &mut [u8], rows: usize, channels: usize, stride: usize, pack: bool) {
    for r in 0..rows {
        for c in 0..channels {
            let a = (c * rows + r) * 4;
            let b = r * stride + c * 4;
            if pack {
                encoded[b..b + 4].copy_from_slice(&raw[a..a + 4]);
            } else {
                raw[a..a + 4].copy_from_slice(&encoded[b..b + 4]);
            }
        }
    }
}

/// Parse one tensor description of a region (`INPUT` or `OUTPUT`) of `limit` bytes.
pub fn tensor(j: &Json, region: &str, limit: u32) -> Result<Tensor> {
    let name = j.get("name")?.str()?.to_owned();
    require(
        !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-')),
        "unsupported tensor name",
    )?;
    let dtype = j.get("dtype")?.str()?;
    let layout = j.get("layout")?.str()?;
    let image = region == "INPUT" && dtype == "UINT8" && layout == "PRE_IM2COL";
    let formatter = region == "INPUT" && dtype == "UINT8" && layout == "PRE_FORMATTER";
    let bytes_in = image || formatter;
    let formatted = region == "INPUT"
        && dtype == "FLOAT32"
        && layout == "FORMATTED"
        && j.get("dtype_encoded")?.str()? == "INT8"
        && !j.get("scale")?.is_null()
        && (j.get("scale")?.f64()? - 1.0).abs() < 1e-4
        && j.get("bias")?.f64()? == -128.0;
    // `align_unit` counts elements: every encoded row holds the channels rounded up to it.
    let align_unit = j.get("align_unit")?.u32()?;
    require(
        (bytes_in || formatted || (dtype == "FLOAT32" && layout == "ALIGNED"))
            && (formatted || dtype == j.get("dtype_encoded")?.str()?)
            && align_unit.is_power_of_two()
            && align_unit <= MAX_ALIGN_UNIT
            && (formatted || (j.get("scale")?.is_null() && j.get("bias")?.is_null())),
        &format!("encoding {name}"),
    )?;
    let element = if bytes_in || formatted { 1 } else { 4 };
    let align = |n: usize| n.div_ceil(align_unit as usize) * align_unit as usize;
    let mem = j.get("memory")?;
    let offset = mem.get("offset")?.u32()?;
    let bytes = mem.get("size")?.u32()?;
    require(
        mem.get("name")?.str()? == region
            && mem.get("type")?.str()? == "DRAM"
            && offset.is_multiple_of((align_unit * element).min(64))
            && u64::from(offset) + u64::from(bytes) <= u64::from(limit),
        &format!("extent {name}"),
    )?;
    let mut shape = Vec::new();
    for dim in j.get("shape")?.list()? {
        let d = dim.u32()?;
        require(d != 0, "zero tensor dimension")?;
        shape.push(d);
    }
    require(!shape.is_empty() && shape.len() <= 8, "tensor rank")?;
    let transpose = !j.get("transpose")?.is_null();
    let mut encoded = shape.clone();
    if transpose {
        let transform = j.get("transpose")?.str()?;
        require(
            !bytes_in
                && (transform == "CHANNEL_FIRST_TO_LAST"
                    || (region == "OUTPUT" && transform == "CHANNEL_LAST_TO_FIRST"))
                && encoded.len() >= 3,
            &format!("transpose {name}"),
        )?;
        encoded[1..].rotate_left(1);
    }
    let declared = j.get("shape_encoded")?.list()?;
    require(declared.len() == encoded.len(), "encoded rank")?;
    for (d, &e) in declared.iter().zip(&encoded) {
        require(d.u32()? == e, "encoded shape")?;
    }
    let batch = if encoded.len() > 1 { encoded[0] as usize } else { 1 };
    let (rows, channels, stride);
    if bytes_in {
        require(encoded.len() == 4 && encoded[3] == 3, "expected a packed RGB image")?;
        channels = encoded[2] as usize * encoded[3] as usize;
        stride = if image { align(channels) } else { channels };
        require(stride <= bytes as usize / encoded[1] as usize / batch, "oversize image")?;
        rows = encoded[1] as usize;
    } else {
        channels = *encoded.last().expect("rank checked") as usize;
        require(!formatted || channels.is_multiple_of(64), &format!("blocked channels {name}"))?;
        // The block layout is packed and unpacked for one batch item only.
        require(!formatted || batch == 1, &format!("blocked batch {name}"))?;
        stride = align(channels) * element as usize;
        let mut r = 1usize;
        // Dimensions between batch and channels; none for rank 1 and 2 (rows = 1, as in 3.0).
        for &d in encoded.get(1..encoded.len() - 1).unwrap_or(&[]) {
            require(r <= bytes as usize / d as usize, "oversize tensor")?;
            r *= d as usize;
        }
        rows = r;
    }
    require(
        stride <= bytes as usize / batch / rows && stride * batch * rows == bytes as usize,
        &format!("stride {name}"),
    )?;
    Ok(Tensor {
        name,
        shape,
        offset,
        bytes,
        batch,
        rows,
        channels,
        stride,
        dtype: if bytes_in {
            DType::U8
        } else if formatted {
            DType::I8
        } else {
            DType::F32
        },
        transpose,
        blocked: formatted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(rows: usize, channels: usize, transpose: bool) -> Tensor {
        let stride = align64(channels) * 4;
        Tensor {
            name: "x".into(),
            shape: vec![1, channels as u32, rows as u32],
            offset: 64,
            bytes: (stride * rows) as u32,
            batch: 1,
            rows,
            channels,
            stride,
            dtype: DType::F32,
            transpose,
            blocked: false,
        }
    }

    #[test]
    fn transpose_round_trip_matches_reference_layout() {
        for (rows, channels) in [(1, 5), (4, 4), (6, 3), (8, 70), (13, 17), (64, 130)] {
            let tensor = t(rows, channels, true);
            let raw: Vec<f32> = (0..rows * channels).map(|i| i as f32 + 0.5).collect();
            let mut dma = vec![0xffu8; 64 + tensor.bytes as usize];
            tensor.pack_f32(&raw, &mut dma).unwrap();
            let enc: &[f32] = bytemuck::cast_slice(&dma[64..]);
            for r in 0..rows {
                for c in 0..align64(channels) {
                    let want = if c < channels { if rows == 1 { raw[c] } else { raw[c * rows + r] } } else { 0.0 };
                    assert_eq!(enc[r * tensor.stride / 4 + c].to_bits(), want.to_bits());
                }
            }
            let mut back = vec![0f32; raw.len()];
            tensor.unpack_f32(&dma, &mut back).unwrap();
            assert_eq!(back, raw);
            let mut unaligned = vec![0u8; raw.len() * 4 + 1];
            tensor.unpack(&dma, &mut unaligned[1..]).unwrap();
            assert_eq!(&unaligned[1..], bytemuck::cast_slice::<f32, u8>(&raw));
        }
    }

    fn description(align: u32, channels: u32, size: u32, offset: u32) -> Json {
        Json::parse(&format!(
            r#"{{"name":"y","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":{align},
               "scale":null,"bias":null,"transpose":"CHANNEL_LAST_TO_FIRST",
               "memory":{{"name":"OUTPUT","type":"DRAM","offset":{offset},"size":{size}}},
               "shape":[1,{channels},1,1],"shape_encoded":[1,1,1,{channels}]}}"#
        ))
        .unwrap()
    }

    #[test]
    fn narrow_outputs_use_the_declared_alignment() {
        // DX-COM 2.5.1 declares align_unit 16 for 16- and 64-wide linear outputs.
        let t = tensor(&description(16, 16, 64, 0), "OUTPUT", 576).unwrap();
        assert_eq!((t.channels, t.rows, t.stride), (16, 1, 64));
        let t = tensor(&description(16, 64, 256, 0), "OUTPUT", 384).unwrap();
        assert_eq!((t.channels, t.stride), (64, 256));
        let t = tensor(&description(16, 20, 128, 64), "OUTPUT", 192).unwrap();
        assert_eq!(t.stride, 128);
        assert!(tensor(&description(64, 16, 256, 0), "OUTPUT", 576).is_ok());
        // The declared size must match the alignment, and units must be powers of two <= 64.
        assert!(tensor(&description(64, 16, 64, 0), "OUTPUT", 576).is_err());
        assert!(tensor(&description(48, 16, 192, 0), "OUTPUT", 576).is_err());
        assert!(tensor(&description(128, 16, 512, 0), "OUTPUT", 576).is_err());
        assert!(tensor(&description(16, 16, 64, 32), "OUTPUT", 576).is_err());
    }

    fn rgb(layout: &str, h: u32, w: u32, size: u32) -> Json {
        Json::parse(&format!(
            r#"{{"name":"x","dtype":"UINT8","dtype_encoded":"UINT8","layout":"{layout}","align_unit":64,
               "scale":null,"bias":null,"transpose":null,
               "memory":{{"name":"INPUT","type":"DRAM","offset":0,"size":{size}}},
               "shape":[1,{h},{w},3],"shape_encoded":[1,{h},{w},3]}}"#
        ))
        .unwrap()
    }

    #[test]
    fn pre_formatter_images_are_copied_unchanged() {
        // DX-COM 2.5.1 stems and the dx-open-compiler `cnn --rgb` stems: 32 x 32 x 3 in 3072 bytes.
        let t = tensor(&rgb("PRE_FORMATTER", 32, 32, 3072), "INPUT", 3072).unwrap();
        assert_eq!((t.dtype, t.rows, t.channels, t.stride, t.logical_bytes()), (DType::U8, 32, 96, 96, 3072));
        let raw: Vec<u8> = (0..3072).map(|i| (i * 7 % 251) as u8).collect();
        let mut dma = vec![0xffu8; 3072];
        t.pack(&raw, &mut dma).unwrap();
        assert_eq!(dma, raw);
        // A padded size is not a packed image, and outputs never take this layout.
        assert!(tensor(&rgb("PRE_FORMATTER", 32, 32, 4096), "INPUT", 4096).is_err());
        assert!(tensor(&rgb("PRE_FORMATTER", 32, 32, 3072), "OUTPUT", 3072).is_err());
        // PRE_IM2COL keeps its 64-byte row padding (224 x 3 = 672 -> 704).
        let t = tensor(&rgb("PRE_IM2COL", 224, 224, 157_696), "INPUT", 157_696).unwrap();
        assert_eq!((t.rows, t.channels, t.stride), (224, 672, 704));
    }

    #[test]
    fn formatted_int8_inputs_use_channel_blocks() {
        let d = r#"{"name":"xf","dtype":"FLOAT32","dtype_encoded":"INT8","layout":"FORMATTED","align_unit":64,
            "scale":0.9999847412109375,"bias":-128.0,"transpose":"CHANNEL_FIRST_TO_LAST",
            "memory":{"name":"INPUT","type":"DRAM","offset":0,"size":16384},
            "shape":[1,128,1,128],"shape_encoded":[1,1,128,128]}"#;
        let t = tensor(&Json::parse(d).unwrap(), "INPUT", 16384).unwrap();
        assert_eq!((t.dtype, t.blocked, t.rows, t.channels, t.stride), (DType::I8, true, 128, 128, 128));
        let raw: Vec<u8> = (0..t.logical_bytes()).map(|i| (i * 7 % 251) as u8).collect();
        let mut dma = vec![0u8; t.bytes as usize];
        t.pack(&raw, &mut dma).unwrap();
        // channel 70 of row 3: block 1, row 3, lane 6 (raw is channel-major: 70 * 128 + 3)
        assert_eq!(dma[(128 + 3) * 64 + 6], raw[70 * 128 + 3]);
        let mut back = vec![0u8; raw.len()];
        t.unpack(&dma, &mut back).unwrap();
        assert_eq!(back, raw);
        for bad in [d.replace("-128.0", "-127.0"), d.replace("0.9999847412109375", "0.5")] {
            assert!(tensor(&Json::parse(&bad).unwrap(), "INPUT", 16384).is_err());
        }
    }

    #[test]
    fn row_padding_is_zeroed() {
        let tensor = t(3, 10, false);
        let raw = vec![1.0f32; 30];
        let mut dma = vec![0xffu8; 64 + tensor.bytes as usize];
        tensor.pack_f32(&raw, &mut dma).unwrap();
        let enc: &[f32] = bytemuck::cast_slice(&dma[64..]);
        assert!(enc.chunks(64).all(|row| row[..10].iter().all(|&x| x == 1.0) && row[10..].iter().all(|&x| x == 0.0)));
        assert!(tensor.pack_f32(&raw[1..], &mut dma).is_err());
    }
}
