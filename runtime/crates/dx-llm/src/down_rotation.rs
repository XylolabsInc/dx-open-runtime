// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The on-NPU `down` rotation of version-3 packs (dx-open-compiler `qwen3_plus.py build --rotate-down`).
//!
//! Per layer the host splits the SwiGLU product `x` into two INT8 planes, `v = x * (127 / max|x|)`,
//! `hi = rint(v)` in [-127, 127] and `lo = rint(256 (v - hi))` in [-128, 127], and sends each plane as the
//! FP32 values that the device's input conversion turns back into exactly those codes. The rotation
//! graphs (W2 weights that hold Walsh-Hadamard blocks exactly) return `y = S q + B` per plane, and the
//! host writes `((y_hi - B) + (y_lo - B) / 256) * (max|x| * (inv / 127))` over the product, which
//! `mlp_out` then reads as before. `B` is a graph's output for code 0, read once from the device. The
//! compiler emulates the same FP32 steps (`plane_codes`, `DownRotation`), so the host side matches it
//! bit for bit; the rotation's signs live in the `up` rows, so the host applies none.
//!
//! A NaN channel is not reported: `max|x|` skips it and it is sent as code 0, as the host's other
//! per-token gains skip NaN when they take a maximum.

use crate::quant::{INPUT_INV, INPUT_OFF, device_input_q};
use crate::{Error, Result, Timing, ms};
use dx_pack::DownRotation;
use dx_rt::{DType, Model, Session};
use std::time::Instant;

/// The low plane carries 256 times the high plane's rounding residual.
const PLANE_SCALE: f32 = 256.0;

/// FP32 inputs that the device converts to each INT8 code, index `q + 128`: `(q - off) / inv`, the
/// centre of the code's interval.
pub(crate) fn plane_inputs(inv: f64, off: f64) -> [f32; 256] {
    std::array::from_fn(|i| ((i as f64 - 128.0 - off) / inv) as f32)
}

/// The two planes of `x` as device inputs (see the module notes). Returns max|x|.
pub(crate) fn encode_planes(x: &[f32], lut: &[f32; 256], hi: &mut [f32], lo: &mut [f32]) -> f32 {
    let absmax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let r = if absmax > 0.0 { 127.0 / absmax } else { 0.0 };
    for ((&value, h), l) in x.iter().zip(hi.iter_mut()).zip(lo.iter_mut()) {
        let v = value * r;
        let q_hi = v.round_ties_even().clamp(-127.0, 127.0);
        let q_lo = ((v - q_hi) * PLANE_SCALE).round_ties_even().clamp(-128.0, 127.0);
        *h = lut[(q_hi as i32 + 128) as usize];
        *l = lut[(q_lo as i32 + 128) as usize];
    }
    absmax
}

/// `out = ((y_hi - b) + (y_lo - b) / 256) * c`.
pub(crate) fn combine_planes(y_hi: &[f32], y_lo: &[f32], bias: &[f32], c: f32, out: &mut [f32]) {
    for (((o, &h), &l), &b) in out.iter_mut().zip(y_hi).zip(y_lo).zip(bias) {
        *o = ((h - b) + (l - b) * (1.0 / PLANE_SCALE)) * c;
    }
}

/// One rotation graph call over FFN channels `start..start + width`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Chunk {
    pub graph: usize,
    pub start: usize,
    pub width: usize,
}

/// A loaded [`DownRotation`]: the graphs sit in session slots `first..first + names.len()`.
#[derive(Debug)]
pub(crate) struct DownRot {
    lut: [f32; 256],
    scale: f32,
    pub(crate) layers: Vec<Vec<Chunk>>,
    /// Graph file stems in slot order, and their widths.
    pub(crate) names: Vec<String>,
    pub(crate) widths: Vec<usize>,
    pub(crate) first: usize,
    bias: Vec<Option<Vec<f32>>>,
    hi: Vec<f32>,
    lo: Vec<f32>,
    y_hi: Vec<f32>,
    y_lo: Vec<f32>,
}

impl DownRot {
    /// Lay out `rotation` for `layers` decoder layers of `ffn` channels with its graphs from slot `first`.
    pub(crate) fn new(rotation: &DownRotation, layers: usize, ffn: usize, first: usize) -> Result<Self> {
        let bad = |what: String| Err(Error::invalid(format!("quant.json down_rotation: {what}")));
        if rotation.layers.len() != layers {
            return bad(format!("{} layers for a {layers}-layer model", rotation.layers.len()));
        }
        let lut = plane_inputs(rotation.inv, rotation.off);
        // A nearby inv can still return every code and only get the output scale wrong, so compare both.
        let codes_survive = (0..256).all(|i| i32::from(device_input_q(lut[i]) as i8) == i as i32 - 128);
        if (rotation.inv as f32, rotation.off as f32) != (INPUT_INV, INPUT_OFF) || !codes_survive {
            return bad(format!(
                "inv {} off {} are not the device's input conversion ({INPUT_INV}, {INPUT_OFF})",
                rotation.inv, rotation.off
            ));
        }
        let names: Vec<String> = rotation.graph_widths.keys().cloned().collect();
        let widths: Vec<usize> = names.iter().map(|n| rotation.graph_widths[n]).collect();
        let mut plan = Vec::with_capacity(layers);
        for (i, layer) in rotation.layers.iter().enumerate() {
            let mut chunks = Vec::with_capacity(layer.graphs.len());
            let mut start = 0;
            for g in &layer.graphs {
                let Ok(slot) = names.binary_search(g) else { return bad(format!("layer {i}: unknown graph {g}")) };
                chunks.push(Chunk { graph: first + slot, start, width: widths[slot] });
                start += widths[slot];
            }
            if !chunks.is_empty() && start != ffn {
                return bad(format!("layer {i}: graphs cover {start} of {ffn} FFN channels"));
            }
            plan.push(chunks);
        }
        let widest = widths.iter().copied().max().unwrap_or(0);
        Ok(Self {
            lut,
            scale: rotation.inv as f32 / 127.0,
            layers: plan,
            bias: vec![None; names.len()],
            names,
            widths,
            first,
            hi: vec![0.0; ffn],
            lo: vec![0.0; ffn],
            y_hi: vec![0.0; widest],
            y_lo: vec![0.0; widest],
        })
    }

    /// Each rotation graph of a session's `models` has one FP32 input and one FP32 output, both exactly
    /// as wide as `quant.json` says.
    pub(crate) fn check_graphs(&self, models: &[Model]) -> Result<()> {
        for (slot, (name, &width)) in self.names.iter().zip(&self.widths).enumerate() {
            let fits = models.get(self.first + slot).is_some_and(|m| {
                let vector = |t: &dx_rt::Tensor| t.dtype == DType::F32 && t.elements() == width;
                m.inputs.len() == 1 && m.outputs.len() == 1 && vector(&m.inputs[0]) && vector(&m.outputs[0])
            });
            if !fits {
                return Err(Error::invalid(format!(
                    "rotation graph {name} does not take and return {width} FP32 values, as quant.json declares"
                )));
            }
        }
        Ok(())
    }

    /// Rotate layer `layer`'s SwiGLU product in place on the device: two calls per chunk (one per plane),
    /// plus one call per graph the first time it runs (its output for code 0, outside `timing`).
    pub(crate) fn rotate(
        &mut self,
        session: &mut Session,
        layer: usize,
        product: &mut [f32],
        timing: &mut Timing,
    ) -> Result<()> {
        if self.layers[layer].is_empty() {
            return Ok(());
        }
        let absmax = encode_planes(product, &self.lut, &mut self.hi, &mut self.lo);
        let c = absmax * self.scale;
        for &Chunk { graph, start, width } in &self.layers[layer] {
            let slot = graph - self.first;
            if self.bias[slot].is_none() {
                let zero = vec![self.lut[128]; width];
                let mut b = vec![0.0; width];
                run(session, graph, &zero, &mut b, None)?;
                self.bias[slot] = Some(b);
            }
            let bias = self.bias[slot].as_deref().expect("bias read above");
            run(session, graph, &self.hi[start..start + width], &mut self.y_hi[..width], Some(timing))?;
            run(session, graph, &self.lo[start..start + width], &mut self.y_lo[..width], Some(timing))?;
            combine_planes(&self.y_hi[..width], &self.y_lo[..width], bias, c, &mut product[start..start + width]);
        }
        Ok(())
    }
}

fn run(session: &mut Session, graph: usize, input: &[f32], out: &mut [f32], timing: Option<&mut Timing>) -> Result<()> {
    let start = Instant::now();
    let (r, ()) =
        session.run_f32_with(graph, |dst| dst.copy_from_slice(input), |y| out.copy_from_slice(&y[..out.len()]))?;
    if let Some(t) = timing {
        t.runtime += ms(start);
        t.device += f64::from(r.inf_time) / 1000.0;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::device_input_q;
    use dx_pack::DownRotationLayer;
    use std::collections::BTreeMap;

    // Golden values from dx-open-compiler tools/llm/qwen3_plus.py (plane_codes, plane_inputs and the
    // DownRotation combination), FP32 bit patterns.
    const X_A: [u32; 16] = [
        0x42fe0000, 0x40200000, 0xc0600000, 0x3b000000, 0x3f80c000, 0xc2fd8000, 0x0, 0x80000000, 0x3cc98c5f,
        0x40bf3278, 0xc0af72bf, 0xc18e7ea4, 0xc1117ea1, 0xc19ea9d8, 0x3f99f7b6, 0x41d66f37,
    ];
    const HI_A: [i32; 16] = [127, 2, -4, 0, 1, -127, 0, 0, 0, 6, -5, -18, -9, -20, 1, 27];
    const LO_A: [i32; 16] = [0, 127, 127, 0, 2, 64, 0, 0, 6, -6, -124, 48, -24, 43, 52, -50];
    const ABSMAX_A: u32 = 0x42fe0000;
    const YH_A: [u32; 16] = [
        0x3ea9ac45, 0x3e43f007, 0xc06b35f2, 0x3e69e71d, 0x40827272, 0xc09486a1, 0x40250061, 0x3eb753ea, 0xbff6531b,
        0x40c00a3d, 0x40125a97, 0xc0664373, 0x3e64e9f2, 0x3fdd72e5, 0xbf10fc13, 0x40031e68,
    ];
    const YL_A: [u32; 16] = [
        0xbe4c5759, 0x40001c8d, 0x408a1922, 0xc001ba27, 0x3f1c02ad, 0xbfb1e8fd, 0x3ec37bfa, 0xc063f0fc, 0xbfde73aa,
        0xbf16adb3, 0x402c900b, 0x405be1f4, 0xc07e1e0a, 0xc0189243, 0x3ff86932, 0xc0bf45b5,
    ];
    const B_A: [u32; 16] = [
        0xbdbdb6e1, 0xbc9f6518, 0x3e80b7e5, 0x3e0d309f, 0xbd8606d0, 0xbd96f7fc, 0xbd4cf5c7, 0x3e9c0269, 0xbdaf51ab,
        0xbd78c665, 0x3d906ba5, 0xbcc5decc, 0xbd219d80, 0xbe642934, 0xbb1703a2, 0xbdb5b0dd,
    ];
    const OUT_A: [u32; 16] = [
        0x42580983, 0x41df118d, 0xc3f94d91, 0x41277293, 0x44041b00, 0xc411c1f8, 0x43a7a6e3, 0x409c126a, 0xc36b4461,
        0x44412839, 0x438df039, 0xc3e2f589, 0x41fc9944, 0x4377e991, 0xc28de4a4, 0x4386cb37,
    ];
    const X_B: [u32; 16] = [
        0xbf136372, 0xbf03c25e, 0x3d21f521, 0x3e553ec8, 0x3dcdaade, 0xbf8563a7, 0xbbcf86c2, 0x3edcc788, 0xbf0157d3,
        0xbe50b3cf, 0xc0afc31d, 0xbf133844, 0xbfe432dd, 0xbf11bbfd, 0xbf3503e7, 0x3e786aba,
    ];
    const HI_B: [i32; 16] = [-13, -12, 1, 5, 2, -24, 0, 10, -12, -5, -127, -13, -41, -13, -16, 6];
    const LO_B: [i32; 16] = [-80, 25, -22, -47, 82, -24, -37, -8, 81, 74, 0, -76, -57, -42, -89, -100];
    const ABSMAX_B: u32 = 0x40afc31d;
    const YH_B: [u32; 16] = [
        0x405fe583, 0x3ffac936, 0xbd94569f, 0x40005444, 0xbf828289, 0x404a021d, 0xbc84b319, 0x3fe004d2, 0xc077d9fc,
        0x3f852009, 0xc0a2114e, 0xc0c3643f, 0xbf69d697, 0xc02cc93e, 0x3efbfc2f, 0x40d77f24,
    ];
    const YL_B: [u32; 16] = [
        0xc01fb0dc, 0xbfef9826, 0x3f1dc00f, 0x3fbd512e, 0xbf077ad8, 0xbf1e278d, 0x4006df76, 0x3fc7a500, 0xc046773c,
        0xbe733eb9, 0x3dd8cd6a, 0xc04a7607, 0x3f478e72, 0xc024ba47, 0x403aa306, 0x3f140763,
    ];
    const B_B: [u32; 16] = [
        0x3c9251db, 0xbdf215d1, 0xbcc25491, 0xbecc91b8, 0xbe67b656, 0x3d949e83, 0xbed9f71c, 0x3e2d62ab, 0xbeb2ccdf,
        0x3e1afae4, 0xbe2d2865, 0x3e1f8991, 0x3cd68ceb, 0xbe9d5f35, 0x3e7fd35f, 0x3e93a17d,
    ];
    const OUT_B: [u32; 16] = [
        0x41991a4d, 0x4136ae9a, 0xbe82756d, 0x4154cd9a, 0xc08c3148, 0x4187eab1, 0x401402c8, 0x410bf2da, 0xc19be773,
        0x409c8b03, 0xc1d7e85f, 0xc20a660b, 0xc0a54738, 0xc153da8c, 0x3fb26365, 0x420e32fb,
    ];
    const LUT: [u32; 256] = [
        0xbf800001, 0xbf7dfdfe, 0xbf7bfbfa, 0xbf79f9f6, 0xbf77f7f2, 0xbf75f5ee, 0xbf73f3ea, 0xbf71f1e6, 0xbf6fefe2,
        0xbf6dedde, 0xbf6bebda, 0xbf69e9d6, 0xbf67e7d2, 0xbf65e5ce, 0xbf63e3ca, 0xbf61e1c6, 0xbf5fdfc2, 0xbf5dddbe,
        0xbf5bdbba, 0xbf59d9b6, 0xbf57d7b2, 0xbf55d5ae, 0xbf53d3a9, 0xbf51d1a5, 0xbf4fcfa1, 0xbf4dcd9d, 0xbf4bcb99,
        0xbf49c995, 0xbf47c791, 0xbf45c58d, 0xbf43c389, 0xbf41c185, 0xbf3fbf81, 0xbf3dbd7d, 0xbf3bbb79, 0xbf39b975,
        0xbf37b771, 0xbf35b56d, 0xbf33b369, 0xbf31b165, 0xbf2faf61, 0xbf2dad5d, 0xbf2bab59, 0xbf29a955, 0xbf27a751,
        0xbf25a54d, 0xbf23a349, 0xbf21a145, 0xbf1f9f41, 0xbf1d9d3d, 0xbf1b9b39, 0xbf199935, 0xbf179731, 0xbf15952d,
        0xbf139329, 0xbf119125, 0xbf0f8f21, 0xbf0d8d1d, 0xbf0b8b19, 0xbf098915, 0xbf078711, 0xbf05850d, 0xbf038309,
        0xbf018105, 0xbefefe01, 0xbefaf9f9, 0xbef6f5f1, 0xbef2f1e9, 0xbeeeede1, 0xbeeae9d9, 0xbee6e5d1, 0xbee2e1c9,
        0xbededdc1, 0xbedad9b9, 0xbed6d5b1, 0xbed2d1a8, 0xbececda0, 0xbecac998, 0xbec6c590, 0xbec2c188, 0xbebebd80,
        0xbebab978, 0xbeb6b570, 0xbeb2b168, 0xbeaead60, 0xbeaaa958, 0xbea6a550, 0xbea2a148, 0xbe9e9d40, 0xbe9a9938,
        0xbe969530, 0xbe929128, 0xbe8e8d20, 0xbe8a8918, 0xbe868510, 0xbe828108, 0xbe7cf9ff, 0xbe74f1ef, 0xbe6ce9df,
        0xbe64e1cf, 0xbe5cd9bf, 0xbe54d1af, 0xbe4cc99e, 0xbe44c18e, 0xbe3cb97e, 0xbe34b16e, 0xbe2ca95e, 0xbe24a14e,
        0xbe1c993e, 0xbe14912e, 0xbe0c891e, 0xbe04810e, 0xbdf8f1fb, 0xbde8e1db, 0xbdd8d1bb, 0xbdc8c19a, 0xbdb8b17a,
        0xbda8a15a, 0xbd98913a, 0xbd88811a, 0xbd70e1f3, 0xbd50c1b2, 0xbd30a172, 0xbd108132, 0xbce0c1e3, 0xbca08162,
        0xbc4081c2, 0xbb800182, 0x3b810082, 0x3c410142, 0x3ca0c122, 0x3ce101a3, 0x3d10a112, 0x3d30c152, 0x3d50e192,
        0x3d7101d3, 0x3d88910a, 0x3d98a12a, 0x3da8b14a, 0x3db8c16a, 0x3dc8d18a, 0x3dd8e1ab, 0x3de8f1cb, 0x3df901eb,
        0x3e048906, 0x3e0c9116, 0x3e149926, 0x3e1ca136, 0x3e24a946, 0x3e2cb156, 0x3e34b966, 0x3e3cc176, 0x3e44c986,
        0x3e4cd196, 0x3e54d9a7, 0x3e5ce1b7, 0x3e64e9c7, 0x3e6cf1d7, 0x3e74f9e7, 0x3e7d01f7, 0x3e828504, 0x3e86890c,
        0x3e8a8d14, 0x3e8e911c, 0x3e929524, 0x3e96992c, 0x3e9a9d34, 0x3e9ea13c, 0x3ea2a544, 0x3ea6a94c, 0x3eaaad54,
        0x3eaeb15c, 0x3eb2b564, 0x3eb6b96c, 0x3ebabd74, 0x3ebec17c, 0x3ec2c584, 0x3ec6c98c, 0x3ecacd94, 0x3eced19c,
        0x3ed2d5a4, 0x3ed6d9ad, 0x3edaddb5, 0x3edee1bd, 0x3ee2e5c5, 0x3ee6e9cd, 0x3eeaedd5, 0x3eeef1dd, 0x3ef2f5e5,
        0x3ef6f9ed, 0x3efafdf5, 0x3eff01fd, 0x3f018303, 0x3f038507, 0x3f05870b, 0x3f07890f, 0x3f098b13, 0x3f0b8d17,
        0x3f0d8f1b, 0x3f0f911f, 0x3f119323, 0x3f139527, 0x3f15972b, 0x3f17992f, 0x3f199b33, 0x3f1b9d37, 0x3f1d9f3b,
        0x3f1fa13f, 0x3f21a343, 0x3f23a547, 0x3f25a74b, 0x3f27a94f, 0x3f29ab53, 0x3f2bad57, 0x3f2daf5b, 0x3f2fb15f,
        0x3f31b363, 0x3f33b567, 0x3f35b76b, 0x3f37b96f, 0x3f39bb73, 0x3f3bbd77, 0x3f3dbf7b, 0x3f3fc17f, 0x3f41c383,
        0x3f43c587, 0x3f45c78b, 0x3f47c98f, 0x3f49cb93, 0x3f4bcd97, 0x3f4dcf9b, 0x3f4fd19f, 0x3f51d3a3, 0x3f53d5a7,
        0x3f55d7ac, 0x3f57d9b0, 0x3f59dbb4, 0x3f5bddb8, 0x3f5ddfbc, 0x3f5fe1c0, 0x3f61e3c4, 0x3f63e5c8, 0x3f65e7cc,
        0x3f67e9d0, 0x3f69ebd4, 0x3f6bedd8, 0x3f6defdc, 0x3f6ff1e0, 0x3f71f3e4, 0x3f73f5e8, 0x3f75f7ec, 0x3f77f9f0,
        0x3f79fbf4, 0x3f7bfdf8, 0x3f7dfffc, 0x3f800100,
    ];

    const INV: f64 = 127.498046875;
    const OFF: f64 = -0.5019378662109375;

    fn f(bits: &[u32]) -> Vec<f32> {
        bits.iter().map(|&b| f32::from_bits(b)).collect()
    }

    #[test]
    fn plane_inputs_survive_the_device_conversion() {
        let lut = plane_inputs(INV, OFF);
        assert_eq!(lut.map(f32::to_bits).to_vec(), LUT.to_vec());
        for (i, &x) in lut.iter().enumerate() {
            assert_eq!(i32::from(device_input_q(x) as i8), i as i32 - 128, "code {}", i as i32 - 128);
        }
    }

    #[test]
    fn planes_and_combination_match_the_compiler() {
        let lut = plane_inputs(INV, OFF);
        let code = |x: f32| lut.iter().position(|&v| v == x).expect("a code") as i32 - 128;
        for (x, hi, lo, absmax, yh, yl, b, out) in [
            (&X_A, &HI_A, &LO_A, ABSMAX_A, &YH_A, &YL_A, &B_A, &OUT_A),
            (&X_B, &HI_B, &LO_B, ABSMAX_B, &YH_B, &YL_B, &B_B, &OUT_B),
        ] {
            let x = f(x);
            let (mut h, mut l) = (vec![0.0; x.len()], vec![0.0; x.len()]);
            let m = encode_planes(&x, &lut, &mut h, &mut l);
            assert_eq!(m.to_bits(), absmax);
            assert_eq!(h.iter().map(|&v| code(v)).collect::<Vec<_>>(), hi.to_vec());
            assert_eq!(l.iter().map(|&v| code(v)).collect::<Vec<_>>(), lo.to_vec());
            let mut o = vec![0.0; x.len()];
            combine_planes(&f(yh), &f(yl), &f(b), m * (INV as f32 / 127.0), &mut o);
            assert_eq!(o.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), out.to_vec());
        }
    }

    #[test]
    fn zero_rows_encode_as_code_zero() {
        let lut = plane_inputs(INV, OFF);
        let (mut h, mut l) = (vec![1.0; 4], vec![1.0; 4]);
        assert_eq!(encode_planes(&[0.0; 4], &lut, &mut h, &mut l), 0.0);
        assert!(h.iter().chain(&l).all(|&v| v == lut[128]));
    }

    fn rotation(layers: Vec<(usize, Vec<&str>)>) -> DownRotation {
        DownRotation {
            version: 1,
            planes: 2,
            plane_scale: 256.0,
            inv: INV,
            off: OFF,
            graph_widths: BTreeMap::from([("rot1536_b0512".to_owned(), 1536), ("rot2048_b0512".to_owned(), 2048)]),
            layers: layers
                .into_iter()
                .map(|(block, g)| DownRotationLayer { block, graphs: g.into_iter().map(str::to_owned).collect() })
                .collect(),
        }
    }

    #[test]
    fn chunks_cover_the_ffn_in_order() {
        let r = rotation(vec![(512, vec!["rot2048_b0512", "rot2048_b0512", "rot1536_b0512"]), (0, vec![])]);
        let d = DownRot::new(&r, 2, 5632, 40).unwrap();
        assert_eq!(d.names, ["rot1536_b0512", "rot2048_b0512"]);
        assert_eq!(
            d.layers[0],
            [
                Chunk { graph: 41, start: 0, width: 2048 },
                Chunk { graph: 41, start: 2048, width: 2048 },
                Chunk { graph: 40, start: 4096, width: 1536 }
            ]
        );
        assert!(d.layers[1].is_empty());
        let short = DownRot::new(&r, 2, 6144, 40).unwrap_err();
        assert!(short.message.contains("cover 5632 of 6144"), "{}", short.message);
        assert!(DownRot::new(&r, 3, 5632, 40).unwrap_err().message.contains("2 layers for a 3-layer model"));
        for (inv, off) in [(127.0, OFF), (INV, 0.5), (INV * 2.0, OFF)] {
            let other = DownRotation { inv, off, ..r.clone() };
            assert!(DownRot::new(&other, 2, 5632, 40).unwrap_err().message.contains("input conversion"), "{inv} {off}");
        }
    }
}
