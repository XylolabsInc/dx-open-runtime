// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Explicit comparison modes. Replay sends every graph to dxcc-sim.
//! Hybrid keeps only packed projections in the graph bank.

use super::*;
use crate::kernels::{f16, sigmoid};
use std::io::Write;
use std::process::{Command, Stdio};

pub(super) fn run(p: &Plan, x: &Input, sim: Option<&Path>, hybrid: bool) -> Result<Output> {
    check(hybrid || sim.is_some(), "replay requires a simulator or --hybrid")?;
    let mut arena = vec![0u8; p.arena as usize];
    let workspace = p.meta.workspace * 4;
    fs::File::open(&p.tables).map_err(io)?.read_exact(&mut arena[workspace..]).map_err(io)?;
    let at = p.meta.input * 4;
    arena[at..at + x.features.len()].copy_from_slice(&x.features);
    let mut indices = vec![0; p.paths.len()];
    let mut paths = vec![];
    for (i, path) in p.paths.iter().enumerate() {
        if !hybrid || p.meta.graphs[i].kind == "linear" {
            indices[i] = paths.len();
            paths.push(path);
        }
    }
    let mut child = sim
        .map(|bin| {
            Command::new(bin)
                .arg("stream")
                .args(&paths)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .map_err(io)
        })
        .transpose()?;
    let mut device =
        if child.is_none() { Some(SessionPlan::open(&paths)?.load(dx_rt::Submission::Automatic, 0)?) } else { None };
    let result = dispatch(&p.meta, &p.steps, &x.ids, |call, read| {
        let g = &p.meta.graphs[call.graph];
        let at = call.input as usize;
        let end = at + g.input * 4;
        let input = &arena[at..end];
        let weight = call.row.map_or(&[][..], |r| &arena[r as usize..r as usize + g.weight_bytes]);
        let index = indices[call.graph];
        let mut bytes = vec![0; g.output * 4];
        if hybrid && g.kind != "linear" {
            if g.kind == "move" {
                bytes.copy_from_slice(weight);
            } else {
                let data: Vec<_> = input.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v)).collect();
                let out = host(g, &data, weight)?;
                bytes.copy_from_slice(bytemuck::cast_slice(&out));
            }
        } else if let Some(proc) = &mut child {
            let pipe = proc.stdin.as_mut().unwrap();
            pipe.write_all(&(index as u32).to_le_bytes()).map_err(io)?;
            pipe.write_all(&(weight.len() as u32).to_le_bytes()).map_err(io)?;
            pipe.write_all(weight).map_err(io)?;
            // Rebound graphs ignore the input. It may alias integer codes.
            if weight.is_empty() {
                pipe.write_all(input).map_err(io)?;
            } else {
                pipe.write_all(&[0; 256]).map_err(io)?;
            }
            proc.stdout.as_mut().unwrap().read_exact(&mut bytes).map_err(io)?;
        } else {
            let mut out = vec![0.; g.output];
            let input: Vec<_> = input.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v)).collect();
            device.as_mut().unwrap().run_f32(index, &input, &mut out)?;
            bytes.copy_from_slice(bytemuck::cast_slice(&out));
        }
        arena[end..end + bytes.len()].copy_from_slice(&bytes);
        Ok(bytes[..read * 4].to_vec())
    });
    if let Some(mut proc) = child {
        drop(proc.stdin.take());
        check(proc.wait().map_err(io)?.success(), "simulator exited unsuccessfully")?;
    }
    result
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for a in x.iter_mut() {
        *a = (*a - max).exp();
    }
    let sum = x.iter().sum::<f32>();
    for a in x.iter_mut() {
        *a /= sum;
    }
}

// Integrate the normal density for the hybrid Q-Former reference.
fn gaussian_gelu(x: f32) -> f32 {
    if x.abs() > 6. {
        return x.max(0.);
    }
    let step = f64::from(x) / 32.;
    let density = |t: f64| (-0.5 * t * t).exp() / std::f64::consts::TAU.sqrt();
    let mut cdf = 0.5;
    for i in 0..16 {
        let z = f64::from(2 * i) * step;
        cdf += step * (density(z) + 4. * density(z + step) + density(z + 2. * step)) / 3.;
    }
    x * cdf as f32
}

fn host(g: &Graph, x: &[f32], weight: &[u8]) -> Result<Vec<f32>> {
    let (n, t) = (g.width, g.rows);
    let mut y = vec![0.; g.output];
    let gelu = |a: f32| 0.5 * a * (1. + (std::f32::consts::FRAC_2_PI.sqrt() * (a + 0.044715 * a.powi(3))).tanh());
    match g.kind.as_str() {
        "embed" => {
            for i in 0..n {
                let hi = weight[i] as i8;
                let bits = (((hi.unsigned_abs() as u16).wrapping_sub(1)) << 8)
                    | u16::from(weight[n + i] ^ 128)
                    | if hi < 0 { 32768 } else { 0 };
                y[i] = f16(bits);
            }
        }
        "balance" => {
            let mut gain = 1e-8f32;
            for i in 0..n {
                y[i + 64] = x[i] * x[n + i];
                gain = gain.max(y[i + 64].abs());
            }
            y[..64].fill(gain);
            for v in &mut y[64..] {
                *v /= gain;
            }
        }
        "ln" | "rms" | "l2" => {
            let mean = if g.kind == "ln" { x[..n].iter().sum::<f32>() / n as f32 } else { 0. };
            let sq = x[..n].iter().map(|v| (v - mean).powi(2)).sum::<f32>();
            let denom = if g.kind == "l2" { sq.sqrt().max(1e-12) } else { (sq / n as f32 + g.scale).sqrt() };
            for i in 0..n {
                y[i] = (x[i] - mean) / denom;
                if g.kind != "l2" {
                    y[i] *= x[i + n];
                }
                if g.kind == "ln" {
                    y[i] += x[i + 2 * n];
                }
            }
        }
        "rope" => {
            let h = n / (2 * t);
            for axis in 0..t {
                for i in axis * 2 * h..axis * 2 * h + h {
                    let (c, s) = (x[i + n], x[i + n + h]);
                    y[i] = x[i] * c - x[i + h] * s;
                    y[i + h] = x[i + h] * c + x[i] * s;
                }
            }
        }
        "attn" | "relative" => {
            let mut scores = x[n..n + t].to_vec();
            let q = n + t + 2 * t * n;
            for (r, score) in scores.iter_mut().enumerate() {
                let mut dot = 0.;
                for i in 0..n {
                    dot += x[i] * x[n + t + r * n + i];
                    if g.kind == "relative" {
                        dot += x[q + i] * x[q + n + r * n + i];
                    }
                }
                *score += g.scale * dot;
            }
            softmax(&mut scores);
            for (r, &s) in scores.iter().enumerate() {
                for i in 0..n {
                    y[i] += s * x[n + t + (t + r) * n + i];
                }
            }
        }
        "depthwise" => {
            y.copy_from_slice(&x[2 * t * n..]);
            for tap in 0..t {
                for i in 0..n {
                    y[i] += x[tap * n + i] * x[(t + tap) * n + i];
                }
            }
        }
        "mean" => {
            for row in x.chunks_exact(n) {
                for i in 0..n {
                    y[i] += row[i] / t as f32;
                }
            }
        }
        "winner" => y.fill(f32::from_bits(0x40000000 - ((crate::kernels::argmax(x) as u32) << 8))),
        "softmax" => {
            y.copy_from_slice(x);
            softmax(&mut y);
        }
        kind => {
            for i in 0..n {
                let a = x[i];
                y[i] = match kind {
                    "mul" => a * x[n + i],
                    "post" => a * x[n + i] * x[2 * n],
                    "add" => a + x[n + i],
                    "relu" => a.max(0.),
                    "clip" => a.max(x[n + i]).min(x[2 * n + i]),
                    "gelu_erf" => gaussian_gelu(a),
                    "sigmoid" => sigmoid(a),
                    "silu" => a * sigmoid(a),
                    "tanh" => a.tanh(),
                    "glu" => a * sigmoid(x[n + i]),
                    "gelu" => gelu(a),
                    "geglu" => gelu(a) * x[n + i],
                    "swiglu" => a * sigmoid(a) * x[n + i],
                    _ => return Err(Error::invalid("unknown hybrid kernel")),
                };
            }
        }
    }
    Ok(y)
}
