// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)

use super::{Projector, ProjectorOptions, Vlm, project};
use crate::quant::device_input_q;
use crate::{Result, Submission, Timing};
use dx_rt::{DType, Model, Tensor};
use std::fmt::Write;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const WIDTH: usize = 128;
const FFN: usize = 160;
const VOCAB: usize = 32;
const CONTEXT: usize = 288;
const LAYERS: usize = 3;
// Fixed prompts and continuation for the end-to-end logit comparison.
const IDS: &[i64] = &[3, 15, 26, 5, 31, 11, 21, 8, 26, 2, 17, 2, 0, 16, 10, 5, 29, 3, 1, 27, 11, 7, 19];
const CONTINUATION: &[i64] = &[9, 22, 3];

pub(super) struct MockDevice {
    models: Vec<Option<Model>>,
    calls: Vec<(usize, usize)>,
}

impl MockDevice {
    pub fn run(
        &mut self,
        g: usize,
        n: usize,
        fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
        read: impl FnOnce(&Model, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.calls.push((g, n));
        let m = self.models[g].as_ref().unwrap();
        let mut input = vec![0x55u32; m.input_bytes as usize / 4];
        fill(m, bytemuck::cast_slice_mut(&mut input))?;
        let (i, o) = (&m.inputs[0], &m.outputs[0]);
        let two_plane = i.rows == 2 * o.rows;
        let bytes: &[u8] = bytemuck::cast_slice(&input);
        let f32s: &[f32] = bytemuck::cast_slice(&input);
        let mut output = vec![f32::NAN; m.output_bytes as usize / 4];
        let decode = |r, c| {
            if i.blocked {
                let q = |r| bytes[i.offset as usize + i.blocked_index(r, c)] as i8;
                if two_plane { f32::from(q(r)) + f32::from(q(o.rows + r)) / 256.0 } else { f32::from(q(r)) / 127.0 }
            } else {
                f32s[i.offset as usize / 4 + r * i.stride / 4 + c]
            }
        };
        for r in n..o.rows {
            for c in 0..i.channels {
                if i.blocked {
                    let at = i.offset as usize;
                    let pad = if two_plane { 0 } else { device_input_q(0.0) };
                    assert_eq!(bytes[at + i.blocked_index(r, c)], pad);
                    if two_plane {
                        assert_eq!(bytes[at + i.blocked_index(o.rows + r, c)], pad);
                    }
                } else {
                    assert_eq!(decode(r, c).to_bits(), 0);
                }
            }
        }
        for r in 0..n {
            for c in 0..o.channels {
                let at = r * o.stride / 4 + c;
                output[at] = 0.1 * decode(r, (c * 17 + 7) % i.channels) - 0.05 * decode(r, c % i.channels);
            }
        }
        // Inactive rows are poisoned. Only the declared tensor's transfer extent is visible.
        read(m, bytemuck::cast_slice(&output))
    }
}

struct Fixture {
    dir: PathBuf,
    hybrid: bool,
    order: Vec<String>,
}

impl Fixture {
    fn new(hybrid: bool) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "vlm-prefill-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let (kind, i, o) = if hybrid { ("qwen35", "in", "out") } else { ("qwen3", "qkv", "o") };
        let dims = format!(
            "kind {kind}\nwidth {WIDTH}\nffn {FFN}\nlayers {LAYERS}\nheads 4\nkv_heads 2\nhead_dim 8\n\
             vocab {VOCAB}\neps 0.000001\neos 1 1\nrotary_dim 4\nlin_k_heads 2\nlin_v_heads 4\nlin_k_dim 8\n\
             lin_v_dim 8\nconv_kernel 4\nlayer_types LFL\n"
        );
        let (mut body, mut manifest, mut order) = (String::new(), String::new(), Vec::new());
        let (mut host, mut matrix_len, mut scales_len) = (Vec::new(), 0, 0);
        for l in 0..LAYERS {
            host.extend([1.0; 2 * WIDTH]);
            let in_w = if hybrid && l != 1 {
                host.extend((0..256).map(|j| ((j * 37 % 59) as f32 - 15.0) / 48.0));
                host.extend([0.2, -0.8, 0.38, 0.5, -0.31, -1.0, -0.49, -0.6]);
                host.extend([1.0; 8]);
                104
            } else {
                host.extend([1.0; 16]);
                if hybrid { 96 } else { 64 }
            };
            for (name, input, output) in
                [(i, WIDTH, in_w), (o, 32, WIDTH), ("gate_up", WIDTH, 2 * FFN), ("down", FFN, WIDTH)]
            {
                writeln!(body, "l{l:02}_{name} {input} {output}").unwrap();
                matrix_len += input * output;
            }
            for (name, input, output) in [(i, WIDTH, in_w), (o, 32, WIDTH), ("ffn", WIDTH, WIDTH)] {
                let graph = format!("l{l:02}_{name}_p128");
                let constants = if name == "ffn" { " 32 256" } else { "" };
                writeln!(manifest, "{graph} {input} {output}{constants}").unwrap();
                scales_len += input + if name == "ffn" { 0 } else { output };
                order.push(graph);
            }
        }
        host.extend([1.0; WIDTH]);
        host.extend([0.93, 0.013, 0.001, 0.0001][..if hybrid { 2 } else { 4 }].iter().copied());
        writeln!(body, "head00 {WIDTH} {VOCAB}").unwrap();
        let f32_file = |name, values: &[f32]| {
            fs::write(dir.join(name), values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        };
        let random_bf16 = |name, n: usize, mut seed: u32, scale: f32| {
            let values: Vec<u8> = (0..n)
                .flat_map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let v = ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * scale;
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
            fs::write(dir.join(name), values).unwrap();
        };
        fs::write(dir.join("dims.txt"), format!("{dims}host_floats {}\n", host.len())).unwrap();
        fs::write(dir.join("graphs.txt"), body).unwrap();
        fs::write(dir.join("prefill128.txt"), manifest).unwrap();
        f32_file("host.f32", &host);
        f32_file("scales_prefill128.f32", &vec![1.0; scales_len]);
        random_bf16("embed.bf16", WIDTH * VOCAB, 13, 0.3);
        random_bf16("dense.bf16", matrix_len, 37, 0.09);
        Self { dir, hybrid, order }
    }

    fn open(&self, workers: usize, mocked: bool) -> Vlm {
        let mut proj = Projector::open(
            &self.dir,
            VOCAB,
            WIDTH,
            &ProjectorOptions {
                graphs: None,
                dense: Some(self.dir.join("dense.bf16")),
                submission: Submission::Automatic,
                spin_us: 0,
                batch: false,
                prefill: !mocked,
                outliers: false,
                fused_ffn: false,
            },
        )
        .unwrap();
        if mocked {
            proj.scale_off.resize(proj.graphs.len(), 0);
            proj.pack128 = project::Pack::load(&mut proj, &self.dir).unwrap();
            proj.prefill_seq = project::ROWS;
            proj.outlier_k.resize(proj.graphs.len(), 0);
            proj.outlier_wt.resize(proj.graphs.len(), None);
            proj.row_io.resize(proj.graphs.len(), None);
            proj.sid = (0..proj.graphs.len()).map(Some).collect();
            let pack = proj.pack128.as_ref().unwrap();
            let mut models = vec![None; proj.graphs.len()];
            for g in pack.graphs.clone() {
                let graph = &proj.graphs[g];
                let s = graph.seq;
                let input_kind = if graph.input.is_multiple_of(64) { DType::I8 } else { DType::F32 };
                let tensor = |dtype, rows, channels: usize, offset| {
                    let stride = if dtype == DType::I8 { channels } else { channels.div_ceil(16) * 64 };
                    Tensor {
                        name: String::new(),
                        shape: vec![],
                        offset,
                        bytes: (stride * rows) as u32,
                        batch: 1,
                        rows,
                        channels,
                        stride,
                        dtype,
                        transpose: false,
                        blocked: dtype == DType::I8,
                    }
                };
                let input = tensor(input_kind, s * if graph.fused { 2 } else { 1 }, graph.input, 64);
                let output = tensor(DType::F32, s, graph.output, 0);
                let m = Model {
                    input_bytes: input.offset + input.bytes,
                    output_bytes: output.bytes,
                    output_arena: output.bytes + 4096,
                    inputs: vec![input],
                    outputs: vec![output],
                    ..Model::default()
                };
                proj.row_io[g] = Some(project::row_layout(graph, &m, Some(pack), g).unwrap());
                models[g] = Some(m);
            }
            proj.row_scratch = project::RowScratch::new(&proj);
            proj.mock = Some(MockDevice { models, calls: vec![] });
        }
        Vlm::open(&self.dir, proj, CONTEXT, workers).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn logits(model: &mut Vlm, prompt: &[i64], reference: bool) -> Vec<f32> {
    model.set_prefill_reference(reference);
    model.set_prefill_chunked(!reference);
    assert!(model.prefill(prompt, &mut Timing::default()).unwrap());
    let mut result = model.logits.clone();
    for (r, &token) in CONTINUATION.iter().enumerate() {
        model.forward(token, prompt.len() + r, true, &mut Timing::default()).unwrap();
        result.extend_from_slice(&model.logits);
    }
    assert!(result.iter().all(|v| v.is_finite()));
    result
}

fn diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

#[test]
fn recorded_prompt_and_continuation_logits() {
    for hybrid in [false, true] {
        let f = Fixture::new(hybrid);
        let mut serial = f.open(1, false);
        let mut threaded = f.open(3, false);
        let baseline = logits(&mut serial, IDS, true);
        let fast = logits(&mut serial, IDS, false);
        assert!(same(&fast, &logits(&mut threaded, IDS, false)));
        for (r, &token) in IDS.iter().chain(CONTINUATION).enumerate() {
            let predict = r + 1 >= IDS.len();
            threaded.forward(token, r, predict, &mut Timing::default()).unwrap();
            if predict {
                let at = (r + 1 - IDS.len()) * VOCAB;
                assert!(same(&baseline[at..at + VOCAB], &threaded.logits));
            }
        }
        let max = diff(&baseline, &fast);
        eprintln!("kind={} mock=dense prompt={} max_abs_logit_diff={max:e}", serial.kind, IDS.len());
        if f.hybrid {
            assert!(max < 2e-5);
        } else {
            assert!(same(&baseline, &fast));
        }
    }
}

#[test]
fn mock_128_chunks_pad_and_submit_in_layer_order() {
    for hybrid in [false, true] {
        let f = Fixture::new(hybrid);
        let mut decoder = f.open(3, true);
        let mut serial = f.open(1, true);
        let mut max = 0.0f32;
        for n in [1, 127, 128, 129, 257] {
            let tokens: Vec<_> = IDS.iter().copied().cycle().take(n).collect();
            let mut expected = Vec::new();
            for chunk in tokens.chunks(project::ROWS) {
                expected.extend(f.order.iter().map(|name| (decoder.proj.id(name).unwrap(), chunk.len())));
            }
            let fast = logits(&mut decoder, &tokens, false);
            assert_eq!(std::mem::take(&mut decoder.proj.mock.as_mut().unwrap().calls), expected);
            let repeated = logits(&mut decoder, &tokens, false);
            assert!(same(&fast, &repeated));
            if n == 129 {
                assert!(same(&fast, &logits(&mut serial, &tokens, false)));
            }
            assert_eq!(std::mem::take(&mut decoder.proj.mock.as_mut().unwrap().calls), expected);
            let reference = logits(&mut decoder, &tokens, true);
            assert_eq!(std::mem::take(&mut decoder.proj.mock.as_mut().unwrap().calls), expected);
            max = max.max(diff(&reference, &fast));
            if !hybrid {
                assert!(same(&reference, &fast));
            }
        }
        eprintln!("kind={} mock=rows128 max_abs_logit_diff={max:e}", decoder.kind);
        assert!(max < 0.01);
    }
}
