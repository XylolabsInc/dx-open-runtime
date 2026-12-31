// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{DEFAULT_PREFILL_SPLIT_ROWS, Graph, MAX_PREFILL_SPLIT_ROWS, Projector, ProjectorOptions, Vlm, project};
use crate::pack::Table16;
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
    models: Vec<Model>,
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
        let m = &self.models[g];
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

#[derive(Clone, Copy)]
enum Sets {
    Dense,
    Legacy,
    Packed,
    Both,
}

struct Fixture {
    dir: PathBuf,
    hybrid: bool,
    sets: Sets,
    matrix_len: usize,
    legacy_order: Vec<String>,
    packed_order: Vec<String>,
}

impl Fixture {
    fn new(hybrid: bool, sets: Sets) -> Self {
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
        let (mut body, mut legacy, mut packed) = (String::new(), String::new(), String::new());
        let (mut legacy_order, mut packed_order) = (Vec::new(), Vec::new());
        let (mut host, mut legacy_scales) = (Vec::new(), Vec::new());
        let (mut matrix_len, mut base_scales, mut packed_scales) = (0, WIDTH + VOCAB, 0);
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
                base_scales += input + output;
                let graph = format!("l{l:02}_{name}_p16");
                writeln!(legacy, "{graph} {input} {output} 16").unwrap();
                legacy_scales.extend((0..input + output).map(|c| 0.5 + ((l + c) % 17) as f32 / 16.0));
                legacy_order.push(graph);
            }
            for (name, input, output) in [(i, WIDTH, in_w), (o, 32, WIDTH), ("ffn", WIDTH, WIDTH)] {
                let graph = format!("l{l:02}_{name}_p128");
                let constants = if name == "ffn" { " 32 256" } else { "" };
                writeln!(packed, "{graph} {input} {output}{constants}").unwrap();
                packed_scales += input + if name == "ffn" { 0 } else { output };
                packed_order.push(graph);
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
        if matches!(sets, Sets::Legacy | Sets::Both) {
            fs::write(dir.join("prefill.txt"), legacy).unwrap();
            f32_file("scales_prefill.f32", &legacy_scales);
        }
        if matches!(sets, Sets::Packed | Sets::Both) {
            fs::write(dir.join("prefill128.txt"), packed).unwrap();
            f32_file("scales_prefill128.f32", &vec![1.0; packed_scales]);
        }
        fs::write(dir.join("outliers.txt"), format!("l00_{i} 2\n")).unwrap();
        f32_file("host.f32", &host);
        f32_file("scales.f32", &vec![2.0; base_scales]);
        random_bf16("embed.bf16", WIDTH * VOCAB, 13, 0.3);
        random_bf16("dense.bf16", matrix_len, 37, 0.09);
        random_bf16("outliers_wt.bf16", WIDTH * if hybrid { 104 } else { 64 }, 71, 0.03);
        Self { dir, hybrid, sets, matrix_len, legacy_order, packed_order }
    }

    fn options(&self) -> ProjectorOptions {
        let dense = matches!(self.sets, Sets::Dense);
        ProjectorOptions {
            graphs: (!dense).then(|| self.dir.clone()),
            dense: dense.then(|| self.dir.join("dense.bf16")),
            host_fp32: None,
            prefill_size: None,
            submission: Submission::Automatic,
            spin_us: 0,
            batch: false,
            prefill: true,
            outliers: !dense,
            fused_ffn: false,
            async_reap: false,
        }
    }

    fn open(&self, workers: usize) -> Vlm {
        let options = self.options();
        let proj = if matches!(self.sets, Sets::Dense) {
            Projector::open(&self.dir, VOCAB, WIDTH, &options).unwrap()
        } else {
            let mut models = Vec::new();
            let (mut proj, _) = Projector::plan(&self.dir, VOCAB, WIDTH, &options, false, |_, graph| {
                let model = mock_model(graph);
                models.push(model.clone());
                Ok(model)
            })
            .unwrap();
            // The mock submits prefill graphs. Decode and the LM head use the same dense weights in every set.
            proj.dense = Some(Table16::open(&self.dir.join("dense.bf16"), 1, self.matrix_len).unwrap());
            proj.embed = Some(Table16::open(&self.dir.join("embed.bf16"), VOCAB, WIDTH).unwrap());
            proj.mock = Some(MockDevice { models, calls: vec![] });
            proj
        };
        Vlm::open(&self.dir, proj, CONTEXT, workers).unwrap()
    }

    fn calls(&self, model: &mut Vlm, chunks: &[(usize, usize)]) {
        let mut expected = Vec::new();
        for &(rows, active) in chunks {
            let order = if rows == project::ROWS { &self.packed_order } else { &self.legacy_order };
            expected.extend(order.iter().map(|name| (model.proj.sid[model.proj.id(name).unwrap()].unwrap(), active)));
        }
        assert_eq!(std::mem::take(&mut model.proj.mock.as_mut().unwrap().calls), expected, "chunks={chunks:?}");
    }
}

fn mock_model(graph: &Graph) -> Model {
    let s = graph.seq;
    let input_kind = if s > 1 && graph.input.is_multiple_of(64) { DType::I8 } else { DType::F32 };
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
            transpose: s > 1 && s != project::ROWS,
            blocked: dtype == DType::I8,
        }
    };
    let input = tensor(input_kind, s * if graph.fused { 2 } else { 1 }, graph.input, 64);
    let output = tensor(DType::F32, s, graph.output, 0);
    Model {
        input_bytes: input.offset + input.bytes,
        output_bytes: output.bytes,
        output_arena: output.bytes + 4096,
        inputs: vec![input],
        outputs: vec![output],
        ..Model::default()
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
    continuation_logits(model, prompt.len(), CONTINUATION)
}

fn continuation_logits(model: &mut Vlm, start: usize, tokens: &[i64]) -> Vec<f32> {
    let mut result = model.logits.clone();
    for (r, &token) in tokens.iter().enumerate() {
        model.forward(token, start + r, true, &mut Timing::default()).unwrap();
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
        let f = Fixture::new(hybrid, Sets::Dense);
        let mut serial = f.open(1);
        let mut threaded = f.open(3);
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
        let f = Fixture::new(hybrid, Sets::Packed);
        let mut decoder = f.open(3);
        let mut serial = f.open(1);
        let mut max = 0.0f32;
        for n in [1, 127, 128, 129, 257] {
            let tokens: Vec<_> = IDS.iter().copied().cycle().take(n).collect();
            let expected: Vec<_> = tokens.chunks(project::ROWS).map(|chunk| (project::ROWS, chunk.len())).collect();
            let fast = logits(&mut decoder, &tokens, false);
            f.calls(&mut decoder, &expected);
            let repeated = logits(&mut decoder, &tokens, false);
            assert!(same(&fast, &repeated));
            if n == 129 {
                assert!(same(&fast, &logits(&mut serial, &tokens, false)));
            }
            f.calls(&mut decoder, &expected);
            let reference = logits(&mut decoder, &tokens, true);
            f.calls(&mut decoder, &expected);
            max = max.max(diff(&reference, &fast));
            if !hybrid {
                assert!(same(&reference, &fast));
            }
        }
        eprintln!("kind={} mock=rows128 max_abs_logit_diff={max:e}", decoder.kind);
        assert!(max < 0.01);
    }
}

#[test]
fn dual_prefill_loads_both_sets_and_pins_the_128_row_range() {
    for hybrid in [false, true] {
        let f = Fixture::new(hybrid, Sets::Both);
        let model = f.open(1);
        let proj = &model.proj;
        assert_eq!(proj.prefill_rows(), "16+128");
        assert_eq!(proj.graphs.len(), LAYERS * (4 + 4 + 3) + 1);
        let pinned = proj.pinned_graphs().unwrap();
        assert_eq!(pinned.len(), f.packed_order.len());
        for name in &f.legacy_order {
            let g = proj.id(name).unwrap();
            assert_eq!(proj.graphs[g].seq, 16);
            assert!(!pinned.contains(&proj.sid[g].unwrap()));
        }
        for (slot, name) in pinned.zip(&f.packed_order) {
            let g = proj.id(name).unwrap();
            assert_eq!(proj.graphs[g].seq, project::ROWS);
            assert_eq!(proj.sid[g], Some(slot));
        }
        let input = if hybrid { "l00_in" } else { "l00_qkv" };
        for rows in [16, 128] {
            let twin = proj.id(&format!("{input}_p{rows}")).unwrap();
            assert_eq!(proj.outlier_k[twin], 2);
            assert_eq!(proj.outlier_wt[twin], Some(0));
        }
    }
}

#[test]
fn residency_limit_counts_both_prefill_sets() {
    for sets in [Sets::Legacy, Sets::Packed, Sets::Both] {
        let f = Fixture::new(false, sets);
        let (mut proj, _) =
            Projector::plan(&f.dir, VOCAB, WIDTH, &f.options(), false, |_, g| Ok(mock_model(g))).unwrap();
        let prompt_graphs = proj.graphs.iter().filter(|g| g.seq > 1).count() as u64;
        let memory =
            dx_rt::SessionMemory { graph_bytes: prompt_graphs * (192 << 20), io_bytes: 0, shared_weight_bytes: 0 };
        let planned = proj.check_device_memory(memory);
        if matches!(sets, Sets::Both) {
            assert!(planned.unwrap_err().to_string().contains("3.5 GiB residency limit"));
        } else {
            assert!(planned.is_ok());
        }
    }
}

#[test]
fn dual_prefill_split_boundaries() {
    let t = DEFAULT_PREFILL_SPLIT_ROWS;
    let short_tail = [(16, 16), (16, 16), (16, 16), (16, 15)];
    let cases: [(usize, &[(usize, usize)]); 8] = [
        (0, &[]),
        (t - 1, &short_tail),
        (t, &[(128, 64)]),
        (127, &[(128, 127)]),
        (128, &[(128, 128)]),
        (129, &[(128, 128), (16, 1)]),
        (128 + t - 1, &[(128, 128), (16, 16), (16, 16), (16, 16), (16, 15)]),
        (128 + t, &[(128, 128), (128, 64)]),
    ];
    for hybrid in [false, true] {
        let f = Fixture::new(hybrid, Sets::Both);
        let mut model = f.open(3);
        for (n, expected) in cases {
            let tokens: Vec<_> = IDS.iter().copied().cycle().take(n).collect();
            assert_eq!(model.prefill(&tokens, &mut Timing::default()).unwrap(), n != 0);
            f.calls(&mut model, expected);
        }
    }
}

#[test]
fn forced_prefill_matches_single_set_logits() {
    for hybrid in [false, true] {
        let f = Fixture::new(hybrid, Sets::Both);
        let mut both = f.open(3);
        for (sets, rows, threshold) in [(Sets::Legacy, 16, MAX_PREFILL_SPLIT_ROWS), (Sets::Packed, 128, 0)] {
            let single_fixture = Fixture::new(hybrid, sets);
            let mut single = single_fixture.open(3);
            assert_eq!(single.proj.prefill_rows(), rows.to_string());
            // Each single-set pack also works with the threshold that would force the other set.
            single.set_prefill_split_rows(MAX_PREFILL_SPLIT_ROWS - threshold);
            both.set_prefill_split_rows(threshold);
            for n in [25, 64, 128, 130, 200] {
                let tokens: Vec<_> = IDS.iter().copied().cycle().take(n).collect();
                let expected: Vec<_> = tokens.chunks(rows).map(|chunk| (rows, chunk.len())).collect();
                for reference in [true, false] {
                    let want = logits(&mut single, &tokens, reference);
                    let got = logits(&mut both, &tokens, reference);
                    assert!(same(&want, &got), "kind={} n={n} rows={rows} reference={reference}", both.kind);
                    f.calls(&mut both, &expected);
                    single_fixture.calls(&mut single, &expected);
                }
            }
        }
    }
}

fn mixed_prefill_matches_staged(model: &mut Vlm, prompt: &[i64], continuation: &[i64], reference: bool) {
    model.set_prefill_reference(reference);
    model.set_prefill_chunked(!reference);
    model.set_prefill_split_rows(DEFAULT_PREFILL_SPLIT_ROWS);
    let mut time = Timing::default();
    assert!(model.prefill(prompt, &mut time).unwrap());
    let mixed = continuation_logits(model, prompt.len(), continuation);

    let (prefix, tail) = prompt.split_at(project::ROWS);
    model.set_prefill_split_rows(0);
    assert!(model.prefill(prefix, &mut time).unwrap());
    model.set_prefill_split_rows(MAX_PREFILL_SPLIT_ROWS);
    assert!(model.prefill_at(tail, prefix.len(), &mut time).unwrap());
    let staged = continuation_logits(model, prompt.len(), continuation);
    assert!(same(&mixed, &staged), "kind={} n={} reference={reference}", model.kind, prompt.len());
}

#[test]
fn mixed_prefill_preserves_state_across_the_switch() {
    for hybrid in [false, true] {
        let f = Fixture::new(hybrid, Sets::Both);
        let mut model = f.open(3);
        for n in [129, 130, 128 + DEFAULT_PREFILL_SPLIT_ROWS - 1] {
            let prompt: Vec<_> = IDS.iter().copied().cycle().take(n).collect();
            for reference in [true, false] {
                mixed_prefill_matches_staged(&mut model, &prompt, CONTINUATION, reference);
            }
        }
    }
}

#[test]
#[ignore = "requires a DX-M1, a dual prefill pack, and a 130-token prompt"]
fn device_mixed_prefill_parity() {
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")));
    let pack = path("DX_PREFILL_PACK");
    let dims = super::Dims::open(&pack.join("dims.txt")).unwrap();
    let options = ProjectorOptions {
        graphs: Some(path("DX_PREFILL_GRAPHS")),
        dense: None,
        host_fp32: None,
        prefill_size: None,
        submission: Submission::Automatic,
        spin_us: dx_rt::DEFAULT_SPIN_US,
        batch: true,
        prefill: true,
        outliers: std::env::var("DX_PREFILL_OUTLIERS").as_deref() == Ok("1"),
        fused_ffn: true,
        async_reap: false,
    };
    let proj = Projector::open(&pack, dims.usize("vocab").unwrap(), dims.usize("width").unwrap(), &options).unwrap();
    assert_eq!(proj.prefill_rows(), "16+128");
    let mut model = Vlm::open(&pack, proj, 384, 4).unwrap();
    let text = fs::read_to_string(path("DX_PREFILL_IDS")).unwrap();
    let ids = |line: &str| line.split_whitespace().map(|s| s.parse::<i64>().unwrap()).collect::<Vec<_>>();
    let mut lines = text.lines();
    let prompt = ids(lines.next().unwrap());
    let truth = ids(lines.next().unwrap());
    assert_eq!(prompt.len(), 130);
    assert!(truth.len() >= 2);
    for reference in [true, false] {
        mixed_prefill_matches_staged(&mut model, &prompt, &truth[..truth.len() - 1], reference);
    }
}

#[test]
fn multimodal_splice_deepstack_greedy_and_fast_math() {
    use super::math::argmax;
    use crate::Numerics;
    use crate::multimodal::{PromptPlan, SoftTokens, Splice};

    let synth = |seed: u32, len: usize, scale: f32| -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * scale
            })
            .collect()
    };

    // Prompt containing 3 image-pad tokens (29) and 2 audio-pad tokens (30) across chunk boundary (>16).
    let prompt: Vec<i64> = vec![3, 15, 29, 29, 29, 5, 11, 21, 8, 2, 17, 0, 16, 10, 5, 1, 27, 30, 30, 7, 19];
    let img_plain = SoftTokens::new(3, WIDTH, synth(301, 3 * WIDTH, 0.35)).unwrap();
    let img_ds = img_plain
        .clone()
        .with_deepstack(0, synth(307, 3 * WIDTH, 0.25))
        .unwrap()
        .with_deepstack(1, synth(311, 3 * WIDTH, 0.20))
        .unwrap();
    let aud = SoftTokens::new(2, WIDTH, synth(313, 2 * WIDTH, 0.35)).unwrap();

    for hybrid in [false, true] {
        let f = Fixture::new(hybrid, Sets::Dense);
        let plan_ds = PromptPlan::new(
            &prompt,
            vec![Splice { token_id: 29, tokens: img_ds.clone() }, Splice { token_id: 30, tokens: aud.clone() }],
            WIDTH,
        )
        .unwrap();
        let plan_plain = PromptPlan::new(
            &prompt,
            vec![Splice { token_id: 29, tokens: img_plain.clone() }, Splice { token_id: 30, tokens: aud.clone() }],
            WIDTH,
        )
        .unwrap();

        // 1. Token-by-token planned decode vs batched prefill_with_plan (+ continuation).
        let mut dec = f.open(1);
        let mut dec_logits = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            dec.forward_planned(tok, pos, &plan_ds, pos + 1 == prompt.len(), &mut Timing::default()).unwrap();
        }
        dec_logits.extend_from_slice(&dec.logits);
        for (r, &tok) in CONTINUATION.iter().enumerate() {
            dec.forward(tok, prompt.len() + r, true, &mut Timing::default()).unwrap();
            dec_logits.extend_from_slice(&dec.logits);
        }

        let mut pf = f.open(3);
        pf.set_prefill_reference(true);
        assert!(pf.prefill_with_plan(&prompt, &plan_ds, &mut Timing::default()).unwrap());
        let pf_logits = continuation_logits(&mut pf, prompt.len(), CONTINUATION);
        assert!(same(&dec_logits, &pf_logits), "hybrid={hybrid} prefill_with_plan drifted from forward_planned");

        // 2. Verify both soft-token splice and DeepStack actually affect logits.
        let mut no_ds = f.open(1);
        no_ds.set_prefill_reference(true);
        assert!(no_ds.prefill_with_plan(&prompt, &plan_plain, &mut Timing::default()).unwrap());
        assert!(diff(&pf_logits[..VOCAB], &no_ds.logits) > 1e-3, "DeepStack had no effect");

        let mut text_only = f.open(1);
        text_only.set_prefill_reference(true);
        assert!(text_only.prefill(&prompt, &mut Timing::default()).unwrap());
        assert!(diff(&no_ds.logits, &text_only.logits) > 1e-3, "soft-token splice had no effect");

        // 3. Standalone forward_embed matches forward_planned (without DeepStack) bit-for-bit.
        let mut emb_m = f.open(1);
        for (pos, &tok) in prompt.iter().enumerate() {
            let predict = pos + 1 == prompt.len();
            if let Some(e) = plan_plain.embed(pos) {
                emb_m.forward_embed(e, pos, predict, &mut Timing::default()).unwrap();
            } else {
                emb_m.forward(tok, pos, predict, &mut Timing::default()).unwrap();
            }
        }
        assert!(same(&emb_m.logits, &no_ds.logits), "forward_embed diverged from forward_planned");

        // 4. Greedy zero-copy head_argmax matches materialized argmax 100% exactly.
        let mut greedy = f.open(2);
        greedy.set_prefill_reference(true);
        let first_greedy = greedy.prefill_with_plan_greedy(&prompt, &plan_ds, &mut Timing::default()).unwrap().unwrap();
        assert_eq!(first_greedy, argmax(&pf_logits[..VOCAB]));
        for (r, &tok) in CONTINUATION.iter().enumerate() {
            let got = greedy.forward_greedy(tok, prompt.len() + r, &mut Timing::default()).unwrap();
            let want = argmax(&pf_logits[(r + 1) * VOCAB..(r + 2) * VOCAB]);
            assert_eq!(got, want, "hybrid={hybrid} greedy step {r} mismatch");
        }

        // 5. Numerics::Fast tracks exact within tight tolerance and matches greedy argmax.
        let mut fast_m = f.open(2);
        fast_m.set_numerics(Numerics::Fast);
        fast_m.set_prefill_reference(false);
        assert!(fast_m.prefill_with_plan(&prompt, &plan_ds, &mut Timing::default()).unwrap());
        let fast_logits = continuation_logits(&mut fast_m, prompt.len(), CONTINUATION);
        let fast_err = diff(&fast_logits, &pf_logits);
        assert!(fast_err < 1e-3, "hybrid={hybrid} fast_err={fast_err}");
    }
}

#[test]
fn gemma4_multimodal_splice_greedy_and_fast_math() {
    use super::math::argmax;
    use crate::Numerics;
    use crate::multimodal::{PromptPlan, SoftTokens, Splice};

    struct DirGuard(PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    static NEXT_G4: AtomicUsize = AtomicUsize::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "vlm-gemma4-mm-{}-{nanos}-{}",
        std::process::id(),
        NEXT_G4.fetch_add(1, Ordering::Relaxed)
    ));
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&dir).unwrap();
    let _guard = DirGuard(dir.clone());

    // 3 layers: S (own), F (own), S (shares layer 0 KV).
    let (l, d, ffn, h, kv, hd, ghd, gkv, ple_d, win, vocab) = (3usize, 64, 96, 4, 2, 8, 16, 2, 16, 8, 32);
    let mut host = Vec::new();
    host.extend(vec![1.0f32; ple_d]); // ple_norm
    let mut graphs = String::new();
    let mut matrix_len = 0usize;
    let mut add_graph = |name: &str, inp: usize, out: usize| {
        writeln!(graphs, "{name} {inp} {out}").unwrap();
        matrix_len += inp * out;
    };
    add_graph("ple_proj", d, l * ple_d);
    for i in 0..l {
        let full = i == 1;
        let shared = i == 2;
        let (lhd, kvh) = if full { (ghd, gkv) } else { (hd, kv) };
        host.extend(vec![1.0; 5 * d]); // in, post_attn, pre_ffn, post_ffn, post_ple
        host.extend(vec![1.0; lhd]); // q_norm
        if !shared {
            host.extend(vec![1.0; lhd]); // k_norm
        }
        host.push(1.0); // layer scalar
        let qkv_out = if shared { h * lhd } else { (h + 2 * kvh) * lhd };
        add_graph(&format!("l{i:02}_qkv"), d, qkv_out);
        add_graph(&format!("l{i:02}_o"), h * lhd, d);
        add_graph(&format!("l{i:02}_gate_up"), d, 2 * ffn);
        add_graph(&format!("l{i:02}_down"), ffn, d);
        add_graph(&format!("l{i:02}_ple_gate"), d, ple_d);
        add_graph(&format!("l{i:02}_ple_up"), ple_d, d);
    }
    host.extend(vec![1.0; d]); // final_norm
    host.extend((0..hd / 2).map(|i| 1.0 / 10_000.0f32.powf(2.0 * i as f32 / hd as f32)));
    host.extend((0..ghd / 2).map(|i| 1.0 / 1_000_000.0f32.powf(2.0 * i as f32 / ghd as f32)));
    writeln!(graphs, "head00 {d} {vocab}").unwrap();

    let dims = format!(
        "kind gemma4\nwidth {d}\nffn {ffn}\nlayers {l}\nheads {h}\nkv_heads {kv}\nhead_dim {hd}\n\
         global_head_dim {ghd}\nglobal_kv_heads {gkv}\nple_dim {ple_d}\nwindow {win}\nvocab {vocab}\n\
         eps 0.000001\neos 1 1\nembed_scale 8.0\nple_embed_scale 4.0\nlayer_types SFS\n\
         kv_source 3 0 1 0\nsoftcap 30.0\nhost_floats {}\n",
        host.len()
    );
    let write_bf16 = |name: &str, n: usize, mut seed: u32, scale: f32| {
        let bytes: Vec<u8> = (0..n)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * scale;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        fs::write(dir.join(name), bytes).unwrap();
    };
    fs::write(dir.join("dims.txt"), dims).unwrap();
    fs::write(dir.join("graphs.txt"), graphs).unwrap();
    fs::write(dir.join("host.f32"), host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    write_bf16("embed.bf16", vocab * d, 19, 0.25);
    write_bf16("ple.bf16", vocab * l * ple_d, 29, 0.2);
    write_bf16("dense.bf16", matrix_len, 43, 0.08);

    let open = || {
        let opts = ProjectorOptions {
            graphs: None,
            dense: Some(dir.join("dense.bf16")),
            host_fp32: None,
            submission: Submission::Automatic,
            spin_us: 0,
            batch: false,
            prefill: true,
            prefill_size: None,
            outliers: false,
            fused_ffn: false,
            async_reap: false,
        };
        let proj = Projector::open(&dir, vocab, d, &opts).unwrap();
        Vlm::open(&dir, proj, 64, 2).unwrap()
    };

    let prompt = [2i64, 28, 28, 7, 29, 11, 4, 15, 9, 3, 12];
    let img = SoftTokens::new(2, d, (0..2 * d).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect()).unwrap();
    let aud = SoftTokens::new(1, d, (0..d).map(|i| ((i as f32 * 0.27).cos()) * 0.5).collect()).unwrap();
    let plan = PromptPlan::new(
        &prompt,
        vec![Splice { token_id: 28, tokens: img.clone() }, Splice { token_id: 29, tokens: aud.clone() }],
        d,
    )
    .unwrap();

    let mut dec = open();
    for (pos, &tok) in prompt.iter().enumerate() {
        dec.forward_planned(tok, pos, &plan, pos + 1 == prompt.len(), &mut Timing::default()).unwrap();
    }
    let dec_first = dec.logits.clone();

    // Spliced positions must look up pad token 0 in PLE, independent of the placeholder token ID.
    let alt_prompt = [2i64, 30, 30, 7, 31, 11, 4, 15, 9, 3, 12];
    let alt_plan = PromptPlan::new(
        &alt_prompt,
        vec![Splice { token_id: 30, tokens: img }, Splice { token_id: 31, tokens: aud }],
        d,
    )
    .unwrap();
    let mut alt_dec = open();
    for (pos, &tok) in alt_prompt.iter().enumerate() {
        alt_dec.forward_planned(tok, pos, &alt_plan, pos + 1 == alt_prompt.len(), &mut Timing::default()).unwrap();
    }
    assert!(same(&dec_first, &alt_dec.logits), "Gemma-4 spliced PLE leaked placeholder token ID");

    // Standalone forward_embed must also use pad token 0 in PLE and match forward_planned bit-for-bit.
    let mut emb_m = open();
    for (pos, &tok) in prompt.iter().enumerate() {
        let predict = pos + 1 == prompt.len();
        if let Some(e) = plan.embed(pos) {
            emb_m.forward_embed(e, pos, predict, &mut Timing::default()).unwrap();
        } else {
            emb_m.forward(tok, pos, predict, &mut Timing::default()).unwrap();
        }
    }
    assert!(same(&dec_first, &emb_m.logits), "Gemma-4 forward_embed diverged from forward_planned");

    let mut pf = open();
    assert!(pf.prefill_with_plan(&prompt, &plan, &mut Timing::default()).unwrap());
    assert!(same(&dec_first, &pf.logits), "Gemma-4 prefill_with_plan diverged from forward_planned");

    let mut greedy = open();
    let got_greedy = greedy.prefill_with_plan_greedy(&prompt, &plan, &mut Timing::default()).unwrap().unwrap();
    assert_eq!(got_greedy, argmax(&dec_first));
    let next_greedy = greedy.forward_greedy(got_greedy as i64, prompt.len(), &mut Timing::default()).unwrap();
    dec.forward(got_greedy as i64, prompt.len(), true, &mut Timing::default()).unwrap();
    assert_eq!(next_greedy, argmax(&dec.logits));

    let mut fast_m = open();
    fast_m.set_numerics(Numerics::Fast);
    assert!(fast_m.prefill_with_plan(&prompt, &plan, &mut Timing::default()).unwrap());
    let fast_err = diff(&fast_m.logits, &dec_first);
    assert!(fast_err < 1e-3, "Gemma-4 fast_err={fast_err}");

    // Perturb ONLY PLE row 0 (pad) and verify logits move on every splice path, proving row 0 itself
    // is read (not a uniform row 1 or None) across forward_planned, forward_embed, and prefill_with_plan.
    let ple_path = dir.join("ple.bf16");
    let orig_ple = fs::read(&ple_path).unwrap();
    let row_bytes = l * ple_d * 2;
    let mut row0_flipped = orig_ple.clone();
    for (j, pair) in row0_flipped[..row_bytes].as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let v = if j % 2 == 0 { 64.0f32 } else { -64.0f32 };
        let bits = (v.to_bits() >> 16) as u16;
        *pair = bits.to_le_bytes();
    }
    fs::write(&ple_path, &row0_flipped).unwrap();
    let mut row0_dec = open();
    for (pos, &tok) in prompt.iter().enumerate() {
        row0_dec.forward_planned(tok, pos, &plan, pos + 1 == prompt.len(), &mut Timing::default()).unwrap();
    }
    assert!(diff(&row0_dec.logits, &dec_first) > 1e-3, "Gemma-4 spliced PLE did not read pad row 0");
    let mut row0_pf = open();
    assert!(row0_pf.prefill_with_plan(&prompt, &plan, &mut Timing::default()).unwrap());
    assert!(same(&row0_dec.logits, &row0_pf.logits), "Gemma-4 prefill_with_plan missed pad row 0");
    let mut row0_emb = open();
    for (pos, &tok) in prompt.iter().enumerate() {
        let predict = pos + 1 == prompt.len();
        if let Some(e) = plan.embed(pos) {
            row0_emb.forward_embed(e, pos, predict, &mut Timing::default()).unwrap();
        } else {
            row0_emb.forward(tok, pos, predict, &mut Timing::default()).unwrap();
        }
    }
    assert!(same(&row0_dec.logits, &row0_emb.logits), "Gemma-4 forward_embed missed pad row 0");

    // Exercise forward_planned_greedy directly on a terminal spliced token with skewed placeholder PLE rows
    // and verify it ignores placeholder rows (fails on greedy-only revert) and reads pad row 0 (fails on row 1).
    let single_img = SoftTokens::new(1, d, (0..d).map(|i| ((i as f32 * 0.19).sin()) * 0.5).collect()).unwrap();
    let term_p1 = [2i64, 7, 28];
    let term_plan1 = PromptPlan::new(&term_p1, vec![Splice { token_id: 28, tokens: single_img.clone() }], d).unwrap();
    let term_p2 = [2i64, 7, 30];
    let term_plan2 = PromptPlan::new(&term_p2, vec![Splice { token_id: 30, tokens: single_img }], d).unwrap();
    let run_planned_greedy = |tokens: &[i64], pl: &PromptPlan| -> usize {
        let mut m = open();
        for (pos, &tok) in tokens[..tokens.len() - 1].iter().enumerate() {
            m.forward_planned(tok, pos, pl, false, &mut Timing::default()).unwrap();
        }
        m.forward_planned_greedy(*tokens.last().unwrap(), tokens.len() - 1, pl, &mut Timing::default()).unwrap()
    };

    // Sweep strong opposite PLE perturbations on placeholder rows 28/30 and row 0 so argmax separation is guaranteed.
    let mut skewed_ple = orig_ple.clone();
    fn write_row(buf: &mut [u8], row_bytes: usize, tok_idx: usize, pat: impl Fn(usize) -> f32) {
        let base = tok_idx * row_bytes;
        for (j, pair) in buf[base..base + row_bytes].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let bits = (pat(j).to_bits() >> 16) as u16;
            *pair = bits.to_le_bytes();
        }
    }
    write_row(&mut skewed_ple, row_bytes, 28, |j| if j % 2 == 0 { 64.0 } else { -64.0 });
    write_row(&mut skewed_ple, row_bytes, 30, |j| if j % 2 == 0 { -64.0 } else { 64.0 });
    fs::write(&ple_path, &skewed_ple).unwrap();
    let mut term_ref = open();
    for (pos, &tok) in term_p1.iter().enumerate() {
        term_ref.forward_planned(tok, pos, &term_plan1, pos + 1 == term_p1.len(), &mut Timing::default()).unwrap();
    }
    let want_term = argmax(&term_ref.logits);
    assert_eq!(
        run_planned_greedy(&term_p1, &term_plan1),
        want_term,
        "Gemma-4 forward_planned_greedy diverged from pad row 0 on tok 28"
    );
    assert_eq!(
        run_planned_greedy(&term_p2, &term_plan2),
        want_term,
        "Gemma-4 forward_planned_greedy leaked placeholder PLE row 30"
    );

    // Also verify greedy path itself depends on row 0 (not row 1): find a row-0 perturbation that moves argmax.
    let mut row0_changed_argmax = false;
    for sign in [1.0f32, -1.0, 2.0, -2.0] {
        let mut r0 = orig_ple.clone();
        write_row(&mut r0, row_bytes, 0, |j| sign * (((j * 13 + 3) % 7) as f32 - 3.0) * 32.0);
        fs::write(&ple_path, &r0).unwrap();
        let mut r0_ref = open();
        for (pos, &tok) in term_p1.iter().enumerate() {
            r0_ref.forward_planned(tok, pos, &term_plan1, pos + 1 == term_p1.len(), &mut Timing::default()).unwrap();
        }
        let r0_want = argmax(&r0_ref.logits);
        let r0_got = run_planned_greedy(&term_p1, &term_plan1);
        assert_eq!(r0_got, r0_want, "Gemma-4 forward_planned_greedy missed pad row 0 perturbation");
        if r0_want != want_term {
            row0_changed_argmax = true;
            break;
        }
    }
    assert!(row0_changed_argmax, "Gemma-4 fixture row-0 perturbation did not separate greedy argmax");
    fs::write(&ple_path, &orig_ple).unwrap();

    // Verify Gemma-4 Bf16 and Int8 KV cache parity against Fp32 across both sliding (wrapped) and
    // global KV-shared layers, and bit-exact parity between single-threaded and 4-thread Gemma4SpinPool.
    let open_t = |threads: usize| {
        let opts = ProjectorOptions {
            graphs: None,
            dense: Some(dir.join("dense.bf16")),
            host_fp32: None,
            submission: Submission::Automatic,
            spin_us: 0,
            batch: false,
            prefill: true,
            prefill_size: None,
            outliers: false,
            fused_ffn: false,
            async_reap: false,
        };
        let proj = Projector::open(&dir, vocab, d, &opts).unwrap();
        Vlm::open(&dir, proj, 64, threads).unwrap()
    };
    let kv_seq = [2i64, 5, 7, 11, 3, 12, 4, 9, 15, 6, 8, 10, 1, 13, 14, 2, 7, 5, 9, 3];
    let run_kv = |dtype: crate::KvDtype, fast: bool, threads: usize| -> (Vec<f32>, u64) {
        let mut m = open_t(threads);
        if fast {
            m.set_numerics(crate::Numerics::Fast);
        }
        m.set_kv_dtype(dtype).unwrap();
        for (pos, &tok) in kv_seq.iter().enumerate() {
            m.forward(tok, pos, pos + 1 == kv_seq.len(), &mut Timing::default()).unwrap();
        }
        (m.logits.clone(), m.state_bytes)
    };
    let (logits_f32, bytes_f32) = run_kv(crate::KvDtype::Fp32, false, 1);
    let (logits_f32_exact4, _) = run_kv(crate::KvDtype::Fp32, false, 4);
    assert_eq!(
        logits_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        logits_f32_exact4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "Gemma-4 exact FP32 threads=4 vs threads=1 mismatch"
    );
    let (logits_f32_fast1, _) = run_kv(crate::KvDtype::Fp32, true, 1);
    let (logits_f32_fast4, _) = run_kv(crate::KvDtype::Fp32, true, 4);
    assert_eq!(
        logits_f32_fast1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        logits_f32_fast4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "Gemma-4 spin-pool FP32 threads=4 vs threads=1 mismatch"
    );
    let (logits_bf16, bytes_bf16) = run_kv(crate::KvDtype::Bf16, true, 1);
    let (logits_bf16_4, _) = run_kv(crate::KvDtype::Bf16, true, 4);
    assert_eq!(
        logits_bf16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        logits_bf16_4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "Gemma-4 spin-pool BF16 threads=4 vs threads=1 mismatch"
    );
    let (logits_i8, bytes_i8) = run_kv(crate::KvDtype::Int8, true, 1);
    let (logits_i8_4, _) = run_kv(crate::KvDtype::Int8, true, 4);
    assert_eq!(
        logits_i8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        logits_i8_4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "Gemma-4 spin-pool INT8 threads=4 vs threads=1 mismatch"
    );
    assert!(bytes_bf16 < bytes_f32 && bytes_i8 < bytes_bf16);
    let max_bf16 = logits_f32.iter().zip(&logits_bf16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_i8 = logits_f32.iter().zip(&logits_i8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_bf16 < 5e-2, "Gemma-4 bf16 KV logit diff too large: {max_bf16}");
    assert!(max_i8 < 1.5e-1, "Gemma-4 int8 KV logit diff too large: {max_i8}");
    assert_eq!(argmax(&logits_bf16), argmax(&logits_f32));
    assert_eq!(argmax(&logits_i8), argmax(&logits_f32));
}

fn write_legacy_fused_ffn_fixture(tag: &str, prefill_txt: &str, prefill_scales: &[f32]) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("dx_llm_fused_ffn_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let (d, f, vocab) = (64usize, 128usize, 16usize);
    let dims = format!(
        "kind qwen35\nlayers 1\nwidth {d}\nffn {f}\nheads 2\nkv_heads 1\nhead_dim 32\n\
         vocab {vocab}\neps 1e-6\nlin_k_heads 1\nlin_v_heads 2\nlin_k_dim 32\nlin_v_dim 32\n\
         conv_kernel 4\nfull_interval 4\nrotary_dim 16\nlayer_types F\nn_full 1\neos 1 2\n\
         graphs 5\nhost_floats 192\n"
    );
    fs::write(dir.join("dims.txt"), dims).unwrap();
    fs::write(
        dir.join("graphs.txt"),
        format!("l00_in {d} 192\nl00_out 64 {d}\nl00_gate_up {d} 256\nl00_down {f} {d}\nhead_00 {d} {vocab}\n"),
    )
    .unwrap();
    fs::write(dir.join("ffn.txt"), format!("l00_ffn {d} {f}\n")).unwrap();
    fs::write(dir.join("prefill.txt"), prefill_txt).unwrap();
    let write_f32 = |name: &str, v: &[f32]| {
        fs::write(dir.join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    };
    write_f32("host.f32", &vec![1.0; 192]);
    // Base scales: in(64+192) + out(64+64) + gate_up(64+256) + down(128+64) + head(64+16) = 976.
    write_f32("scales.f32", &vec![1.0; 976]);
    write_f32("scales_prefill.f32", prefill_scales);
    dir
}

fn mock_f32_model(g: &Graph, transpose: bool) -> Model {
    let s = g.seq;
    let in_stride = g.input.div_ceil(16) * 64;
    let out_stride = g.output.div_ceil(16) * 64;
    Model {
        inputs: vec![Tensor {
            name: String::new(),
            shape: vec![1, g.input as u32, 1, s as u32],
            offset: 0,
            bytes: (s * in_stride) as u32,
            batch: 1,
            rows: s,
            channels: g.input,
            stride: in_stride,
            dtype: DType::F32,
            transpose,
            blocked: false,
        }],
        outputs: vec![Tensor {
            name: String::new(),
            shape: vec![1, g.output as u32, 1, s as u32],
            offset: 0,
            bytes: (s * out_stride) as u32,
            batch: 1,
            rows: s,
            channels: g.output,
            stride: out_stride,
            dtype: DType::F32,
            transpose,
            blocked: false,
        }],
        input_bytes: (s * in_stride) as u32,
        output_bytes: (s * out_stride) as u32,
        output_arena: (s * out_stride) as u32,
        ..Model::default()
    }
}

#[test]
fn legacy_prefill_fused_ffn_float_uses_zero_scales_and_direct_rows() {
    let (d, f, seq, vocab) = (64usize, 128usize, 4usize, 16usize);
    let dir = write_legacy_fused_ffn_fixture(
        "direct",
        &format!("l00_in_p{seq} {d} 192 {seq}\nl00_out_p{seq} 64 {d} {seq}\nl00_ffn_p{seq} {d} {d} {seq}\n"),
        // Prefill scales cover only linear graphs: in(64+192) + out(64+64) = 384; zero floats for l00_ffn_p4.
        &vec![1.0; 384],
    );
    let opts = ProjectorOptions {
        graphs: Some(dir.clone()),
        dense: None,
        host_fp32: None,
        submission: Submission::Automatic,
        spin_us: 0,
        batch: false,
        prefill: true,
        prefill_size: None,
        outliers: false,
        fused_ffn: true,
        async_reap: false,
    };
    let mut models = Vec::new();
    let (mut proj, _) = Projector::plan(&dir, vocab, d, &opts, false, |_, g| {
        let model = mock_f32_model(g, g.seq > 1);
        models.push(model.clone());
        Ok(model)
    })
    .unwrap();

    let gf = proj.id(&format!("l00_ffn_p{seq}")).unwrap();
    assert!(proj.graphs[gf].fused, "l00_ffn_p{seq} must be marked fused");
    assert!(matches!(proj.row_io[gf], Some(project::Input::Float)), "expected Input::Float row_io");
    let sets = super::prefill::PrefillSets::open(
        &proj,
        std::iter::once((proj.id("l00_in").unwrap(), proj.id("l00_out").unwrap())),
        d,
        f,
        16,
        64,
        1,
    )
    .unwrap();
    assert_eq!(sets.max_rows(), seq);

    proj.mock = Some(MockDevice { models, calls: vec![] });
    let n = 3usize;
    let x: Vec<f32> = (0..n * d).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
    let mut y = vec![0.0f32; n * d];
    proj.run_batch_on(gf, &x, n, &mut y, None, &mut Timing::default()).unwrap();
    assert!(y.iter().all(|v| v.is_finite()), "fused FFN batch output must be finite");
    assert_eq!(proj.mock.as_ref().unwrap().calls, vec![(proj.sid[gf].unwrap(), n)]);
    // Fused rows return raw device rows with no input scale, gain, or output scale.
    for r in 0..n {
        for c in 0..d {
            let want = 0.1 * x[r * d + (c * 17 + 7) % d] - 0.05 * x[r * d + c % d];
            assert_eq!(y[r * d + c].to_bits(), want.to_bits(), "fused r={r} c={c}");
        }
    }
    // Non-fused Float graph keeps input/output scale and gain normalization.
    let go = proj.id(&format!("l00_out_p{seq}")).unwrap();
    assert!(matches!(proj.row_io[go], Some(project::Input::Float)));
    let xo: Vec<f32> = (0..n * 64).map(|i| ((i % 7) as f32 - 3.0) * 0.5 + 0.125).collect();
    let mut yo = vec![0.0f32; n * d];
    proj.run_batch_on(go, &xo, n, &mut yo, None, &mut Timing::default()).unwrap();
    for r in 0..n {
        let row = &xo[r * 64..(r + 1) * 64];
        let gain = row.iter().fold(1e-8f32, |m, v| m.max(v.abs()));
        let inv = 1.0 / gain;
        let dev: Vec<f32> = row.iter().map(|&v| ((v * 1.0) * inv).mul_add(1.0, 0.0)).collect();
        for c in 0..d {
            let out = 0.1 * dev[(c * 17 + 7) % 64] - 0.05 * dev[c % 64];
            let want = (1.0 * (out - 0.0)) * (1.0 * gain);
            assert_eq!(yo[r * d + c].to_bits(), want.to_bits(), "non-fused r={r} c={c}");
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn legacy_prefill_fused_ffn_disabled_skips_graph_and_keeps_scale_offsets() {
    let (d, seq, vocab) = (64usize, 4usize, 16usize);
    let mut scales = vec![1.0f32; 384];
    // Distinct out_proj prefill scales verify skipping an earlier fused entry leaves scale offsets intact.
    for (i, s) in scales[256..320].iter_mut().enumerate() {
        *s = 0.5 + (i % 4) as f32 * 0.25;
    }
    for (i, s) in scales[320..384].iter_mut().enumerate() {
        *s = 1.25 + (i % 3) as f32 * 0.5;
    }
    let dir = write_legacy_fused_ffn_fixture(
        "disabled",
        &format!("l00_in_p{seq} {d} 192 {seq}\nl00_ffn_p{seq} {d} {d} {seq}\nl00_out_p{seq} 64 {d} {seq}\n"),
        &scales,
    );
    let opts = ProjectorOptions {
        graphs: Some(dir.clone()),
        dense: None,
        host_fp32: None,
        submission: Submission::Automatic,
        spin_us: 0,
        batch: false,
        prefill: true,
        prefill_size: None,
        outliers: false,
        fused_ffn: false,
        async_reap: false,
    };
    let mut models = Vec::new();
    let (mut proj, _) = Projector::plan(&dir, vocab, d, &opts, false, |_, g| {
        let model = mock_f32_model(g, g.seq > 1);
        models.push(model.clone());
        Ok(model)
    })
    .unwrap();

    assert!(!proj.has(&format!("l00_ffn_p{seq}")), "fused prefill FFN must be skipped when fused_ffn=false");
    let go = proj.id(&format!("l00_out_p{seq}")).unwrap();
    proj.mock = Some(MockDevice { models, calls: vec![] });
    let n = 2usize;
    let xo: Vec<f32> = (0..n * 64).map(|i| ((i % 9) as f32 - 4.0) * 0.375).collect();
    let mut yo = vec![0.0f32; n * d];
    proj.run_batch_on(go, &xo, n, &mut yo, None, &mut Timing::default()).unwrap();
    for r in 0..n {
        let row = &xo[r * 64..(r + 1) * 64];
        let in_s = &scales[256..320];
        let out_s = &scales[320..384];
        let gain = row.iter().zip(in_s).fold(1e-8f32, |m, (&v, &s)| m.max((v * s).abs()));
        let inv = 1.0 / gain;
        let dev: Vec<f32> = row.iter().zip(in_s).map(|(&v, &s)| ((v * s) * inv).mul_add(1.0, 0.0)).collect();
        for c in 0..d {
            let out = 0.1 * dev[(c * 17 + 7) % 64] - 0.05 * dev[c % 64];
            let want = (1.0 * (out - 0.0)) * (out_s[c] * gain);
            assert_eq!(yo[r * d + c].to_bits(), want.to_bits(), "disabled fused r={r} c={c}");
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn legacy_prefill_fused_ffn_rejects_mismatched_dimensions() {
    let (d, seq, vocab) = (64usize, 4usize, 16usize);
    let dir = write_legacy_fused_ffn_fixture(
        "bad_dims",
        &format!("l00_in_p{seq} {d} 192 {seq}\nl00_out_p{seq} 64 {d} {seq}\nl00_ffn_p{seq} {d} 128 {seq}\n"),
        &vec![1.0; 384],
    );
    let opts = ProjectorOptions {
        graphs: Some(dir.clone()),
        dense: None,
        host_fp32: None,
        submission: Submission::Automatic,
        spin_us: 0,
        batch: false,
        prefill: true,
        prefill_size: None,
        outliers: false,
        fused_ffn: true,
        async_reap: false,
    };
    let err = Projector::plan(&dir, vocab, d, &opts, false, |_, g| Ok(mock_f32_model(g, g.seq > 1))).err();
    assert!(err.is_some(), "fused prefill FFN with input != output must be rejected");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn legacy_prefill_fused_ffn_rejects_non_float_or_untransposed_io() {
    let (d, seq, vocab) = (64usize, 4usize, 16usize);
    let dir = write_legacy_fused_ffn_fixture(
        "bad_io",
        &format!("l00_in_p{seq} {d} 192 {seq}\nl00_out_p{seq} 64 {d} {seq}\nl00_ffn_p{seq} {d} {d} {seq}\n"),
        &vec![1.0; 384],
    );
    let opts = ProjectorOptions {
        graphs: Some(dir.clone()),
        dense: None,
        host_fp32: None,
        submission: Submission::Automatic,
        spin_us: 0,
        batch: false,
        prefill: true,
        prefill_size: None,
        outliers: false,
        fused_ffn: true,
        async_reap: false,
    };
    // Untransposed FP32 (row_io == None) would fall back to run_legacy_batch without scales.
    let err_untransposed =
        Projector::plan(&dir, vocab, d, &opts, false, |_, g| Ok(mock_f32_model(g, g.seq > 1 && !g.fused))).err();
    assert!(err_untransposed.is_some(), "untransposed fused prefill FFN must be rejected at plan time");

    // Blocked I8 (Input::Fixed) expects input scales that fused prefill FFN omits.
    let err_fixed = Projector::plan(&dir, vocab, d, &opts, false, |_, g| {
        let mut m = mock_f32_model(g, g.seq > 1);
        if g.fused && g.seq > 1 {
            m.inputs[0].dtype = DType::I8;
            m.inputs[0].blocked = true;
            m.inputs[0].bytes = (g.seq * g.input) as u32;
            m.input_bytes = m.inputs[0].bytes;
        }
        Ok(m)
    })
    .err();
    assert!(err_fixed.is_some(), "I8 blocked fused prefill FFN must be rejected at plan time");
    let _ = fs::remove_dir_all(&dir);
}

/// Each row's own gain, the zero points and the shift must reach the unpacking of a prompt call.
#[test]
fn prompt_rows_use_their_gain_zero_points_and_shift() {
    let f = Fixture::new(false, Sets::Legacy);
    let mut proj = f.open(1).proj;
    let g = (0..proj.graphs.len())
        .find(|&g| matches!(proj.row_io[g], Some(project::Input::Float)) && proj.outlier_k[g] == 0)
        .unwrap();
    let (iw, ow, n) = (proj.graphs[g].input, proj.graphs[g].output, 3);
    let x: Vec<f32> = (0..n * iw).map(|j| ((j * 37 % 181) as f32 - 90.0) / 90.0 * [0.5, 3.0, 40.0][j / iw]).collect();
    let zeros: Vec<f32> = (0..ow).map(|c| (c % 5) as f32 * 0.01 - 0.02).collect();
    let scales = proj.scales[proj.scale_off[g]..][..iw + ow].to_vec();
    let (in_s, out_s) = scales.split_at(iw);
    proj.zero.resize(proj.graphs.len(), Vec::new());
    proj.shift.resize(proj.graphs.len(), 0.0);
    for (zero, shift) in [(vec![], 0.0f32), (vec![], 0.25), (zeros.clone(), 0.0), (zeros, 0.25)] {
        (proj.zero[g], proj.shift[g]) = (zero.clone(), shift);
        let mut y = vec![0.0; n * ow];
        proj.run_qwen_batch(g, &x, n, &mut y, None, &mut Timing::default()).unwrap();
        for r in 0..n {
            let scaled: Vec<f32> = x[r * iw..][..iw].iter().zip(in_s).map(|(v, s)| v * s).collect();
            let gain = scaled.iter().fold(1.0e-8f32, |m, v| m.max(v.abs()));
            let input = |c: usize| (scaled[c] / gain + shift) / (1.0 + shift);
            for c in 0..ow {
                // What the mock device computes.
                let raw = 0.1 * input((c * 17 + 7) % iw) - 0.05 * input(c % iw);
                let want = (1.0 + shift) * (raw - zero.get(c).copied().unwrap_or(0.0)) * out_s[c] * gain;
                let got = y[r * ow + c];
                assert!((got - want).abs() <= 2e-6 * gain, "row {r} value {c} shift {shift}: {got}, not {want}");
            }
        }
    }
    fs::remove_dir_all(&f.dir).ok();
}

#[test]
fn sharded_ffn_plan_validates_decode_and_s16_and_rejects_gaps_orphans_and_mismatches() {
    let dir = std::env::temp_dir().join(format!("dx_llm_sharded_ffn_plan_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let (d, f, seq, vocab) = (64usize, 128usize, 4usize, 16usize);
    let dims = format!(
        "kind qwen35\nlayers 2\nwidth {d}\nffn {f}\nheads 2\nkv_heads 1\nhead_dim 32\n\
         vocab {vocab}\neps 1e-6\nlin_k_heads 1\nlin_v_heads 2\nlin_k_dim 32\nlin_v_dim 32\n\
         conv_kernel 4\nfull_interval 4\nrotary_dim 16\nlayer_types FF\nn_full 2\neos 1 2\n\
         graphs 9\nhost_floats 384\n"
    );
    fs::write(dir.join("dims.txt"), dims).unwrap();
    let mut graphs_txt = String::new();
    let mut prefill_txt = String::new();
    let mut ffn_txt = String::new();
    for l in 0..2 {
        writeln!(graphs_txt, "l{l:02}_in {d} 192").unwrap();
        writeln!(graphs_txt, "l{l:02}_out 64 {d}").unwrap();
        writeln!(graphs_txt, "l{l:02}_gate_up {d} 256").unwrap();
        writeln!(graphs_txt, "l{l:02}_down {f} {d}").unwrap();
        writeln!(prefill_txt, "l{l:02}_in_p{seq} {d} 192 {seq}").unwrap();
        writeln!(prefill_txt, "l{l:02}_out_p{seq} 64 {d} {seq}").unwrap();
        writeln!(prefill_txt, "l{l:02}_ffn_p{seq} {d} {d} {seq}").unwrap();
        writeln!(ffn_txt, "l{l:02}_ffn {d} {f}").unwrap();
    }
    writeln!(graphs_txt, "head_00 {d} {vocab}").unwrap();
    fs::write(dir.join("graphs.txt"), graphs_txt).unwrap();
    fs::write(dir.join("prefill.txt"), prefill_txt).unwrap();
    fs::write(dir.join("ffn.txt"), ffn_txt).unwrap();
    let write_f32 = |name: &str, v: &[f32]| {
        fs::write(dir.join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    };
    write_f32("host.f32", &vec![1.0; 384]);
    // 2 layers * (256 + 128 + 320 + 192) + head(80) = 1872.
    write_f32("scales.f32", &vec![1.0; 1872]);
    // 2 layers * (256 + 128) = 768.
    write_f32("scales_prefill.f32", &vec![1.0; 768]);

    let opts = ProjectorOptions {
        graphs: Some(dir.clone()),
        dense: None,
        host_fp32: None,
        submission: Submission::Automatic,
        spin_us: 0,
        batch: false,
        prefill: true,
        prefill_size: None,
        outliers: false,
        fused_ffn: true,
        async_reap: false,
    };
    let plan = |sharded: bool| {
        Projector::plan_with_sharding(
            &dir,
            vocab,
            d,
            &opts,
            false,
            if sharded { dx_rt::PathSwitch::On } else { dx_rt::PathSwitch::Off },
            |path, g| {
                let mut m = mock_f32_model(g, g.seq > 1);
                if path.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.contains("_s")) {
                    let out = &mut m.outputs[0];
                    out.channels *= 2;
                    out.bytes *= 2;
                    out.stride *= 2;
                    let axis = if out.shape.len() == 4 { 1 } else { out.shape.len() - 1 };
                    out.shape[axis] *= 2;
                    m.output_bytes *= 2;
                    m.output_arena *= 2;
                }
                Ok(m)
            },
        )
    };

    // Unsharded pack loads cleanly with zero groups.
    let (proj, _) = plan(true).unwrap();
    assert!(proj.ffn_groups.is_empty() && proj.ffn_shards.is_empty());

    // Complete 3-shard set across both decode and S16 prefill layers registers 4 groups of 3.
    let stems = ["l00_ffn", "l01_ffn", "l00_ffn_p4", "l01_ffn_p4"];
    for stem in stems {
        for s in 0..3 {
            fs::write(dir.join(format!("{stem}_s{s}.dxnn")), b"").unwrap();
        }
    }
    let (proj, paths) = plan(true).unwrap();
    assert_eq!(proj.ffn_groups.len(), 4);
    assert_eq!(proj.ffn_shards.len(), 4);
    assert!(proj.ffn_groups.iter().all(|&(_, count)| count == 3));
    assert!(paths.iter().any(|p| p.ends_with("l01_ffn_s2.dxnn")));
    // Explicitly disabling discovery selects the whole-graph bank.
    let (unsharded, _) = plan(false).unwrap();
    assert!(unsharded.ffn_groups.is_empty() && unsharded.ffn_shards.is_empty());

    // Missing tail shard on layer 1 decode must fail (not silently drop a third of hidden channels).
    fs::remove_file(dir.join("l01_ffn_s2.dxnn")).unwrap();
    assert!(plan(true).unwrap_err().message.contains("l01_ffn.dxnn (missing _s2)"));

    // Gap (_s0, _s1, _s3) must fail.
    fs::write(dir.join("l01_ffn_s3.dxnn"), b"").unwrap();
    assert!(plan(true).unwrap_err().message.contains("gap in sharded FFN"));
    fs::remove_file(dir.join("l01_ffn_s3.dxnn")).unwrap();
    fs::write(dir.join("l01_ffn_s2.dxnn"), b"").unwrap();

    // Missing _s0 orphan (_s1, _s2 present) must fail rather than falling back to unsharded.
    fs::remove_file(dir.join("l01_ffn_s0.dxnn")).unwrap();
    assert!(plan(true).unwrap_err().message.contains("missing _s0"));
    fs::write(dir.join("l01_ffn_s0.dxnn"), b"").unwrap();

    // Decode 3 shards vs S16 2 shards mismatch must fail.
    fs::remove_file(dir.join("l01_ffn_p4_s2.dxnn")).unwrap();
    assert!(plan(true).unwrap_err().message.contains("l01_ffn_p4.dxnn (missing _s2)"));

    // Sharded decode paired with unsharded S16 must fail.
    for stem in ["l00_ffn_p4", "l01_ffn_p4"] {
        for s in 0..3 {
            let _ = fs::remove_file(dir.join(format!("{stem}_s{s}.dxnn")));
        }
    }
    assert!(plan(true).unwrap_err().message.contains("FFN shard count mismatch"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn apply_live_residency_handles_compaction_fallback_without_underflow() {
    let f = Fixture::new(false, Sets::Legacy);
    let (mut proj, _) =
        Projector::plan_with_sharding(&f.dir, VOCAB, WIDTH, &f.options(), false, dx_rt::PathSwitch::Off, |_, g| {
            Ok(mock_model(g))
        })
        .unwrap();
    let base_graphs = 500u64 << 20;
    let compact_overhead = 7_500u64 << 10;
    let planned =
        dx_rt::SessionMemory { graph_bytes: base_graphs + compact_overhead, io_bytes: 8 << 20, shared_weight_bytes: 0 };
    proj.check_device_memory(planned).unwrap();

    // When compaction clears at load time, live device_bytes can be strictly below PAGE + planned.graph_bytes.
    let live_io = 4u64 << 20;
    let live_device = super::PAGE + base_graphs + live_io;
    assert!(live_device < super::PAGE + planned.graph_bytes);
    let live = dx_rt::Residency {
        graphs: proj.graphs.len(),
        device_bytes: live_device,
        graph_bytes: base_graphs,
        io_bytes: live_io,
        ..Default::default()
    };
    proj.apply_live_residency(live).unwrap();
    assert_eq!(proj.device_storage.unwrap().graph_bytes, base_graphs);
    assert_eq!(proj.device_storage.unwrap().io_bytes, live_io);

    // Residency exceeding the 3.5 GiB limit is still refused.
    let over = dx_rt::Residency {
        device_bytes: super::RESIDENT_LIMIT,
        graph_bytes: super::RESIDENT_LIMIT - super::PAGE - live_io,
        io_bytes: live_io,
        ..live
    };
    assert!(proj.apply_live_residency(over).unwrap_err().message.contains("3.5 GiB residency limit"));

    // Inconsistent Residency accounting is refused.
    let bad = dx_rt::Residency { device_bytes: live_device + super::PAGE, ..live };
    assert!(proj.apply_live_residency(bad).unwrap_err().message.contains("live residency mismatch"));
}

#[test]
fn invalid_gemma4_sharing_is_refused() {
    struct DirGuard(PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let open_pack = |layer_types: &str, kv_source: [usize; 3], win: usize| -> Result<Vlm> {
        let dir = std::env::temp_dir().join(format!(
            "vlm-gemma4-sharing-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        let _guard = DirGuard(dir.clone());

        let (l, d, ffn, h, kv, hd, ghd, gkv, ple_d, vocab) = (3usize, 64, 96, 4, 2, 8, 16, 2, 16, 32);
        let mut host = vec![1.0f32; ple_d]; // ple_norm
        let mut graphs = String::new();
        let mut matrix_len = 0usize;
        let mut add_graph = |name: &str, inp: usize, out: usize| {
            writeln!(graphs, "{name} {inp} {out}").unwrap();
            matrix_len += inp * out;
        };
        add_graph("ple_proj", d, l * ple_d);
        for (i, &src) in kv_source.iter().enumerate() {
            let full = layer_types.as_bytes()[i] == b'F';
            let shared = src != i;
            let (lhd, kvh) = if full { (ghd, gkv) } else { (hd, kv) };
            host.extend(vec![1.0; 5 * d]); // in, post_attn, pre_ffn, post_ffn, post_ple
            host.extend(vec![1.0; lhd]); // q_norm
            if !shared {
                host.extend(vec![1.0; lhd]); // k_norm
            }
            host.push(1.0); // layer scalar
            let qkv_out = if shared { h * lhd } else { (h + 2 * kvh) * lhd };
            add_graph(&format!("l{i:02}_qkv"), d, qkv_out);
            add_graph(&format!("l{i:02}_o"), h * lhd, d);
            add_graph(&format!("l{i:02}_gate_up"), d, 2 * ffn);
            add_graph(&format!("l{i:02}_down"), ffn, d);
            add_graph(&format!("l{i:02}_ple_gate"), d, ple_d);
            add_graph(&format!("l{i:02}_ple_up"), ple_d, d);
        }
        host.extend(vec![1.0; d]); // final_norm
        host.extend((0..hd / 2).map(|i| 1.0 / 10_000.0f32.powf(2.0 * i as f32 / hd as f32)));
        host.extend((0..ghd / 2).map(|i| 1.0 / 1_000_000.0f32.powf(2.0 * i as f32 / ghd as f32)));
        writeln!(graphs, "head00 {d} {vocab}").unwrap();

        let dims = format!(
            "kind gemma4\nwidth {d}\nffn {ffn}\nlayers {l}\nheads {h}\nkv_heads {kv}\nhead_dim {hd}\n\
             global_head_dim {ghd}\nglobal_kv_heads {gkv}\nple_dim {ple_d}\nwindow {win}\nvocab {vocab}\n\
             eps 0.000001\neos 1 1\nembed_scale 8.0\nple_embed_scale 4.0\nlayer_types {layer_types}\n\
             kv_source 3 {} {} {}\nsoftcap 30.0\nhost_floats {}\n",
            kv_source[0],
            kv_source[1],
            kv_source[2],
            host.len()
        );
        fs::write(dir.join("dims.txt"), dims).unwrap();
        fs::write(dir.join("graphs.txt"), graphs).unwrap();
        fs::write(dir.join("host.f32"), host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        fs::write(dir.join("embed.bf16"), vec![0u8; vocab * d * 2]).unwrap();
        fs::write(dir.join("ple.bf16"), vec![0u8; vocab * l * ple_d * 2]).unwrap();
        fs::write(dir.join("dense.bf16"), vec![0u8; matrix_len * 2]).unwrap();

        let opts = ProjectorOptions {
            graphs: None,
            dense: Some(dir.join("dense.bf16")),
            host_fp32: None,
            submission: Submission::Automatic,
            spin_us: 0,
            batch: false,
            prefill: true,
            prefill_size: None,
            outliers: false,
            fused_ffn: false,
            async_reap: false,
        };
        let proj = Projector::open(&dir, vocab, d, &opts).unwrap();
        Vlm::open(&dir, proj, 64, 1)
    };

    // Baseline valid pack opens cleanly.
    open_pack("SFS", [0, 1, 0], 8).unwrap();

    // (a) Global layer sharing KV from a sliding layer with smaller head_dim/slots.
    let err = open_pack("SFF", [0, 1, 0], 8).expect_err("global layer sharing sliding KV must be rejected");
    assert!(!err.message.is_empty());

    // (b) Own-KV layer placed after a shared layer breaks prefill split().
    let err = open_pack("SSS", [0, 0, 2], 8).expect_err("own-KV layer after shared layer must be rejected");
    assert!(!err.message.is_empty());

    // (c) Forward KV reference (src > i) reads KV before source layer writes it.
    let err = open_pack("SSS", [1, 1, 1], 8).expect_err("forward kv_source reference must be rejected");
    assert!(!err.message.is_empty());

    // (d) Sliding window == 0 causes remainder-by-zero panic in qkv_post.
    let err = open_pack("SFS", [0, 1, 0], 0).expect_err("window == 0 with sliding layer must be rejected");
    assert!(!err.message.is_empty());
}

#[test]
fn head_outliers_reach_every_head_path() {
    use dx_rt_test::MockCard;

    const W: usize = 16;
    const SHARD: usize = 16;
    const VOCAB: usize = 2 * SHARD;

    let p = crate::TestPack::new("vlm-head-outliers");
    p.write("dims.txt", format!("kind qwen3\nwidth {W}\nvocab {VOCAB}\n"));
    p.write("graphs.txt", format!("head00 {W} {SHARD}\nhead01 {W} {SHARD}\n"));
    p.write("scales.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; 2 * (W + SHARD)]));
    p.write("outliers.txt", "head00 2\n");
    let mut outlier_wt = vec![0u16; W * SHARD];
    // Strong BF16 outlier weight on input channel 3 -> vocab token 5 of head00.
    outlier_wt[3 * SHARD + 5] = (10.0f32.to_bits() >> 16) as u16;
    p.write("outliers_wt.bf16", bytemuck::cast_slice::<u16, u8>(&outlier_wt));

    crate::test_dxnn::write_dxnn(&p.0.join("head00.dxnn"), 1, W, SHARD, b"h0", 960);
    crate::test_dxnn::write_dxnn(&p.0.join("head01.dxnn"), 1, W, SHARD, b"h1", 960);

    let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
    {
        let mut c = card.lock().unwrap();
        c.exec_inf_us = Some(10);
        c.eval = Some(Box::new(|slot, inp, out| {
            let read_f32 = |idx: usize| {
                let at = idx * 4;
                f32::from_le_bytes(inp[at..at + 4].try_into().unwrap())
            };
            let write_f32 = |buf: &mut [u8], idx: usize, val: f32| {
                let at = idx * 4;
                buf[at..at + 4].copy_from_slice(&val.to_le_bytes());
            };
            match slot {
                0 => out[..SHARD * 4].copy_from_slice(&inp[..W * 4]),
                1 => {
                    for o in 0..SHARD {
                        write_f32(out, o, read_f32(o) + if o == 2 { 2.0 } else { 0.0 });
                    }
                }
                2 => {
                    out[..SHARD * 4].copy_from_slice(&inp[..W * 4]);
                    for o in 0..SHARD {
                        write_f32(out, SHARD + o, read_f32(o) + if o == 2 { 2.0 } else { 0.0 });
                    }
                }
                other => panic!("unexpected mock slot {other}"),
            }
        }));
    }

    let open = |batch: bool| {
        let opts = ProjectorOptions {
            graphs: Some(p.0.clone()),
            dense: None,
            host_fp32: None,
            prefill_size: None,
            submission: Submission::Fast,
            spin_us: 0,
            batch,
            prefill: false,
            outliers: true,
            fused_ffn: false,
            async_reap: false,
        };
        Projector::open(&p.0, VOCAB, W, &opts)
    };

    let mut x = [0.25f32; W];
    x[3] = 4.0;

    let (unbatched_logits, unbatched_argmax) = match open(false) {
        Err(err) => {
            assert!(!err.to_string().is_empty());
            let err_batched = open(true).err().expect("batched open must also reject head outliers");
            assert!(!err_batched.to_string().is_empty());
            return;
        }
        Ok(mut proj) => {
            let mut logits = vec![0.0f32; VOCAB];
            proj.head(&x, &mut logits, &mut Timing::default()).unwrap();
            let argmax = proj.head_argmax(&x, &mut Timing::default()).unwrap();
            (logits, argmax)
        }
    };

    let (batched_logits, batched_argmax) = {
        let mut proj = open(true).unwrap();
        let mut logits = vec![0.0f32; VOCAB];
        proj.head(&x, &mut logits, &mut Timing::default()).unwrap();
        let argmax = proj.head_argmax(&x, &mut Timing::default()).unwrap();
        (logits, argmax)
    };

    let want_argmax = super::math::argmax(&unbatched_logits);
    assert_eq!(want_argmax, 5, "outlier weight on head00 should make token 5 the argmax");
    for (i, (&a, &b)) in unbatched_logits.iter().zip(&batched_logits).enumerate() {
        assert!((a - b).abs() <= 1e-5, "batched head diverged from unbatched head at token {i}: {b} vs {a}");
    }
    assert_eq!(unbatched_argmax, want_argmax, "unbatched head_argmax dropped head00 outliers");
    assert_eq!(batched_argmax, want_argmax, "batched head_argmax dropped head00 outliers");
}

#[test]
fn gemma4_sliding_head_dim_larger_than_global_works() {
    let p = crate::TestPack::new("vlm-gemma4-hd-gt-ghd");
    let (l, d, ffn, h, kv, hd, ghd, gkv, ple_d, win, vocab) = (3usize, 64, 96, 4, 2, 16, 8, 2, 16, 8, 32);
    let mut host = vec![1.0f32; ple_d];
    let mut graphs = String::new();
    let mut matrix_len = 0usize;
    let mut add_graph = |name: &str, inp: usize, out: usize| {
        writeln!(graphs, "{name} {inp} {out}").unwrap();
        matrix_len += inp * out;
    };
    add_graph("ple_proj", d, l * ple_d);
    for i in 0..l {
        let full = i == 1;
        let shared = i == 2;
        let (lhd, kvh) = if full { (ghd, gkv) } else { (hd, kv) };
        host.extend(vec![1.0; 5 * d]);
        host.extend(vec![1.0; lhd]);
        if !shared {
            host.extend(vec![1.0; lhd]);
        }
        host.push(1.0);
        let qkv_out = if shared { h * lhd } else { (h + 2 * kvh) * lhd };
        add_graph(&format!("l{i:02}_qkv"), d, qkv_out);
        add_graph(&format!("l{i:02}_o"), h * lhd, d);
        add_graph(&format!("l{i:02}_gate_up"), d, 2 * ffn);
        add_graph(&format!("l{i:02}_down"), ffn, d);
        add_graph(&format!("l{i:02}_ple_gate"), d, ple_d);
        add_graph(&format!("l{i:02}_ple_up"), ple_d, d);
    }
    host.extend(vec![1.0; d]);
    host.extend((0..hd / 2).map(|i| 1.0 / 10_000.0f32.powf(2.0 * i as f32 / hd as f32)));
    host.extend((0..ghd / 2).map(|i| 1.0 / 1_000_000.0f32.powf(2.0 * i as f32 / ghd as f32)));
    writeln!(graphs, "head00 {d} {vocab}").unwrap();

    let dims = format!(
        "kind gemma4\nwidth {d}\nffn {ffn}\nlayers {l}\nheads {h}\nkv_heads {kv}\nhead_dim {hd}\n\
         global_head_dim {ghd}\nglobal_kv_heads {gkv}\nple_dim {ple_d}\nwindow {win}\nvocab {vocab}\n\
         eps 0.000001\neos 1 1\nembed_scale 8.0\nple_embed_scale 4.0\nlayer_types SFS\n\
         kv_source 3 0 1 0\nsoftcap 30.0\nhost_floats {}\n",
        host.len()
    );
    p.write("dims.txt", dims);
    p.write("graphs.txt", graphs);
    p.write("host.f32", bytemuck::cast_slice::<f32, u8>(&host));
    let write_bf16 = |name: &str, n: usize, mut seed: u32| {
        let bytes: Vec<u8> = (0..n)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * 0.1;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        p.write(name, bytes);
    };
    write_bf16("embed.bf16", vocab * d, 11);
    write_bf16("ple.bf16", vocab * l * ple_d, 23);
    write_bf16("dense.bf16", matrix_len, 37);

    let open = || {
        let opts = ProjectorOptions {
            graphs: None,
            dense: Some(p.0.join("dense.bf16")),
            host_fp32: None,
            submission: Submission::Automatic,
            spin_us: 0,
            batch: false,
            prefill: true,
            prefill_size: None,
            outliers: false,
            fused_ffn: false,
            async_reap: false,
        };
        let proj = Projector::open(&p.0, vocab, d, &opts).unwrap();
        Vlm::open(&p.0, proj, 32, 1).unwrap()
    };
    let prompt = [2i64, 5, 7, 11];
    let mut dec = open();
    for (pos, &tok) in prompt.iter().enumerate() {
        dec.forward(tok, pos, pos + 1 == prompt.len(), &mut Timing::default()).unwrap();
    }
    let mut pf = open();
    assert!(pf.prefill(&prompt, &mut Timing::default()).unwrap());
    assert!(same(&dec.logits, &pf.logits));
}

#[test]
fn gemma4_rejects_mismatched_decode_and_prefill_graph_shapes() {
    let build = |tag: &str, bad_qkv_decode: bool, bad_gu_prefill: bool| {
        let p = crate::TestPack::new(&format!("vlm-gemma4-bad-shape-{tag}"));
        let (l, d, ffn, h, kv, hd, ghd, gkv, ple_d, win, vocab) = (1usize, 64, 96, 4, 2, 8, 16, 2, 16, 8, 32);
        let mut host = vec![1.0f32; ple_d];
        host.extend(vec![1.0; 5 * d + 2 * hd + 1]);
        host.extend(vec![1.0; d + hd / 2 + ghd / 2]);
        let qkv_out = if bad_qkv_decode { h * hd - 4 } else { (h + 2 * kv) * hd };
        let gu_pf_out = if bad_gu_prefill { 2 * ffn + 32 } else { 2 * ffn };
        let graphs = format!(
            "ple_proj {d} {ple_d}\nl00_qkv {d} {qkv_out}\nl00_o {} {d}\nl00_gate_up {d} {}\n\
             l00_down {ffn} {d}\nl00_ple_gate {d} {ple_d}\nl00_ple_up {ple_d} {d}\nhead00 {d} {vocab}\n",
            h * hd,
            2 * ffn
        );
        let prefill = format!(
            "ple_proj_p16 {d} {ple_d} 16\nl00_qkv_p16 {d} {qkv_out} 16\nl00_o_p16 {} {d} 16\n\
             l00_gate_up_p16 {d} {gu_pf_out} 16\nl00_down_p16 {ffn} {d} 16\n\
             l00_ple_gate_p16 {d} {ple_d} 16\nl00_ple_up_p16 {ple_d} {d} 16\n",
            h * hd
        );
        let dims = format!(
            "kind gemma4\nwidth {d}\nffn {ffn}\nlayers {l}\nheads {h}\nkv_heads {kv}\nhead_dim {hd}\n\
             global_head_dim {ghd}\nglobal_kv_heads {gkv}\nple_dim {ple_d}\nwindow {win}\nvocab {vocab}\n\
             eps 0.000001\neos 1 1\nembed_scale 8.0\nple_embed_scale 4.0\nlayer_types S\n\
             kv_source 1 0\nsoftcap 30.0\nhost_floats {}\n",
            host.len()
        );
        p.write("dims.txt", dims);
        p.write("graphs.txt", graphs);
        p.write("prefill.txt", prefill);
        p.write("host.f32", bytemuck::cast_slice::<f32, u8>(&host));
        p.write("embed.bf16", vec![0u8; vocab * d * 2]);
        p.write("ple.bf16", vec![0u8; vocab * l * ple_d * 2]);
        let decode_scales = (d + ple_d)
            + (d + qkv_out)
            + (h * hd + d)
            + (d + 2 * ffn)
            + (ffn + d)
            + (d + ple_d)
            + (ple_d + d)
            + (d + vocab);
        let prefill_scales =
            (d + ple_d) + (d + qkv_out) + (h * hd + d) + (d + gu_pf_out) + (ffn + d) + (d + ple_d) + (ple_d + d);
        p.write("scales.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; decode_scales]));
        p.write("scales_prefill.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; prefill_scales]));
        let opts = ProjectorOptions {
            graphs: Some(p.0.clone()),
            dense: None,
            host_fp32: None,
            submission: Submission::Automatic,
            spin_us: 0,
            batch: false,
            prefill: true,
            prefill_size: None,
            outliers: false,
            fused_ffn: false,
            async_reap: false,
        };
        let (proj, _) = Projector::plan(&p.0, vocab, d, &opts, false, |_, g| Ok(mock_f32_model(g, g.seq > 1))).unwrap();
        Vlm::open(&p.0, proj, 32, 1)
    };

    assert!(build("ok", false, false).is_ok());
    assert!(build("short-qkv", true, false).is_err());
    assert!(build("wide-pf-gu", false, true).is_err());
}

#[test]
fn run_legacy_batch_rejects_short_buffers_and_seq1_device_graph() {
    let f = Fixture::new(false, Sets::Dense);
    let mut proj = f.open(1).proj;
    let g = proj.id("l00_qkv").unwrap();
    let (inp, out) = (proj.graphs[g].input, proj.graphs[g].output);
    let mut t = Timing::default();
    assert!(proj.run_batch(g, &vec![0.0; inp], 2, &mut vec![0.0; 2 * out], &mut t).is_err());
    assert!(proj.run_batch(g, &vec![0.0; 2 * inp], 2, &mut vec![0.0; out], &mut t).is_err());
    assert!(proj.run_batch(g, &[], 0, &mut [], &mut t).is_err());

    let f_dev = Fixture::new(false, Sets::Legacy);
    let mut opts = f_dev.options();
    opts.prefill = false;
    let (mut dev_proj, _) =
        Projector::plan(&f_dev.dir, VOCAB, WIDTH, &opts, false, |_, g| Ok(mock_f32_model(g, false))).unwrap();
    let g_seq1 = dev_proj.id("l00_qkv").unwrap();
    assert_eq!(dev_proj.graphs[g_seq1].seq, 1);
    assert!(
        dev_proj
            .run_batch(
                g_seq1,
                &vec![0.0; dev_proj.graphs[g_seq1].input],
                1,
                &mut vec![0.0; dev_proj.graphs[g_seq1].output],
                &mut t
            )
            .is_err()
    );
}

#[test]
fn projector_rejects_missing_noncontiguous_or_oversized_head_shards() {
    let make_opts = |dir: &PathBuf| ProjectorOptions {
        graphs: Some(dir.clone()),
        dense: None,
        host_fp32: None,
        submission: Submission::Automatic,
        spin_us: 0,
        batch: false,
        prefill: false,
        prefill_size: None,
        outliers: false,
        fused_ffn: false,
        async_reap: false,
    };
    for (tag, graphs_txt, scale_n) in [
        ("missing-head", "l00_qkv 64 64\n", 128usize),
        ("non-contiguous", "head00 64 16\nl00_qkv 64 64\nhead01 64 16\n", 288),
        ("oversized-head", "l00_qkv 64 64\nhead00 64 64\n", 256),
    ] {
        let p = crate::TestPack::new(&format!("vlm-bad-head-{tag}"));
        p.write("graphs.txt", graphs_txt);
        p.write("scales.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; scale_n]));
        assert!(
            Projector::plan(&p.0, 32, 64, &make_opts(&p.0), false, |_, g| Ok(mock_f32_model(g, false))).is_err(),
            "expected head case {tag} to fail"
        );
    }
}

#[test]
fn qwen3_rejects_invalid_attention_head_dims() {
    for (from, to) in [("kv_heads 2\n", "kv_heads 0\n"), ("heads 4\n", "heads 5\n")] {
        let f = Fixture::new(false, Sets::Dense);
        let dims = fs::read_to_string(f.dir.join("dims.txt")).unwrap().replace(from, to);
        fs::write(f.dir.join("dims.txt"), dims).unwrap();
        let proj = Projector::open(&f.dir, VOCAB, WIDTH, &f.options()).unwrap();
        assert!(Vlm::open(&f.dir, proj, CONTEXT, 1).is_err(), "expected {to:?} to fail");
    }
}
