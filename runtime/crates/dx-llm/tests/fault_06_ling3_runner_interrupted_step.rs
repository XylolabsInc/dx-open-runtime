// SPDX-License-Identifier: Apache-2.0
//! `dx_llm::ling3::runner::Runner::step` must poison the runner
//! after a mid-step NPU failure until `reset()`, and `Runner::generate` must not panic when
//! `max_new = usize::MAX` with an EOS token.

use dx_llm::ling3::runner::{HostLayer, HostMixer, HostRouter, HostWeights, Ling3Npu, Proj, Runner};
use dx_llm::ling3::{Config, Mixer, kda, mla, route};
use dx_llm::{Error, Result};

const TINY_CONFIG: &str = r#"{"model_type": "bailing_hybrid", "hidden_size": 32, "num_hidden_layers": 4, "vocab_size": 50,
    "num_attention_heads": 2, "head_dim": 8, "short_conv_kernel_size": 4, "kda_lower_bound": -5,
    "kda_safe_gate": true, "no_kda_lora": true, "layer_group_size": 4, "q_lora_rank": 8,
    "kv_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8,
    "rope_theta": 10000, "rope_interleave": true, "rope_scaling": null, "num_experts": 16,
    "num_experts_per_tok": 4, "n_group": 4, "topk_group": 2, "routed_scaling_factor": 2.5,
    "first_k_dense_replace": 1, "intermediate_size": 64, "moe_intermediate_size": 16,
    "moe_shared_expert_intermediate_size": 16, "rms_norm_eps": 1e-06, "score_function": "sigmoid",
    "gated_attention_proj_granularity_type": "head_wise", "num_nextn_predict_layers": 0,
    "use_qkv_bias": false}"#;

fn values(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 8_388_608.0 - 1.0) * scale
        })
        .collect()
}

fn tiny_weights(cfg: &Config) -> HostWeights {
    let (h, k, m) = (cfg.hidden_size, cfg.kda_shape(), cfg.mla_shape());
    let ones = |n| vec![1.0f32; n];
    let layers = (0..cfg.num_hidden_layers)
        .map(|i| {
            let seed = 100 * i as u32;
            let mixer = match cfg.mixer(i) {
                Mixer::Kda => {
                    let (n, t) = (k.width(), k.taps);
                    let conv = values(seed + 1, 3 * n * t, 0.5);
                    HostMixer::Kda(
                        kda::Weights::new(
                            k,
                            &conv[..n * t],
                            &conv[n * t..2 * n * t],
                            &conv[2 * n * t..],
                            &values(seed + 2, k.heads, 1.0),
                            &values(seed + 3, n, 1.0),
                            &ones(k.head_dim),
                        )
                        .unwrap(),
                    )
                }
                Mixer::Mla => {
                    let kv_b = values(seed + 4, m.heads * (m.nope + m.v_dim) * m.kv_rank, 0.3);
                    let fold = mla::Fold { uk: true, uv: false };
                    HostMixer::Mla(mla::Weights::with_fold(m, fold, &ones(m.q_rank), &ones(m.kv_rank), &kv_b).unwrap())
                }
            };
            let router = cfg.is_moe(i).then(|| HostRouter {
                gate: values(seed + 5, cfg.num_experts * h, 0.3),
                router: route::Router::new(cfg.route_shape(), &values(seed + 6, cfg.num_experts, 0.05)).unwrap(),
            });
            HostLayer { input_norm: ones(h), post_norm: ones(h), mixer, router }
        })
        .collect();
    let embed = values(7, cfg.vocab_size * h, 1.0).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    HostWeights { embed, final_norm: ones(h), layers }
}

fn fill(x: &[f32], out: &mut [f32], salt: f32) {
    let s: f32 = x.iter().sum::<f32>() * 0.01 + salt;
    for (j, o) in out.iter_mut().enumerate() {
        *o = ((j as f32 + 1.0) * 0.37 + s).sin() * 0.5;
    }
}

struct FaultyNpu {
    fail_at: Option<(usize, Proj)>,
    force_winner: Option<usize>,
}

impl Ling3Npu for FaultyNpu {
    fn proj(&mut self, layer: usize, p: Proj, x: &[f32], out: &mut [f32]) -> Result<()> {
        if self.fail_at == Some((layer, p)) {
            return Err(Error::runtime("injected NPU projection error"));
        }
        fill(x, out, layer as f32);
        Ok(())
    }

    fn experts(&mut self, _layer: usize, ids: &[usize], x: &[f32], out: &mut [f32]) -> Result<()> {
        for (e, o) in ids.iter().zip(out.chunks_exact_mut(x.len())) {
            fill(x, o, *e as f32);
        }
        Ok(())
    }

    fn head(&mut self, x: &[f32], logits: &mut [f32]) -> Result<()> {
        if let Some(winner) = self.force_winner {
            logits.fill(-1.0);
            logits[winner] = 10.0;
        } else {
            fill(x, logits, 0.5);
        }
        Ok(())
    }
}

#[test]
fn interrupted_step_poisons_runner_until_reset() {
    let cfg = Config::parse(TINY_CONFIG).unwrap();
    let weights = tiny_weights(&cfg);

    let mut clean = Runner::new(cfg.clone(), weights.clone(), 16, 1).unwrap();
    let mut clean_npu = FaultyNpu { fail_at: None, force_winner: None };
    let expected: Vec<u32> = clean.step(&mut clean_npu, 3).unwrap().iter().map(|v| v.to_bits()).collect();

    let mut runner = Runner::new(cfg, weights, 16, 1).unwrap();
    // The first projection can fail before there is any state to reset.
    let mut first = FaultyNpu { fail_at: Some((0, Proj::KdaIn)), force_winner: None };
    assert!(runner.step(&mut first, 3).is_err());
    first.fail_at = None;
    let retry: Vec<u32> = runner.step(&mut first, 3).unwrap().iter().map(|v| v.to_bits()).collect();
    assert_eq!(retry, expected);
    runner.reset();

    // Layer 0 mutates KDA conv and delta state before layer 1 fails.
    let mut npu = FaultyNpu { fail_at: Some((1, Proj::KdaIn)), force_winner: None };
    assert!(runner.step(&mut npu, 3).is_err());
    assert_eq!(runner.position(), 0);

    // Without reset(), calling step() again would run over half-mutated layer state.
    npu.fail_at = None;
    assert!(
        runner.step(&mut npu, 3).is_err(),
        "step() after a mid-step NPU failure must refuse to continue until reset()",
    );

    // After reset(), state is clean and matches the reference runner bit-for-bit.
    runner.reset();
    let recovered: Vec<u32> = runner.step(&mut npu, 3).unwrap().iter().map(|v| v.to_bits()).collect();
    assert_eq!(recovered, expected);
}

#[test]
fn generate_with_usize_max_stops_at_eos_without_panicking() {
    let cfg = Config::parse(TINY_CONFIG).unwrap();
    let mut runner = Runner::new(cfg.clone(), tiny_weights(&cfg), 16, 1).unwrap();
    let mut npu = FaultyNpu { fail_at: None, force_winner: Some(7) };

    let out = runner.generate(&mut npu, &[1], usize::MAX, Some(7), |_, _| {}).unwrap();
    assert_eq!(out, vec![7]);
}
