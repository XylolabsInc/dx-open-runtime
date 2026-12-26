// SPDX-License-Identifier: Apache-2.0
//! `ExecChainScheduler::schedule` must advance `arena_cursor`
//! past each step's output arena, prevent non-adjacent aliased single-core or `ThreeCoreBatch`
//! steps from overwriting later scheduled buffers, check `ThreeCoreBatch` `output_arena`
//! overflow, and resolve aliases across all `ThreeCoreBatch` members.

use dx_pack::*;
use std::collections::BTreeMap;

fn make_graph(name: &str, input_bytes: u32, output_bytes: u32, output_arena: u32) -> BundledGraphDesc {
    BundledGraphDesc {
        name: name.into(),
        role: GraphRole::Decode,
        target: "M1A_4K".into(),
        npu_graph_name: "linear".into(),
        rmap_section_id: 0,
        meta_section_id: 0,
        commands: 1,
        rmap_bytes: 960,
        weight_bytes: 4096,
        input_bytes,
        output_bytes,
        output_arena,
        inputs: vec![],
        outputs: vec![],
        weight_refs: vec![],
        xylo_ext: None,
    }
}

fn make_manifest_with_graphs(graphs: Vec<BundledGraphDesc>) -> DxPackManifest {
    let arch = ArchSpec {
        family: ArchFamily::Qwen3,
        model_name: "sched-test".into(),
        num_layers: 1,
        hidden_size: 64,
        intermediate_size: 128,
        num_attention_heads: 2,
        num_kv_heads: 2,
        head_dim: 32,
        rope_theta: 10_000.0,
        rope_scaling: None,
        norm_eps: 1e-5,
        norm_type: NormKind::RmsNorm,
        activation: ActivationKind::SwiGLU,
        vocab_size: 128,
        max_position_embeddings: 128,
        tie_embeddings: false,
        bos_token_id: None,
        eos_token_ids: vec![],
        layer_kinds: vec![LayerKind::Attention],
        short_conv_kernel: None,
        qk_norm: false,
        sliding_window: None,
        vision_encoder: None,
        audio_encoder: None,
        extra: BTreeMap::new(),
    };
    DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "sched-test".into(),
        created_by: "test".into(),
        arch,
        weight_pools: vec![],
        graphs,
        host_tensors: vec![],
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: BTreeMap::new(),
    }
}

fn make_manifest() -> DxPackManifest {
    make_manifest_with_graphs(vec![
        make_graph("g0", 4096, 4096, 8192),
        make_graph("g1", 4096, 4096, 4096),
        make_graph("g2", 4096, 4096, 4096),
        make_graph("g2_big", 4096, 4096, 8192),
    ])
}

#[test]
fn non_aliased_single_core_steps_do_not_overlap_output_arena() {
    let manifest = make_manifest();
    let plan = SharedWeightPlanner::default().plan(&manifest);
    let spec = ExecChainSpec {
        abi_version: 4,
        max_chain: 8,
        steps: vec![
            ChainStep {
                step_id: 0,
                graph_name: "g0".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 1,
                graph_name: "g1".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
        ],
        aliases: vec![],
        async_pipeline: None,
    };

    let sched = ExecChainScheduler::default().schedule(&spec, &plan).unwrap();
    assert_eq!(sched.slots.len(), 2);
    let s0 = &sched.slots[0];
    let s1 = &sched.slots[1];
    let s0_end = s0.output_offset + u64::from(s0.output_arena);
    assert!(
        s1.input_offset >= s0_end,
        "step 1 input_offset ({}) overlaps step 0 output arena [{}..{})",
        s1.input_offset,
        s0.output_offset,
        s0_end,
    );
}

#[test]
fn aliased_step_does_not_rewind_arena_cursor_into_later_steps() {
    let manifest = make_manifest();
    let plan = SharedWeightPlanner::default().plan(&manifest);
    let spec = ExecChainSpec {
        abi_version: 4,
        max_chain: 8,
        steps: vec![
            ChainStep {
                step_id: 0,
                graph_name: "g0".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: true,
                spin_us: None,
            },
            ChainStep {
                step_id: 1,
                graph_name: "g1".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 2,
                graph_name: "g2".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: true,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 3,
                graph_name: "g1".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
        ],
        aliases: vec![BufferAlias {
            src_step: 0,
            src_output_offset: 0,
            dst_step: 2,
            dst_input_offset: 0,
            byte_len: 4096,
            zero_copy: true,
        }],
        async_pipeline: None,
    };

    let sched = ExecChainScheduler::default().schedule(&spec, &plan).unwrap();
    assert_eq!(sched.slots.len(), 4);
    let s1 = &sched.slots[1];
    let s3 = &sched.slots[3];
    let s1_end = s1.output_offset + u64::from(s1.output_arena);
    assert!(
        s3.input_offset >= s1_end,
        "step 3 input_offset ({}) rewound into step 1 [{}..{})",
        s3.input_offset,
        s1.input_offset,
        s1_end,
    );
}

#[test]
fn non_adjacent_aliased_single_core_step_does_not_overlap_intermediate_step() {
    let manifest = make_manifest();
    let plan = SharedWeightPlanner::default().plan(&manifest);
    let spec = ExecChainSpec {
        abi_version: 4,
        max_chain: 8,
        steps: vec![
            ChainStep {
                step_id: 0,
                graph_name: "g0".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: true,
                spin_us: None,
            },
            ChainStep {
                step_id: 1,
                graph_name: "g1".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 2,
                graph_name: "g2_big".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: true,
                skip_out: false,
                spin_us: None,
            },
        ],
        aliases: vec![BufferAlias {
            src_step: 0,
            src_output_offset: 0,
            dst_step: 2,
            dst_input_offset: 0,
            byte_len: 4096,
            zero_copy: true,
        }],
        async_pipeline: None,
    };

    if let Ok(sched) = ExecChainScheduler::default().schedule(&spec, &plan) {
        let s1 = &sched.slots[1];
        let s2 = &sched.slots[2];
        let s1_start = s1.input_offset;
        let s1_end = s1.output_offset + u64::from(s1.output_arena);
        let s2_out_start = s2.output_offset;
        let s2_out_end = s2.output_offset + u64::from(s2.output_arena);
        assert!(
            s2_out_end <= s1_start || s1_end <= s2_out_start,
            "step 2 output [{}..{}) overlaps step 1 [{}..{})",
            s2_out_start,
            s2_out_end,
            s1_start,
            s1_end,
        );
    }
}

#[test]
fn non_adjacent_aliased_three_core_batch_does_not_overlap_intermediate_step() {
    let manifest = make_manifest();
    let plan = SharedWeightPlanner::default().plan(&manifest);
    let spec = ExecChainSpec {
        abi_version: 4,
        max_chain: 8,
        steps: vec![
            ChainStep {
                step_id: 0,
                graph_name: "g0".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: true,
                spin_us: None,
            },
            ChainStep {
                step_id: 1,
                graph_name: "g1".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 2,
                graph_name: "g1".into(),
                schedule: CoreSchedule::ThreeCoreBatch { batch_group: "b0".into() },
                skip_in: true,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 3,
                graph_name: "g1".into(),
                schedule: CoreSchedule::ThreeCoreBatch { batch_group: "b0".into() },
                skip_in: true,
                skip_out: false,
                spin_us: None,
            },
        ],
        aliases: vec![BufferAlias {
            src_step: 0,
            src_output_offset: 0,
            dst_step: 2,
            dst_input_offset: 0,
            byte_len: 4096,
            zero_copy: true,
        }],
        async_pipeline: None,
    };

    if let Ok(sched) = ExecChainScheduler::default().schedule(&spec, &plan) {
        let s1 = &sched.slots[1];
        let b0 = &sched.slots[2];
        let s1_start = s1.input_offset;
        let s1_end = s1.output_offset + u64::from(s1.output_arena);
        let b0_out_start = b0.output_offset;
        let b0_out_end = b0.output_offset + u64::from(b0.output_arena);
        assert!(
            b0_out_end <= s1_start || s1_end <= b0_out_start,
            "ThreeCoreBatch output [{}..{}) overlaps step 1 [{}..{})",
            b0_out_start,
            b0_out_end,
            s1_start,
            s1_end,
        );
    }
}

#[test]
fn three_core_batch_rejects_output_arena_u32_overflow() {
    let manifest = make_manifest_with_graphs(vec![
        make_graph("big0", 4096, 4096, u32::MAX - 4095),
        make_graph("big1", 4096, 4096, 8192),
    ]);
    let plan = SharedWeightPlanner::default().plan(&manifest);
    let spec = ExecChainSpec {
        abi_version: 4,
        max_chain: 8,
        steps: vec![
            ChainStep {
                step_id: 0,
                graph_name: "big0".into(),
                schedule: CoreSchedule::ThreeCoreBatch { batch_group: "ovf".into() },
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 1,
                graph_name: "big1".into(),
                schedule: CoreSchedule::ThreeCoreBatch { batch_group: "ovf".into() },
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
        ],
        aliases: vec![],
        async_pipeline: None,
    };

    assert!(
        ExecChainScheduler::default().schedule(&spec, &plan).is_err(),
        "ThreeCoreBatch total_out_arena u32 overflow must return Err instead of saturating",
    );
}

#[test]
fn three_core_batch_rejects_conflicting_member_aliases() {
    let manifest = make_manifest();
    let plan = SharedWeightPlanner::default().plan(&manifest);
    let spec = ExecChainSpec {
        abi_version: 4,
        max_chain: 8,
        steps: vec![
            ChainStep {
                step_id: 0,
                graph_name: "g0".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: true,
                spin_us: None,
            },
            ChainStep {
                step_id: 1,
                graph_name: "g1".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: true,
                spin_us: None,
            },
            ChainStep {
                step_id: 2,
                graph_name: "g1".into(),
                schedule: CoreSchedule::ThreeCoreBatch { batch_group: "conflict".into() },
                skip_in: true,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 3,
                graph_name: "g1".into(),
                schedule: CoreSchedule::ThreeCoreBatch { batch_group: "conflict".into() },
                skip_in: true,
                skip_out: false,
                spin_us: None,
            },
        ],
        aliases: vec![
            BufferAlias {
                src_step: 0,
                src_output_offset: 0,
                dst_step: 2,
                dst_input_offset: 0,
                byte_len: 4096,
                zero_copy: true,
            },
            BufferAlias {
                src_step: 1,
                src_output_offset: 0,
                dst_step: 3,
                dst_input_offset: 0,
                byte_len: 4096,
                zero_copy: true,
            },
        ],
        async_pipeline: None,
    };

    assert!(
        ExecChainScheduler::default().schedule(&spec, &plan).is_err(),
        "ThreeCoreBatch members aliasing different input addresses must return Err",
    );
}
