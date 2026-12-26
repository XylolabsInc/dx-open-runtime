// SPDX-License-Identifier: Apache-2.0
//! `DxPackArchive::graph_weight_bytes` must respect per-slice
//! `pool_id`, reject overlapping slices with zeroed gaps, and reject overflowing offsets.

use dx_pack::*;
use std::collections::BTreeMap;

fn align_up(n: u64, align: u64) -> u64 {
    (n + align - 1) & !(align - 1)
}

fn encode_dxpk(manifest: &DxPackManifest, sections: &[(SectionKind, Vec<u8>)]) -> Vec<u8> {
    let manifest_bytes = serde_json::to_vec(manifest).unwrap();
    let manifest_crc = crc32fast::hash(&manifest_bytes);

    let toc_offset = HEADER_SIZE as u64;
    let toc_len = (sections.len() * TOC_ENTRY_SIZE) as u64;
    let manifest_offset = align_up(toc_offset + toc_len, PAGE_ALIGN);
    let payload_offset = align_up(manifest_offset + manifest_bytes.len() as u64, PAGE_ALIGN);

    let mut cursor = payload_offset;
    let mut toc_raw = Vec::with_capacity(toc_len as usize);
    let mut offsets = Vec::with_capacity(sections.len());
    for (idx, (kind, raw)) in sections.iter().enumerate() {
        cursor = align_up(cursor, PAGE_ALIGN);
        offsets.push(cursor);
        let crc = crc32fast::hash(raw);
        let digest = sha256_bytes(raw);
        let mut e = [0u8; TOC_ENTRY_SIZE];
        e[0..4].copy_from_slice(&(idx as u32).to_le_bytes());
        e[4..6].copy_from_slice(&(*kind as u16).to_le_bytes());
        e[6] = Compression::None as u8;
        e[7] = TOC_FLAG_PAGE_ALIGNED;
        e[8..16].copy_from_slice(&cursor.to_le_bytes());
        e[16..24].copy_from_slice(&(raw.len() as u64).to_le_bytes());
        e[24..32].copy_from_slice(&(raw.len() as u64).to_le_bytes());
        e[32..36].copy_from_slice(&crc.to_le_bytes());
        e[36..40].copy_from_slice(&crc.to_le_bytes());
        e[40..72].copy_from_slice(&digest);
        toc_raw.extend_from_slice(&e);
        cursor += raw.len() as u64;
    }
    let total_size = cursor;
    let toc_crc = crc32fast::hash(&toc_raw);

    let mut flags = FLAG_HAS_SHA256;
    if !manifest.weight_pools.is_empty() {
        flags |= FLAG_HAS_SHARED_WEIGHT_POOL;
    }

    let mut hdr = [0u8; HEADER_SIZE];
    hdr[0..4].copy_from_slice(DXPK_MAGIC);
    hdr[4..6].copy_from_slice(&DXPK_VERSION.to_le_bytes());
    hdr[6..8].copy_from_slice(&flags.to_le_bytes());
    hdr[8..16].copy_from_slice(&manifest_offset.to_le_bytes());
    hdr[16..24].copy_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
    hdr[24..28].copy_from_slice(&manifest_crc.to_le_bytes());
    hdr[28..32].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    hdr[32..40].copy_from_slice(&toc_offset.to_le_bytes());
    hdr[40..48].copy_from_slice(&payload_offset.to_le_bytes());
    hdr[48..56].copy_from_slice(&total_size.to_le_bytes());
    let hcrc = crc32fast::hash(&hdr[0..56]);
    hdr[56..60].copy_from_slice(&hcrc.to_le_bytes());
    hdr[60..64].copy_from_slice(&toc_crc.to_le_bytes());

    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&toc_raw);
    out.resize(manifest_offset as usize, 0);
    out.extend_from_slice(&manifest_bytes);
    for (off, (_, raw)) in offsets.into_iter().zip(sections.iter()) {
        out.resize(off as usize, 0);
        out.extend_from_slice(raw);
    }
    out
}

fn minimal_arch() -> ArchSpec {
    ArchSpec {
        family: ArchFamily::Qwen3,
        model_name: "test".into(),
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
    }
}

fn graph_desc(
    name: &str,
    rmap_section_id: u32,
    weight_bytes: u32,
    weight_refs: Vec<WeightSliceRef>,
) -> BundledGraphDesc {
    BundledGraphDesc {
        name: name.into(),
        role: GraphRole::Decode,
        target: "M1A_4K".into(),
        npu_graph_name: "linear".into(),
        rmap_section_id,
        meta_section_id: rmap_section_id,
        commands: 1,
        rmap_bytes: 64,
        weight_bytes,
        input_bytes: 64,
        output_bytes: 64,
        output_arena: 64,
        inputs: vec![],
        outputs: vec![],
        weight_refs,
        xylo_ext: None,
    }
}

#[test]
fn graph_weight_bytes_reads_each_slice_from_its_own_pool() {
    let pool0 = vec![0xAAu8; 64];
    let pool1 = vec![0xBBu8; 64];
    let rmap = vec![0x11u8; 64];

    let manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "multi-pool".into(),
        created_by: "test".into(),
        arch: minimal_arch(),
        weight_pools: vec![
            WeightPoolDesc {
                pool_id: 0,
                name: "pool0".into(),
                section_id: 0,
                total_bytes: 64,
                logical_bytes: 64,
                dedup_saved_bytes: 0,
                direct_alias_saved_bytes: 0,
                unique_chunks: 1,
                reused_chunks: 0,
                bitwidths: vec![8],
            },
            WeightPoolDesc {
                pool_id: 1,
                name: "pool1".into(),
                section_id: 1,
                total_bytes: 64,
                logical_bytes: 64,
                dedup_saved_bytes: 0,
                direct_alias_saved_bytes: 0,
                unique_chunks: 1,
                reused_chunks: 0,
                bitwidths: vec![4],
            },
        ],
        graphs: vec![graph_desc(
            "g_multi",
            2,
            128,
            vec![
                WeightSliceRef {
                    pool_id: 0,
                    pool_offset: 0,
                    graph_weight_offset: 0,
                    byte_len: 64,
                    direct_alias: false,
                },
                WeightSliceRef {
                    pool_id: 1,
                    pool_offset: 0,
                    graph_weight_offset: 64,
                    byte_len: 64,
                    direct_alias: false,
                },
            ],
        )],
        host_tensors: vec![],
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: BTreeMap::new(),
    };

    let bytes = encode_dxpk(
        &manifest,
        &[(SectionKind::WeightPool, pool0), (SectionKind::WeightPool, pool1), (SectionKind::GraphRmap, rmap)],
    );
    let archive = DxPackArchive::from_bytes(bytes).unwrap();
    let weights = archive.graph_weight_bytes("g_multi").unwrap();
    assert_eq!(&weights[..64], &[0xAAu8; 64]);
    assert_eq!(&weights[64..128], &[0xBBu8; 64], "second slice must come from pool 1, not pool 0");
}

#[test]
fn graph_weight_bytes_rejects_overlapping_slices_and_overflows() {
    let pool0 = vec![0x55u8; 128];
    let rmap = vec![0x11u8; 64];
    let host = vec![0x22u8; 64];

    let manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "bad-slices".into(),
        created_by: "test".into(),
        arch: minimal_arch(),
        weight_pools: vec![WeightPoolDesc {
            pool_id: 0,
            name: "pool0".into(),
            section_id: 0,
            total_bytes: 128,
            logical_bytes: 128,
            dedup_saved_bytes: 0,
            direct_alias_saved_bytes: 0,
            unique_chunks: 1,
            reused_chunks: 0,
            bitwidths: vec![8],
        }],
        graphs: vec![
            graph_desc(
                "g_overlap",
                1,
                128,
                vec![
                    WeightSliceRef {
                        pool_id: 0,
                        pool_offset: 0,
                        graph_weight_offset: 0,
                        byte_len: 64,
                        direct_alias: false,
                    },
                    WeightSliceRef {
                        pool_id: 0,
                        pool_offset: 64,
                        graph_weight_offset: 0,
                        byte_len: 64,
                        direct_alias: false,
                    },
                ],
            ),
            graph_desc(
                "g_overflow",
                1,
                64,
                vec![WeightSliceRef {
                    pool_id: 0,
                    pool_offset: u64::MAX,
                    graph_weight_offset: 0,
                    byte_len: 64,
                    direct_alias: false,
                }],
            ),
        ],
        host_tensors: vec![HostTensorEntry {
            name: "bad_host".into(),
            dtype: HostDType::F32,
            shape: vec![4],
            role: HostTensorRole::Generic,
            section_id: 2,
            offset_in_section: u64::MAX,
            byte_len: 16,
        }],
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: BTreeMap::new(),
    };

    let bytes = encode_dxpk(
        &manifest,
        &[(SectionKind::WeightPool, pool0), (SectionKind::GraphRmap, rmap), (SectionKind::HostTensor, host)],
    );
    let archive = DxPackArchive::from_bytes(bytes).unwrap();
    assert!(
        archive.graph_weight_bytes("g_overlap").is_err(),
        "overlapping weight slices leaving zeroed tail must fail"
    );
    assert!(archive.graph_weight_bytes("g_overflow").is_err(), "overflowing pool_offset must return Err, not panic");
    assert!(
        archive.host_tensor_bytes("bad_host").is_err(),
        "overflowing host_tensor offset must return Err, not panic"
    );
}
