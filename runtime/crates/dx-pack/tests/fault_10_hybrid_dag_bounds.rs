// SPDX-License-Identifier: Apache-2.0
//! `HybridGraphExecutor::run` must return `Err` instead of
//! panicking on short weight/bias tensors (`LayerNorm`, `ShortConv`), zero last dimensions
//! (`RoPE`, `SwiGLU`, `GeGLU`, `Softmax`), and invalid or out-of-bounds `Scatter` indices.

use dx_pack::*;
use std::collections::BTreeMap;

fn single_op_dag(op: DagOp, in_shape: Vec<usize>, out_shape: Vec<usize>) -> HybridDag {
    HybridDag {
        inputs: vec![DagTensorSpec { name: "x".into(), dtype: HostDType::F32, shape: in_shape }],
        outputs: vec![DagTensorSpec { name: "y".into(), dtype: HostDType::F32, shape: out_shape }],
        nodes: vec![DagNode { id: "n0".into(), op, inputs: vec!["x".into()], outputs: vec!["y".into()] }],
    }
}

#[test]
fn layer_norm_rejects_short_weight_and_bias() {
    let mut backend = MockGraphBackend::default();
    let x = TensorValue::new(vec![2, 4], vec![1.0; 8]).unwrap();

    let dag_w = single_op_dag(
        DagOp::LayerNorm { eps: 1e-5, weight_tensor: Some("w".into()), bias_tensor: None },
        vec![2, 4],
        vec![2, 4],
    );
    let exec_w = HybridGraphExecutor::new(dag_w).unwrap().with_host_tensor("w", vec![1.0, 2.0]);
    let mut inputs = BTreeMap::new();
    inputs.insert("x".into(), x.clone());
    assert!(exec_w.run(&mut backend, inputs).is_err(), "short LayerNorm weight must return Err");

    let dag_b = single_op_dag(
        DagOp::LayerNorm { eps: 1e-5, weight_tensor: None, bias_tensor: Some("b".into()) },
        vec![2, 4],
        vec![2, 4],
    );
    let exec_b = HybridGraphExecutor::new(dag_b).unwrap().with_host_tensor("b", vec![0.0, 1.0]);
    let mut inputs = BTreeMap::new();
    inputs.insert("x".into(), x);
    assert!(exec_b.run(&mut backend, inputs).is_err(), "short LayerNorm bias must return Err");
}

#[test]
fn short_conv_rejects_short_weight_and_bias() {
    let mut backend = MockGraphBackend::default();
    let x = TensorValue::new(vec![3, 4], vec![1.0; 12]).unwrap();

    let dag_w = single_op_dag(
        DagOp::ShortConv {
            kernel_size: 2,
            channels: 4,
            causal: true,
            weight_tensor: Some("w".into()),
            bias_tensor: None,
        },
        vec![3, 4],
        vec![3, 4],
    );
    let exec_w = HybridGraphExecutor::new(dag_w).unwrap().with_host_tensor("w", vec![1.0; 4]);
    let mut inputs = BTreeMap::new();
    inputs.insert("x".into(), x.clone());
    assert!(exec_w.run(&mut backend, inputs).is_err(), "short ShortConv weight must return Err");

    let dag_b = single_op_dag(
        DagOp::ShortConv {
            kernel_size: 2,
            channels: 4,
            causal: true,
            weight_tensor: None,
            bias_tensor: Some("b".into()),
        },
        vec![3, 4],
        vec![3, 4],
    );
    let exec_b = HybridGraphExecutor::new(dag_b).unwrap().with_host_tensor("b", vec![0.0; 2]);
    let mut inputs = BTreeMap::new();
    inputs.insert("x".into(), x);
    assert!(exec_b.run(&mut backend, inputs).is_err(), "short ShortConv bias must return Err");
}

#[test]
fn zero_trailing_dim_rejected_without_panicking() {
    let mut backend = MockGraphBackend::default();
    let empty_last = TensorValue::new(vec![2, 0], vec![]).unwrap();
    let ops = [
        DagOp::RoPE { head_dim: 2, rope_theta: 10_000.0, interleaved: false, position_offset: 0, cos_sin_tensor: None },
        DagOp::SwiGLU { split_dim: None },
        DagOp::GeGLU { approximate: false, split_dim: None },
        DagOp::Softmax { axis: -1, temperature: 1.0 },
    ];
    for op in ops {
        let dag = single_op_dag(op, vec![2, 0], vec![2, 0]);
        let exec = HybridGraphExecutor::new(dag).unwrap();
        let mut inputs = BTreeMap::new();
        inputs.insert("x".into(), empty_last.clone());
        assert!(exec.run(&mut backend, inputs).is_err(), "zero trailing dim must return Err, not panic");
    }
}

#[test]
fn scatter_rejects_overflowing_row_index() {
    let mut backend = MockGraphBackend::default();
    let dag = HybridDag {
        inputs: vec![
            DagTensorSpec { name: "base".into(), dtype: HostDType::F32, shape: vec![2, 4] },
            DagTensorSpec { name: "updates".into(), dtype: HostDType::F32, shape: vec![1, 4] },
        ],
        outputs: vec![DagTensorSpec { name: "out".into(), dtype: HostDType::F32, shape: vec![2, 4] }],
        nodes: vec![DagNode {
            id: "scatter".into(),
            op: DagOp::Scatter { axis: 0, indices_tensor: Some("idx".into()) },
            inputs: vec!["base".into(), "updates".into()],
            outputs: vec!["out".into()],
        }],
    };
    // `1e30f32 as usize` saturates to `usize::MAX`, causing `dst_row * row_len` to overflow without checked_mul.
    let exec = HybridGraphExecutor::new(dag).unwrap().with_host_tensor("idx", vec![1e30f32]);
    let mut inputs = BTreeMap::new();
    inputs.insert("base".into(), TensorValue::new(vec![2, 4], vec![0.0; 8]).unwrap());
    inputs.insert("updates".into(), TensorValue::new(vec![1, 4], vec![1.0; 4]).unwrap());
    assert!(exec.run(&mut backend, inputs).is_err(), "overflowing Scatter row index must return Err, not panic");
}

#[test]
fn scatter_rejects_oob_row_index_when_row_len_is_zero() {
    let mut backend = MockGraphBackend::default();
    let dag = HybridDag {
        inputs: vec![
            DagTensorSpec { name: "base".into(), dtype: HostDType::F32, shape: vec![2, 0] },
            DagTensorSpec { name: "updates".into(), dtype: HostDType::F32, shape: vec![1, 0] },
        ],
        outputs: vec![DagTensorSpec { name: "out".into(), dtype: HostDType::F32, shape: vec![2, 0] }],
        nodes: vec![DagNode {
            id: "scatter".into(),
            op: DagOp::Scatter { axis: 0, indices_tensor: Some("idx".into()) },
            inputs: vec!["base".into(), "updates".into()],
            outputs: vec!["out".into()],
        }],
    };
    let exec = HybridGraphExecutor::new(dag).unwrap().with_host_tensor("idx", vec![5.0f32]);
    let mut inputs = BTreeMap::new();
    inputs.insert("base".into(), TensorValue::new(vec![2, 0], vec![]).unwrap());
    inputs.insert("updates".into(), TensorValue::new(vec![1, 0], vec![]).unwrap());
    assert!(
        exec.run(&mut backend, inputs).is_err(),
        "out-of-bounds Scatter row index must fail even when row_len == 0",
    );
}

#[test]
fn scatter_rejects_negative_nan_inf_fractional_and_saturating_indices() {
    let mut backend = MockGraphBackend::default();
    let bad_indices = [-1.0f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5, usize::MAX as f32];

    // 2D Scatter with host `indices_tensor`
    for bad in bad_indices {
        let dag = HybridDag {
            inputs: vec![
                DagTensorSpec { name: "base".into(), dtype: HostDType::F32, shape: vec![2, 4] },
                DagTensorSpec { name: "updates".into(), dtype: HostDType::F32, shape: vec![1, 4] },
            ],
            outputs: vec![DagTensorSpec { name: "out".into(), dtype: HostDType::F32, shape: vec![2, 4] }],
            nodes: vec![DagNode {
                id: "scatter".into(),
                op: DagOp::Scatter { axis: 0, indices_tensor: Some("idx".into()) },
                inputs: vec!["base".into(), "updates".into()],
                outputs: vec!["out".into()],
            }],
        };
        let exec = HybridGraphExecutor::new(dag).unwrap().with_host_tensor("idx", vec![bad]);
        let mut inputs = BTreeMap::new();
        inputs.insert("base".into(), TensorValue::new(vec![2, 4], vec![0.0; 8]).unwrap());
        inputs.insert("updates".into(), TensorValue::new(vec![1, 4], vec![9.0; 4]).unwrap());
        assert!(exec.run(&mut backend, inputs).is_err(), "2D Scatter must reject index {bad:?}");
    }

    // 1D Scatter with 3-input `[base, indices, updates]` form
    for bad in bad_indices {
        let dag = HybridDag {
            inputs: vec![
                DagTensorSpec { name: "base".into(), dtype: HostDType::F32, shape: vec![4] },
                DagTensorSpec { name: "indices".into(), dtype: HostDType::F32, shape: vec![1] },
                DagTensorSpec { name: "updates".into(), dtype: HostDType::F32, shape: vec![1] },
            ],
            outputs: vec![DagTensorSpec { name: "out".into(), dtype: HostDType::F32, shape: vec![4] }],
            nodes: vec![DagNode {
                id: "scatter".into(),
                op: DagOp::Scatter { axis: 0, indices_tensor: None },
                inputs: vec!["base".into(), "indices".into(), "updates".into()],
                outputs: vec!["out".into()],
            }],
        };
        let exec = HybridGraphExecutor::new(dag).unwrap();
        let mut inputs = BTreeMap::new();
        inputs.insert("base".into(), TensorValue::new(vec![4], vec![0.0; 4]).unwrap());
        inputs.insert("indices".into(), TensorValue::new(vec![1], vec![bad]).unwrap());
        inputs.insert("updates".into(), TensorValue::new(vec![1], vec![9.0]).unwrap());
        assert!(exec.run(&mut backend, inputs).is_err(), "1D Scatter must reject index {bad:?}");
    }

    // Valid index still succeeds
    let dag = HybridDag {
        inputs: vec![
            DagTensorSpec { name: "base".into(), dtype: HostDType::F32, shape: vec![4] },
            DagTensorSpec { name: "indices".into(), dtype: HostDType::F32, shape: vec![1] },
            DagTensorSpec { name: "updates".into(), dtype: HostDType::F32, shape: vec![1] },
        ],
        outputs: vec![DagTensorSpec { name: "out".into(), dtype: HostDType::F32, shape: vec![4] }],
        nodes: vec![DagNode {
            id: "scatter".into(),
            op: DagOp::Scatter { axis: 0, indices_tensor: None },
            inputs: vec!["base".into(), "indices".into(), "updates".into()],
            outputs: vec!["out".into()],
        }],
    };
    let exec = HybridGraphExecutor::new(dag).unwrap();
    let mut inputs = BTreeMap::new();
    inputs.insert("base".into(), TensorValue::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]).unwrap());
    inputs.insert("indices".into(), TensorValue::new(vec![1], vec![2.0]).unwrap());
    inputs.insert("updates".into(), TensorValue::new(vec![1], vec![9.0]).unwrap());
    let out = exec.run(&mut backend, inputs).unwrap();
    assert_eq!(out["out"].data, vec![1.0, 2.0, 9.0, 4.0]);
}
