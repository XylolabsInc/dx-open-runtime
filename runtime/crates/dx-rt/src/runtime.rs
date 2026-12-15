// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Single-model convenience API with host buffers for every named tensor.

use crate::{Error, Residency, Result, Session, Submission};
use dx_uapi::Response;
use dxnn::{DType, Model, Tensor};
use std::path::Path;

#[derive(Debug)]
enum HostData {
    F32(Vec<f32>),
    U8(Vec<u8>),
}

impl HostData {
    fn new(t: &Tensor) -> Self {
        match t.dtype {
            DType::F32 => HostData::F32(vec![0.0; t.elements()]),
            DType::U8 | DType::I8 => HostData::U8(vec![0; t.logical_bytes()]),
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            HostData::F32(v) => bytemuck::cast_slice(v),
            HostData::U8(v) => v,
        }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        match self {
            HostData::F32(v) => bytemuck::cast_slice_mut(v),
            HostData::U8(v) => v,
        }
    }
}

#[derive(Debug)]
pub struct Runtime {
    session: Session,
    inputs: Vec<HostData>,
    outputs: Vec<HostData>,
}

impl Runtime {
    pub fn new(model: &Path, submission: Submission, spin_us: u32) -> Result<Self> {
        let session = Session::new(&[model], submission, spin_us)?;
        let m = session.model(0)?;
        let inputs = m.inputs.iter().map(HostData::new).collect();
        let outputs = m.outputs.iter().map(HostData::new).collect();
        Ok(Self { session, inputs, outputs })
    }

    pub fn model(&self) -> &Model {
        self.session.model(0).expect("one graph")
    }

    pub fn residency(&self) -> Residency {
        self.session.residency()
    }

    fn index(tensors: &[Tensor], name: &str) -> Result<usize> {
        tensors.iter().position(|t| t.name == name).ok_or_else(|| Error::range(format!("no tensor named {name}")))
    }

    /// Logical bytes of an input tensor.
    pub fn input_data(&mut self, name: &str) -> Result<&mut [u8]> {
        let i = Self::index(&self.model().inputs, name)?;
        Ok(self.inputs[i].bytes_mut())
    }

    /// Logical bytes of an output tensor.
    pub fn output_data(&self, name: &str) -> Result<&[u8]> {
        let i = Self::index(&self.model().outputs, name)?;
        Ok(self.outputs[i].bytes())
    }

    pub fn input(&mut self, name: &str) -> Result<&mut [f32]> {
        let i = Self::index(&self.model().inputs, name)?;
        match &mut self.inputs[i] {
            HostData::F32(v) => Ok(v),
            HostData::U8(_) => Err(Error::invalid(format!("{name} is not FP32"))),
        }
    }

    pub fn output(&self, name: &str) -> Result<&[f32]> {
        let i = Self::index(&self.model().outputs, name)?;
        match &self.outputs[i] {
            HostData::F32(v) => Ok(v),
            HostData::U8(_) => Err(Error::invalid(format!("{name} is not FP32"))),
        }
    }

    pub fn run(&mut self) -> Result<Response> {
        let inputs: Vec<&[u8]> = self.inputs.iter().map(HostData::bytes).collect();
        let mut outputs: Vec<&mut [u8]> = self.outputs.iter_mut().map(HostData::bytes_mut).collect();
        self.session.run(0, &inputs, &mut outputs)
    }
}
