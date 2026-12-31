// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Python module `dx_open`: device queries, model inspection, single-model inference,
//! multi-graph sessions and LLM decoding. Device calls release the GIL.
//!
//! FP32 arrays go in as any buffer-protocol object of float32 (NumPy arrays,
//! `array.array('f')`, `bytes`) and come back as `bytes` (`numpy.frombuffer(b, "<f4")`).

use dx_llm::driver::generate;
use dx_llm::sample::Mt19937_64;
use dx_llm::{Engine, Timing, dense, lfm3};
use dx_rt::{Error, ErrorKind, Submission, Tensor, catch_panic};
use pyo3::exceptions::{PyIndexError, PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::path::PathBuf;

fn py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::InvalidArgument => PyValueError::new_err(e.message),
        ErrorKind::OutOfRange => PyIndexError::new_err(e.message),
        ErrorKind::System(_) => PyOSError::new_err(e.message),
        ErrorKind::Model | ErrorKind::Runtime => PyRuntimeError::new_err(e.message),
    }
}

fn submission(name: &str) -> PyResult<Submission> {
    match name {
        "auto" | "automatic" => Ok(Submission::Automatic),
        "fast" => Ok(Submission::Fast),
        "v2" | "combined" => Ok(Submission::Combined),
        "split" => Ok(Submission::Split),
        _ => Err(PyValueError::new_err(format!("unknown submission mode: {name}"))),
    }
}

fn dtype_name(dtype: dx_rt::DType) -> &'static str {
    match dtype {
        dx_rt::DType::F32 => "float32",
        dx_rt::DType::U8 => "uint8",
        dx_rt::DType::I8 => "int8",
    }
}

fn float_format_ok(fmt: &str) -> bool {
    if cfg!(target_endian = "little") {
        matches!(fmt, "f" | "<f" | "=f" | "@f" | "B")
    } else {
        matches!(fmt, "f" | ">f" | "=f" | "@f" | "B")
    }
}

fn validate_runtime_inputs(
    tensors: &[Tensor],
    entries: Vec<(String, Vec<u8>)>,
) -> std::result::Result<Vec<(String, Vec<u8>)>, String> {
    for (name, data) in &entries {
        let Some(tensor) = tensors.iter().find(|t| t.name == *name) else {
            return Err(format!("unknown input {name}"));
        };
        let expected = tensor.logical_bytes();
        if expected != data.len() {
            return Err(format!("input {name} needs {expected} bytes, got {}", data.len()));
        }
    }
    let missing: Vec<&str> =
        tensors.iter().filter(|t| !entries.iter().any(|(name, _)| name == &t.name)).map(|t| t.name.as_str()).collect();
    if !missing.is_empty() {
        return Err(format!("missing inputs: {}", missing.join(", ")));
    }
    Ok(entries)
}

/// Copy any buffer-protocol object into bytes.
fn raw_bytes(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let py = obj.py();
    let mv = py.import("builtins")?.getattr("memoryview")?.call1((obj,))?;
    let res = (|| -> PyResult<Vec<u8>> {
        let bytes = mv.call_method0("tobytes")?;
        Ok(bytes.cast::<PyBytes>()?.as_bytes().to_vec())
    })();
    let _ = mv.call_method0("release");
    res
}

fn floats(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    let py = obj.py();
    let mv = py.import("builtins")?.getattr("memoryview")?.call1((obj,))?;
    let res = (|| -> PyResult<Vec<f32>> {
        let fmt: String = mv.getattr("format")?.extract()?;
        if !float_format_ok(&fmt) {
            return Err(PyValueError::new_err(format!("expected float32 or byte buffer, got format {fmt:?}")));
        }
        let bytes = mv.call_method0("tobytes")?;
        let raw = bytes.cast::<PyBytes>()?.as_bytes();
        if !raw.len().is_multiple_of(4) {
            return Err(PyValueError::new_err("expected float32 data"));
        }
        Ok(raw.as_chunks::<4>().0.iter().map(|&c| f32::from_ne_bytes(c)).collect())
    })();
    let _ = mv.call_method0("release");
    res
}

fn tensor_dict<'py>(py: Python<'py>, t: &Tensor) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &t.name)?;
    d.set_item("dtype", dtype_name(t.dtype))?;
    d.set_item("shape", t.shape.clone())?;
    d.set_item("bytes", t.logical_bytes())?;
    Ok(d)
}

fn model_dict<'py>(py: Python<'py>, m: &dx_rt::Model) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("commands", m.commands)?;
    d.set_item("inputs", m.inputs.iter().map(|t| tensor_dict(py, t)).collect::<PyResult<Vec<_>>>()?)?;
    d.set_item("outputs", m.outputs.iter().map(|t| tensor_dict(py, t)).collect::<PyResult<Vec<_>>>()?)?;
    Ok(d)
}

fn residency_dict<'py>(py: Python<'py>, r: &dx_rt::Residency) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("graphs", r.graphs)?;
    d.set_item("device_bytes", r.device_bytes)?;
    d.set_item("dma_buffers", r.dma_buffers)?;
    d.set_item("pinned_buffers", r.pinned_buffers)?;
    d.set_item("mapped_bytes", r.mapped_bytes)?;
    d.set_item("spin_us", r.spin_us)?;
    d.set_item("batch_capacity", r.batch_capacity)?;
    Ok(d)
}

/// Device identity.
#[pyfunction]
fn device_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let i = py.detach(|| catch_panic(dx_rt::device_info)).map_err(py_err)?;
    let d = PyDict::new(py);
    d.set_item("variant", i.variant)?;
    d.set_item("firmware", format!("{}.{}.{}", i.fw_ver / 100, i.fw_ver / 10 % 10, i.fw_ver % 10))?;
    d.set_item("mem_addr", i.mem_addr)?;
    d.set_item("mem_size", i.mem_size)?;
    d.set_item("dma_channels", i.num_dma_ch)?;
    d.set_item("board_type", i.bd_type)?;
    d.set_item("board_rev", i.bd_rev)?;
    d.set_item("ddr_type", i.ddr_type)?;
    d.set_item("ddr_freq", i.ddr_freq)?;
    Ok(d)
}

/// Execution ABI 3 limits (all zero without a usable fast path).
#[pyfunction]
fn driver_capabilities(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let c = py.detach(|| catch_panic(dx_rt::driver_capabilities)).map_err(py_err)?;
    let d = PyDict::new(py);
    d.set_item("exec_abi", c.version)?;
    d.set_item("max_ops", c.max_ops)?;
    d.set_item("max_plans", c.max_plans)?;
    d.set_item("max_mapping", c.max_mapping)?;
    d.set_item("max_spin_us", c.max_spin_us)?;
    d.set_item("channels", c.channels)?;
    Ok(d)
}

/// Parse a DXNN v9 model without opening the device.
#[pyfunction]
fn inspect(py: Python<'_>, model: PathBuf) -> PyResult<Bound<'_, PyDict>> {
    let m = catch_panic(|| dx_rt::inspect(&model)).map_err(py_err)?;
    model_dict(py, &m)
}

/// 4 MiB DMA round trip: (write GB/s, read GB/s).
#[pyfunction]
fn dma_test(py: Python<'_>) -> PyResult<(f64, f64)> {
    let r = py.detach(|| catch_panic(dx_rt::dma_test)).map_err(py_err)?;
    Ok((r.write_gbps, r.read_gbps))
}

/// Resident multi-graph session.
#[pyclass(unsendable, module = "dx_open")]
struct Session {
    inner: dx_rt::Session,
}

#[pymethods]
impl Session {
    #[new]
    #[pyo3(signature = (graphs, submission = "auto", spin_us = dx_rt::DEFAULT_SPIN_US))]
    fn new(py: Python<'_>, graphs: Vec<PathBuf>, submission: &str, spin_us: u32) -> PyResult<Self> {
        let mode = self::submission(submission)?;
        let open = || {
            dx_llm::check_graphs(&graphs)?;
            dx_rt::Session::new(&graphs, mode, spin_us)
        };
        let inner = py.detach(|| catch_panic(open)).map_err(py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn graphs(&self) -> usize {
        self.inner.len()
    }

    fn model<'py>(&self, py: Python<'py>, graph: usize) -> PyResult<Bound<'py, PyDict>> {
        model_dict(py, self.inner.model(graph).map_err(py_err)?)
    }

    fn residency<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        residency_dict(py, &self.inner.residency())
    }

    /// Run a one-input, one-output FP32 graph. Returns (output bytes, firmware µs).
    fn run_f32<'py>(
        &mut self,
        py: Python<'py>,
        graph: usize,
        input: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyBytes>, u32)> {
        let input = floats(input)?;
        let n = self.inner.model(graph).map_err(py_err)?.outputs.iter().map(Tensor::elements).sum();
        let mut output = vec![0.0f32; n];
        let inner = &mut self.inner;
        let r = py.detach(|| catch_panic(|| inner.run_f32(graph, &input, &mut output))).map_err(py_err)?;
        Ok((PyBytes::new(py, bytemuck::cast_slice(&output)), r.inf_time))
    }

    /// Run consecutive independent FP32 graphs on one input. Returns (concatenated output
    /// bytes, summed firmware µs).
    fn run_shared_f32<'py>(
        &mut self,
        py: Python<'py>,
        first: usize,
        count: usize,
        input: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyBytes>, u64)> {
        let input = floats(input)?;
        let mut n = 0;
        for g in first..first.saturating_add(count) {
            n += self.inner.model(g).map_err(py_err)?.outputs.iter().map(Tensor::elements).sum::<usize>();
        }
        let mut output = vec![0.0f32; n];
        let inner = &mut self.inner;
        let us =
            py.detach(|| catch_panic(|| inner.run_shared_f32(first, count, &input, &mut output))).map_err(py_err)?;
        Ok((PyBytes::new(py, bytemuck::cast_slice(&output)), us))
    }
}

/// One model with a host buffer per named tensor.
#[pyclass(unsendable, module = "dx_open")]
struct Runtime {
    inner: dx_rt::Runtime,
}

#[pymethods]
impl Runtime {
    #[new]
    #[pyo3(signature = (model, submission = "auto", spin_us = dx_rt::DEFAULT_SPIN_US))]
    fn new(py: Python<'_>, model: PathBuf, submission: &str, spin_us: u32) -> PyResult<Self> {
        let mode = self::submission(submission)?;
        let open = || {
            dx_llm::check_graphs([&model])?;
            dx_rt::Runtime::new(&model, mode, spin_us)
        };
        let inner = py.detach(|| catch_panic(open)).map_err(py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.model().inputs.iter().map(|t| tensor_dict(py, t)).collect::<PyResult<Vec<_>>>()?)
    }

    #[getter]
    fn outputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.model().outputs.iter().map(|t| tensor_dict(py, t)).collect::<PyResult<Vec<_>>>()?)
    }

    fn residency<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        residency_dict(py, &self.inner.residency())
    }

    /// Run with `{name: buffer}` inputs (logical layout, exact size). Returns
    /// `{name: bytes}` outputs.
    fn run<'py>(&mut self, py: Python<'py>, inputs: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
        let mut entries = Vec::with_capacity(inputs.len());
        for (name, value) in inputs.iter() {
            let name: String = name.extract()?;
            let data = raw_bytes(&value)?;
            entries.push((name, data));
        }
        let staged = validate_runtime_inputs(&self.inner.model().inputs, entries).map_err(PyValueError::new_err)?;
        for (name, data) in staged {
            self.inner.input_data(&name).map_err(py_err)?.copy_from_slice(&data);
        }
        let inner = &mut self.inner;
        py.detach(|| catch_panic(|| inner.run())).map_err(py_err)?;
        let out = PyDict::new(py);
        for t in &self.inner.model().outputs {
            out.set_item(&t.name, PyBytes::new(py, self.inner.output_data(&t.name).map_err(py_err)?))?;
        }
        Ok(out)
    }
}

/// LLM decoder with resident projections and LM head.
#[pyclass(unsendable, module = "dx_open")]
struct Llm {
    inner: Box<dyn Engine + Send>,
}

#[pymethods]
impl Llm {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (pack, graphs, lfm3 = false, ctx = 1024, submission = "auto", spin_us = dx_rt::DEFAULT_SPIN_US, batch = true, numerics = "default"))]
    fn new(
        py: Python<'_>,
        pack: PathBuf,
        graphs: PathBuf,
        lfm3: bool,
        ctx: usize,
        submission: &str,
        spin_us: u32,
        batch: bool,
        numerics: &str,
    ) -> PyResult<Self> {
        let mode = self::submission(submission)?;
        let numerics = dx_llm::Numerics::parse(numerics).map_err(py_err)?;
        let mut inner = py
            .detach(|| -> dx_rt::Result<Box<dyn Engine + Send>> {
                catch_panic(|| -> dx_rt::Result<Box<dyn Engine + Send>> {
                    Ok(if lfm3 {
                        Box::new(lfm3::Lfm3::new(&pack, &graphs, None, ctx, mode, spin_us, batch, false)?)
                    } else {
                        Box::new(dense::Decoder::new(&pack, &graphs, ctx, mode, spin_us, batch)?)
                    })
                })
            })
            .map_err(py_err)?;
        inner.set_numerics(numerics);
        Ok(Self { inner })
    }

    #[getter]
    fn context(&self) -> usize {
        self.inner.context()
    }

    #[getter]
    fn vocab(&self) -> usize {
        self.inner.vocab()
    }

    fn residency<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        residency_dict(py, &self.inner.residency())
    }

    /// Decode `prompt` from position 0 and return up to `max_new` new token IDs.
    #[pyo3(signature = (prompt, max_new = 16, temperature = 0.0, seed = 0, stop_at_eos = true))]
    fn generate(
        &mut self,
        py: Python<'_>,
        prompt: Vec<i64>,
        max_new: usize,
        temperature: f32,
        seed: u64,
        stop_at_eos: bool,
    ) -> PyResult<Vec<u32>> {
        let inner = &mut self.inner;
        py.detach(|| {
            catch_panic(|| {
                let mut rng = Mt19937_64::new(seed);
                generate(inner.as_mut(), &prompt, max_new, temperature, stop_at_eos, &mut rng)
            })
        })
        .map_err(py_err)
    }

    /// Run one token; returns the step timing in milliseconds.
    #[pyo3(signature = (token, position, predict = true))]
    fn forward<'py>(
        &mut self,
        py: Python<'py>,
        token: i64,
        position: i64,
        predict: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &mut self.inner;
        let t = py
            .detach(|| {
                catch_panic(|| {
                    let mut t = Timing::default();
                    inner.forward(token, position, predict, &mut t).map(|()| t)
                })
            })
            .map_err(py_err)?;
        let d = PyDict::new(py);
        d.set_item("npu_ms", t.device)?;
        d.set_item("runtime_ms", t.runtime)?;
        d.set_item("head_ms", t.head_wall)?;
        d.set_item("head_npu_ms", t.head_device)?;
        Ok(d)
    }

    /// Logits of the last predicting step as float32 bytes.
    fn logits<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, bytemuck::cast_slice(self.inner.output()))
    }
}

#[pymodule]
fn dx_open(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(device_info, m)?)?;
    m.add_function(wrap_pyfunction!(driver_capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(inspect, m)?)?;
    m.add_function(wrap_pyfunction!(dma_test, m)?)?;
    m.add_class::<Session>()?;
    m.add_class::<Runtime>()?;
    m.add_class::<Llm>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tensor(name: &str, dtype: dx_rt::DType, channels: usize) -> Tensor {
        Tensor {
            name: name.to_owned(),
            shape: vec![1, channels as u32],
            offset: 0,
            bytes: (channels * if dtype == dx_rt::DType::F32 { 4 } else { 1 }) as u32,
            batch: 1,
            rows: 1,
            channels,
            stride: channels * if dtype == dx_rt::DType::F32 { 4 } else { 1 },
            dtype,
            transpose: false,
            blocked: dtype == dx_rt::DType::I8,
        }
    }

    #[test]
    fn dtype_name_maps_int8_distinct_from_uint8() {
        assert_eq!(dtype_name(dx_rt::DType::F32), "float32");
        assert_eq!(dtype_name(dx_rt::DType::U8), "uint8");
        assert_eq!(dtype_name(dx_rt::DType::I8), "int8");
    }

    #[test]
    fn float_format_rejects_non_native_f32_and_non_float_dtypes() {
        assert!(float_format_ok("f"));
        assert!(float_format_ok("=f"));
        assert!(float_format_ok("B"));
        assert!(!float_format_ok("i"));
        assert!(!float_format_ok("d"));
        assert!(!float_format_ok("e"));
        if cfg!(target_endian = "little") {
            assert!(float_format_ok("<f"));
            assert!(!float_format_ok(">f"));
        } else {
            assert!(float_format_ok(">f"));
            assert!(!float_format_ok("<f"));
        }
    }

    #[test]
    fn validate_runtime_inputs_rejects_missing_and_wrong_size() {
        let tensors = vec![test_tensor("x0", dx_rt::DType::F32, 4), test_tensor("x1", dx_rt::DType::I8, 8)];
        assert!(validate_runtime_inputs(&tensors, vec![]).is_err());
        assert!(validate_runtime_inputs(&tensors, vec![("x0".into(), vec![0; 16])]).is_err());
        assert!(validate_runtime_inputs(&tensors, vec![("x0".into(), vec![0; 8]), ("x1".into(), vec![0; 8])]).is_err());
        assert!(validate_runtime_inputs(&tensors, vec![("x0".into(), vec![0; 16]), ("x1".into(), vec![0; 8])]).is_ok());
    }
}
