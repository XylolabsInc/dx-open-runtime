#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compile a shared ONNX fixture into XyloQ and check both runtime outputs."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile


WIDTH = 256
FRAMES = 4
MIN_COSINE = 0.998


def run(work, *args):
    print("+", shlex.join(args), flush=True)
    result = subprocess.run(args, cwd=work, stdout=subprocess.PIPE, text=True, timeout=120)
    print(result.stdout, end="", flush=True)
    result.check_returncode()
    return result.stdout


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_npy(path, shape):
    raw = path.read_bytes()
    require(raw.startswith(b"\x93NUMPY\x01\x00"), f"expected NumPy v1.0 file: {path}")
    header_end = 10 + struct.unpack_from("<H", raw, 8)[0]
    header = ast.literal_eval(raw[10:header_end].decode("ascii").strip())
    require(
        header == {"descr": "<f4", "fortran_order": False, "shape": shape},
        f"unexpected NumPy header in {path}: {header}",
    )
    payload = raw[header_end:]
    require(len(payload) == 4 * math.prod(shape), f"wrong payload size in {path}")
    return raw[:header_end], payload


def compare_fp32(work, label, output):
    comparison = run(work, "dxcc", "check", "model.onnx", "linear.dxnn", "--input",
                     "inputs.npy", "--device", output)
    cosine = [float(x) for x in re.findall(r"cos\(dev, fp32\) (\d+\.\d+)", comparison)]
    require(len(cosine) == FRAMES and min(cosine) >= MIN_COSINE,
            f"{label} FP32 cosine outside the test threshold: {cosine}")
    return min(cosine)


def test(work):
    for binary in ("dxcc", "n40c", "npu40-rt", "xyloq"):
        run(work, binary, "--version")
    run(work, "dxcc", "testgen", "--k", str(WIDTH), "--n", str(WIDTH), "--flat",
        "--seed", "1", "--frames", str(FRAMES), "-o", ".")
    (work / "arch.json").write_text(json.dumps({"family": "Vision", "model_name": "linear"}))
    (work / "dag.json").write_text(json.dumps({
        "inputs": [{"name": "x", "dtype": "f32", "shape": [1, WIDTH]}],
        "outputs": [{"name": "y", "dtype": "f32", "shape": [1, WIDTH]}],
        "nodes": [{
            "id": "linear", "op": {"kind": "NpuGraph", "graph_name": "linear"},
            "inputs": ["x"], "outputs": ["y"],
        }],
    }))

    run(work, "dxcc", "compile", "model.onnx", "--calib", "calib.npy", "--weights",
        "minmax", "--report", "dx-quant.json", "-o", "linear.dxnn")
    dx_quant = json.loads((work / "dx-quant.json").read_text())
    require(dx_quant["weights"] == "minmax" and dx_quant["samples"] == 8,
            f"unexpected DX-M1 quantization report: {dx_quant}")
    run(work, "dxcc", "validate", "linear.dxnn")
    run(work, "dxcc", "bundle", "-o", "dx.xyloq", "--arch", "arch.json", "--graph",
        "linear=linear.dxnn", "--hybrid-dag", "dag.json")
    run(work, "n40c", "compile-onnx-pack", "model.onnx", "--calib", "calib.npy",
        "--weights", "minmax", "--bits", "8", "--mode", "single", "--out-headroom",
        "2.5", "--json-out", "n40-quant.json", "-o", "n40.xyloq")
    n40_quant = json.loads((work / "n40-quant.json").read_text())
    expected_plan = {"bits": 8, "npu_subgraphs": 1, "host_ops": 0}
    require(all(n40_quant[key] == value for key, value in expected_plan.items()),
            f"unexpected npu40 quantization plan: {n40_quant}")

    for filename in ("model.onnx", "calib.npy", "inputs.npy", "dx.xyloq", "n40.xyloq"):
        print("sha256", hashlib.sha256((work / filename).read_bytes()).hexdigest(), filename)
    for bundle in ("dx.xyloq", "n40.xyloq"):
        info = json.loads(run(work, "xyloq", "verify", bundle))
        require(info["minor"] == 0 and info["rows"] > 0, f"unexpected XyloQ metadata: {info}")
    run(work, "dx_open_pack_sim", "verify", "dx.xyloq")
    run(work, "npu40-rt", "bundle-inspect", "n40.xyloq", "--verify")

    run(work, "dxcc", "sim", "linear.dxnn", "--input", "inputs.npy", "-o", "dx-reference.npy")
    header, reference = read_npy(work / "dx-reference.npy", (FRAMES, WIDTH))
    (work / "dx-in").mkdir()
    dx_frames = []
    for frame in range(FRAMES):
        (work / "dx-in/x_0.bin").write_bytes((work / f"inputs/x_{frame}.bin").read_bytes())
        run(work, "dx_open_pack_sim", "run", "dx.xyloq", "--inputs", "dx-in", "--outputs", "dx-out")
        dx_frames.append((work / "dx-out/y_0.bin").read_bytes())
    dx_bytes = b"".join(dx_frames)
    require(len(dx_bytes) == len(reference), "wrong DX-M1 runtime output size")
    float_format = f"<{FRAMES * WIDTH}f"
    max_dx_delta = max(abs(a - b) for a, b in zip(struct.unpack(float_format, dx_bytes),
                                                 struct.unpack(float_format, reference)))
    require(max_dx_delta <= 5e-5, f"DX-M1 maximum absolute simulator difference: {max_dx_delta}")
    (work / "dx-output.npy").write_bytes(header + dx_bytes)

    stats = json.loads(run(work, "npu40-rt", "pack-onnx", "n40.xyloq", "--inputs",
                           "inputs.npy", "--cpu-sim", "--warmup", "0", "--out-npy",
                           "n40-output.npy", "--json"))
    require(stats["backend"] == "cpu-sim" and stats["frames"] == FRAMES
            and stats["npu_subgraphs"] == 1 and stats["host_ops"] == 0,
            f"unexpected npu40 execution: {stats}")
    _, n40_bytes = read_npy(work / "n40-output.npy", (FRAMES, 1, WIDTH))

    dx_cos = compare_fp32(work, "DX-M1", "dx-output.npy")
    n40_cos = compare_fp32(work, "npu40", "n40-output.npy")
    for name, data in (("dx-output", dx_bytes), ("n40-output", n40_bytes)):
        print("output float32 sha256", hashlib.sha256(data).hexdigest(), name)
    print(f"PASS {FRAMES} frames × {WIDTH} values per runtime."
          f" DX-M1 maximum absolute simulator difference={max_dx_delta:.6g}."
          f" Minimum FP32 cosine DX-M1={dx_cos:.6f}, npu40={n40_cos:.6f}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, help="keep artifacts in a new directory")
    args = parser.parse_args()
    if args.work_dir is not None:
        args.work_dir.mkdir()
        test(args.work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="xyloq-e2e-") as work:
            test(Path(work))


if __name__ == "__main__":
    main()
