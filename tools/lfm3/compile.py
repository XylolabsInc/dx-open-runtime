#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compile the LFM3-1.7B projection pack to DXNN v9 with DX-COM 2.5.1."""

import argparse
import functools
import importlib.metadata
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

WIDTH = 2048
FFN = 7680
VOCAB = 128000
N_LAYERS = 24
ATTENTION_ROWS = 3088
DEVICE_CEILING = 7 << 29


def aligned(value, multiple):
    return ((value + multiple - 1) // multiple) * multiple


@dataclass(frozen=True)
class Graph:
    name: str
    calibration: str
    offset: int
    input: int
    output: int
    head: bool = False

    @property
    def padded(self):
        return aligned(self.output, 64)


def graph_list(head_shards, mlp_shards):
    output = []
    offset = 0
    for layer in range(N_LAYERS):
        prefix = f"l{layer:02}"
        operator_rows = ATTENTION_ROWS if (layer % 4 == 2 or layer > 0 and layer % 4 == 0) else 3 * WIDTH
        for kind, inputs, rows, shards in (
            ("operator_in", WIDTH, operator_rows, 1),
            ("operator_out", WIDTH, WIDTH, 1),
            ("gate_up", WIDTH, 2 * FFN, mlp_shards),
            ("down", FFN, WIDTH, 1),
        ):
            if rows % shards:
                raise ValueError(f"uneven projection split for {kind}")
            for shard in range(shards):
                group = f"{prefix}_{kind}"
                name = group if shards == 1 else f"{group}_{shard:02}"
                output.append(Graph(name, group, offset, inputs, rows // shards))
                offset += inputs * (rows // shards)
    shard_rows = aligned((VOCAB + head_shards - 1) // head_shards, 64)
    for i in range(head_shards):
        start = i * shard_rows
        output.append(Graph(f"head{i:02}", "head", start, WIDTH, min(shard_rows, VOCAB - start), True))
    if min(graph.output for graph in output) <= 0 or sum(g.output for g in output if g.head) != VOCAB:
        raise ValueError("LM head shards must exactly cover the vocabulary")
    return output


def check_parity(root):
    parity = json.loads((root / "artifacts" / "fp32-parity.json").read_text())
    if (not parity.get("fp32_pass") or parity["max_abs_diff"] >= 1e-4 or
            parity["top1_matches"] != parity["rows"] or len(parity["prompts"]) < 8 or
            any(not data["greedy_tokens_equal"] for data in parity["prompts"].values())):
        raise RuntimeError("FP32 parity must pass before DX-COM compilation")


def read_dxnn(path):
    size = path.stat().st_size
    with path.open("rb") as source:
        magic, version, count = struct.unpack("<4sII", source.read(12))
        if (magic, version) != (b"DXNN", 9):
            raise ValueError(f"{path}: expected DXNN v9")
        source.seek(32)
        header = json.loads(source.read(count))
        data = header["data"]
        section = data["graph_info"]
        source.seek(header["payload_offset"] + section["offset"])
        info = json.loads(source.read(section["size"]))
    partitions = [item["device"] for item in info["graphs"]]
    chunks = data["compiled_data"]["M1A_4K"]
    if partitions != ["NPU"] or len(chunks) != 1:
        raise ValueError(f"{path}: expected NPU 1 / CPU 0, got {partitions}")
    blob = next(iter(chunks.values()))
    return {
        "NPU": 1, "CPU": 0, "file_bytes": size,
        "rmap_bytes": blob["rmap"]["size"], "weight_bytes": blob["weight"]["size"],
    }


def matrix(root, spec):
    if spec.head:
        raw = np.memmap(root / "artifacts/pack/embed.bf16", mode="r", dtype="<u2",
                        offset=spec.offset * WIDTH * 2, shape=(spec.output, WIDTH))
        return (raw.astype(np.uint32) << 16).view(np.float32)
    return np.memmap(root / "layers.f32", mode="r", dtype="<f4", offset=spec.offset * 4,
                     shape=(spec.output, spec.input))


def rows_at(x, count):
    return x[np.linspace(0, len(x) - 1, min(count, len(x)), dtype=int)]


def normalize_inputs(rows, input_scale):
    inputs = rows * input_scale
    gain = np.maximum(np.max(np.abs(inputs), axis=1, keepdims=True), 1e-8)
    return inputs / gain, gain


def max_relative(values):
    return np.maximum(values, 1e-8) / max(float(np.median(values)), 1e-8)


def int8_emulate(values, divisor):
    return np.clip(np.rint(values / divisor), -127, 127) * divisor


def row_cosine(reference, predicted):
    ref = reference.astype(np.float64)
    got = predicted.astype(np.float64)
    norm = np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1)
    return np.sum(ref * got, axis=1) / np.maximum(norm, 1e-30)


def shared_head_smooth(root, samples, alphas):
    """Compute one SmoothQuant input scaling shared by all LM head shards for batched execution."""
    sample = rows_at(samples, 32)
    raw = np.memmap(root / "artifacts/pack/embed.bf16", mode="r", dtype="<u2", shape=(VOCAB, WIDTH))
    col_max = np.zeros(WIDTH, dtype=np.float32)
    for start in range(0, VOCAB, 16000):
        w = (raw[start:start + 16000].astype(np.uint32) << 16).view(np.float32)
        col_max = np.maximum(col_max, np.max(np.abs(w), axis=0))
    acts = max_relative(np.quantile(np.abs(samples), 0.995, axis=0).astype(np.float32))
    column = max_relative(col_max)
    probe_rows = (raw[:7168].astype(np.uint32) << 16).view(np.float32)
    exact = sample @ probe_rows.T
    output = max_relative(np.max(np.abs(exact), axis=0))
    best = None
    for alpha in alphas:
        smooth = np.clip(acts**alpha / column**(1 - alpha), 0.10, 12.0)
        adjusted = probe_rows * smooth
        row = max_relative(np.max(np.abs(adjusted), axis=1))
        output_scale = np.clip(row**0.75 * output**0.25, 0.125, 16.0)
        adjusted /= output_scale[:, None]
        input_scale = 1.0 / smooth
        x, gain = normalize_inputs(sample, input_scale)
        q_weight = int8_emulate(adjusted, max(float(np.max(np.abs(adjusted))) / 127.0, 1e-12))
        quantized = int8_emulate(x, 1 / 127) @ q_weight.T
        sim = row_cosine(exact, quantized * gain * output_scale)
        score = float(np.mean(sim)), float(np.min(sim))
        if best is None or score > best[0]:
            best = score, alpha, smooth
    return best[1], best[2]


def balance_with_smooth(weights, samples, alpha, smooth):
    sample = rows_at(samples, 32)
    exact = sample @ weights.T
    output = max_relative(np.max(np.abs(exact), axis=0))
    adjusted = weights * smooth
    row = max_relative(np.max(np.abs(adjusted), axis=1))
    output_scale = np.clip(row**0.75 * output**0.25, 0.125, 16.0)
    adjusted /= output_scale[:, None]
    input_scale = 1.0 / smooth
    x, gain = normalize_inputs(sample, input_scale)
    q_weight = int8_emulate(adjusted, max(float(np.max(np.abs(adjusted))) / 127.0, 1e-12))
    quantized = int8_emulate(x, 1 / 127) @ q_weight.T
    sim = row_cosine(exact, quantized * gain * output_scale)
    score = float(np.mean(sim)), float(np.min(sim))
    return score, alpha, input_scale, output_scale, adjusted


def balance(weights, samples, alphas):
    sample = rows_at(samples, 32)
    exact = sample @ weights.T
    acts = max_relative(np.quantile(np.abs(samples), 0.995, axis=0).astype(np.float32))
    column = max_relative(np.max(np.abs(weights), axis=0))
    output = max_relative(np.max(np.abs(exact), axis=0))
    best = None
    for alpha in alphas:
        smooth = np.clip(acts**alpha / column**(1 - alpha), 0.10, 12.0)
        adjusted = weights * smooth
        row = max_relative(np.max(np.abs(adjusted), axis=1))
        output_scale = np.clip(row**0.75 * output**0.25, 0.125, 16.0)
        adjusted /= output_scale[:, None]
        input_scale = 1.0 / smooth
        x, gain = normalize_inputs(sample, input_scale)
        q_weight = int8_emulate(adjusted, max(float(np.max(np.abs(adjusted))) / 127.0, 1e-12))
        quantized = int8_emulate(x, 1 / 127) @ q_weight.T
        sim = row_cosine(exact, quantized * gain * output_scale)
        score = float(np.mean(sim)), float(np.min(sim))
        if best is None or score > best[0]:
            best = score, alpha, input_scale, output_scale, adjusted
    return best


def artifact_paths(root, spec):
    graph = root / "artifacts" / "graphs" / f"{spec.name}.dxnn"
    metadata = root / "projections" / f"{spec.name}.json"
    return graph, metadata


def export_model(spec, w, path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    padded = np.zeros((spec.padded, spec.input, 1, 1), dtype=np.float32)
    padded[:spec.output, :, 0, 0] = w
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "W"], ["y"], name="linear", kernel_shape=[1, 1])],
        spec.name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, spec.input, 1, 1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, spec.padded, 1, 1])],
        [numpy_helper.from_array(padded, name="W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def compile_one(root, spec, opt_level, samples, threads, alphas):
    import dx_com
    import torch
    from torch.utils.data import DataLoader

    if importlib.metadata.version("dx-com") != "2.5.1":
        raise RuntimeError("DX-COM 2.5.1 is required")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    target, metadata = artifact_paths(root, spec)
    scratch = root / "compile-work" / spec.name
    scratch.mkdir(parents=True, exist_ok=True)
    calibration = np.load(root / "calibration" / f"{spec.calibration}.npy")
    held = np.load(root / "held" / f"{spec.calibration}.npy")
    weights = matrix(root, spec)
    if spec.head:
        alpha, smooth = shared_head_smooth(root, calibration, alphas)
        score, alpha, inputs, outputs, w = balance_with_smooth(weights, calibration, alpha, smooth)
    else:
        score, alpha, inputs, outputs, w = balance(weights, calibration, alphas)
    cal_inputs, _ = normalize_inputs(rows_at(calibration, samples), inputs)
    path = scratch / f"{spec.name}.onnx"
    export_model(spec, w, path)
    del w

    started = time.monotonic()
    dx_com.compile(
        model=str(path), output_dir=str(scratch), use_gpu=False,
        dataloader=DataLoader(torch.from_numpy(cal_inputs[:, :, None, None]), batch_size=1),
        calibration_method="minmax", calibration_num=len(cal_inputs), opt_level=opt_level,
        gen_log=True,
    )
    built = path.with_suffix(".dxnn")
    info = read_dxnn(built)
    probe = root / "projections" / spec.name
    probe.mkdir(parents=True, exist_ok=True)
    held_inputs, held_gain = normalize_inputs(held, inputs)
    held_inputs.astype("<f4", copy=False).tofile(probe / "x.f32")
    (held @ weights.T).astype("<f4", copy=False).tofile(probe / "reference.f32")
    held_gain.astype("<f4", copy=False).tofile(probe / "gain.f32")
    np.concatenate((inputs, outputs)).astype("<f4", copy=False).tofile(probe / "scales.f32")
    record = {
        **asdict(spec), "padded_output": spec.padded, **info,
        "calibration_rows": len(calibration), "compiler_calibration_rows": len(cal_inputs),
        "held_rows": len(held), "smoothquant_alpha": alpha,
        "simulated_mean_cosine": score[0], "simulated_min_cosine": score[1],
        "opt_level": opt_level, "compile_s": time.monotonic() - started,
    }
    built.replace(target)
    metadata.write_text(json.dumps(record, indent=2) + "\n")
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"{spec.name}: NPU 1 / CPU 0, {record['compile_s']:.1f}s compiler, {score[0]:.5f} simulated cosine",
          flush=True)


def package(root, specs, head_shards, mlp_shards):
    artifacts = root / "artifacts"
    pack = artifacts / "pack"
    records = []
    partial = pack / "scales.part"
    with partial.open("wb") as destination:
        for graph in specs:
            file, metadata = artifact_paths(root, graph)
            record = json.loads(metadata.read_text())
            if any(record[key] != value for key, value in asdict(graph).items()):
                raise ValueError(f"inconsistent graph metadata: {file}")
            record.update(read_dxnn(file))
            data = (root / "projections" / graph.name / "scales.f32").read_bytes()
            if len(data) != 4 * (graph.input + graph.output):
                raise ValueError(f"invalid scales for {file}")
            destination.write(data)
            records.append(record)
    partial.replace(pack / "scales.f32")
    (pack / "layout.txt").write_text(f"lfm3 1 {head_shards} {mlp_shards}\n")
    weight_pages = sum(aligned(record["weight_bytes"], 4096) for record in records)
    rmap_pages = sum(aligned(record["rmap_bytes"], 4096) for record in records)
    manifest = {
        **json.loads((pack / "source.json").read_text()),
        "compiler": "dx-com 2.5.1", "format": "DXNN v9 M1A_4K",
        "lm_head_shards": head_shards, "mlp_input_shards_per_layer": mlp_shards,
        "graph_count": len(records), "weight_page_bytes": weight_pages, "rmap_page_bytes": rmap_pages,
        "open_runtime_residency_limit_bytes": DEVICE_CEILING, "graphs": records,
    }
    (artifacts / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def compile_group(group, threads, root, args):
    command = [
        sys.executable, str(Path(__file__).resolve()), "worker", "--work", str(root),
        "--head-shards", str(args.head_shards), "--mlp-shards", str(args.mlp_shards),
        "--opt-level", str(args.opt_level), "--samples", str(args.samples), "--threads", str(threads),
        "--alphas", ",".join(map(str, args.alphas)),
    ]
    env = dict(os.environ)
    env.update(OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OMP_THREAD_LIMIT=str(threads), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    results = []
    for spec in group:
        graph, metadata = artifact_paths(root, spec)
        if graph.is_file() and metadata.is_file() and not args.rebuild:
            record = json.loads(metadata.read_text())
            if (all(record[key] == value for key, value in asdict(spec).items()) and
                    record["opt_level"] == args.opt_level and
                    record["compiler_calibration_rows"] == min(record["calibration_rows"], args.samples)):
                continue
        scratch = root / "compile-work" / spec.name
        scratch.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(scratch)
        env["XDG_CACHE_HOME"] = str(root / "cache")
        log = root / "logs" / f"{spec.name}.log"
        with log.open("w") as output:
            run = subprocess.run([*command, "--only", spec.name], cwd=scratch, env=env,
                                 stdout=output, stderr=subprocess.STDOUT, check=False)
        print(f"{spec.name}: {'compiled' if run.returncode == 0 else 'failed; see ' + str(log)}", flush=True)
        results.append(run.returncode)
    return any(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("compile", "package", "worker"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--head-shards", type=int, choices=(18, 24, 30), default=18)
    parser.add_argument("--mlp-shards", type=int, choices=(1, 2), default=1)
    parser.add_argument("--opt-level", type=int, choices=(0, 1), default=0)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--alphas", type=lambda s: [float(a) for a in s.split(",")],
                        default=[0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=2)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    root = args.work.resolve()
    check_parity(root)
    specs = graph_list(args.head_shards, args.mlp_shards)
    if args.only:
        known = {graph.name: graph for graph in specs}
        specs = [known[name] for name in args.only]
    if args.action == "worker":
        if len(specs) != 1:
            raise ValueError("each worker compiles one graph")
        compile_one(root, specs[0], args.opt_level, args.samples, args.threads, args.alphas)
    elif args.action == "package":
        if args.only:
            raise ValueError("packaging requires the complete graph set")
        package(root, specs, args.head_shards, args.mlp_shards)
    else:
        for name in ("artifacts/graphs", "projections", "logs"):
            (root / name).mkdir(parents=True, exist_ok=True)
        count = min(args.workers, len(specs))
        per_worker = max(1, min(args.threads, (os.cpu_count() or 1) // count))
        run = functools.partial(compile_group, threads=per_worker, root=root, args=args)
        with ThreadPoolExecutor(max_workers=count) as pool:
            failed = list(pool.map(run, [specs[i::count] for i in range(count)]))
        if any(failed):
            raise SystemExit("at least one DXNN failed to compile or partition")


if __name__ == "__main__":
    main()
