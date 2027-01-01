#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export a DX-M1 openpilot replay pack, prepare inputs, and decode outputs.

All numeric preprocessing and postprocessing (driving input normalization,
driver-monitoring /255 scaling + space-to-depth, and driver-monitoring sigmoid
decode) run on the DX-M1 via graphs emitted by `dxcc openpilot --out-dir DIR`.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

DRIVING_INPUTS = {
    "imgs": (24, 128, 256),
    "desire_hist": (33, 8),
    "feat_hist": (32, 1, 512),
    "traffic_convention": (2,),
    "action_t": (2,),
}
DRIVER_DESCRIPTORS = (
    "face", "left_eye", "right_eye", "sunglasses", "left_blink", "right_blink", "phone", "sleep",
)
CORE_TENSORS = {
    "driving": {"input": DRIVING_INPUTS, "output": {"outputs": (2580,)}},
    "monitoring": {
        "input": {"img_s2d": (16, 240, 360), "calib": (3,)},
        "output": {"outputs": (553,)},
    },
}


def check_core(graph, model, runtime):
    result = subprocess.run([runtime, "--inspect", graph], check=True, stdout=subprocess.PIPE, text=True)
    tensors = {"input": {}, "output": {}}
    for line in result.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] in tensors:
            direction, name, dtype, shape, _ = fields
            dims = tuple(map(int, shape.removeprefix("shape=").split("x")))
            expected = CORE_TENSORS[model][direction].get(name)
            if dtype != "FLOAT32":
                raise ValueError(f"{graph}: {name} requires {dtype}, expected FLOAT32")
            tensors[direction][name] = dims[1:] if expected and dims == (1, *expected) else dims
    if tensors != CORE_TENSORS[model]:
        raise ValueError(f"{graph}: unexpected {model} tensor layout {tensors}")


def export_pack(out, driving, monitoring, dxcc, runtime):
    # Validate the exact copies in the pack and publish the directory only after all checks pass.
    out = out.absolute()
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        graphs = Path(tmp) / "graphs"
        graphs.mkdir()
        for model, source in (("driving", driving), ("monitoring", monitoring)):
            target = graphs / f"{model}.dxnn"
            shutil.copyfile(source, target)
            check_core(target, model, runtime)
        subprocess.run([dxcc, "openpilot", "--out-dir", graphs], check=True)
        prepost = [graphs / f"{name}.dxnn" for name in ("driving_prep", "monitoring_prep", "monitoring_sigmoid")]
        subprocess.run([dxcc, "validate", *prepost], check=True)
        graphs.rename(out)


def tensor(data, name, index, shape, dtype):
    frame = data[name][index]
    if frame.shape != shape or frame.dtype != dtype or not np.isfinite(frame).all():
        raise ValueError(f"{name}[{index}]: expected {dtype} {shape}")
    return frame


def run_graph(graph_path, in_name, out_name, frames, *, dx_open_rt=None, sim=None):
    if not graph_path.is_file():
        raise FileNotFoundError(
            f"missing NPU graph {graph_path} (generate with `dxcc openpilot --out-dir {graph_path.parent}`)"
        )
    if sim is not None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_path = tmp_dir / "in.bin"
            out_path = tmp_dir / "out.bin"
            in_path.write_bytes(b"".join(frames))
            subprocess.run(
                [str(sim), "run", str(graph_path), str(in_path), str(out_path), "--frames", str(len(frames))],
                check=True,
            )
            raw = out_path.read_bytes()
        frame_bytes = len(raw) // len(frames)
        if frame_bytes * len(frames) != len(raw):
            raise RuntimeError(f"{graph_path.name}: output size {len(raw)} not divisible by {len(frames)} frames")
        return [raw[i * frame_bytes:(i + 1) * frame_bytes] for i in range(len(frames))]

    if dx_open_rt is None:
        try:
            import dx_open  # type: ignore[import-not-found]
        except ImportError:
            found = shutil.which("dx_open_rt")
            if found is None:
                raise RuntimeError(
                    "neither Python module `dx_open` nor `dx_open_rt` on PATH is available; "
                    "pass --dx-open-rt PATH (card) or --sim PATH (dxcc-sim)"
                )
            dx_open_rt = Path(found)
        else:
            rt = dx_open.Runtime(str(graph_path))
            return [rt.run({in_name: frame})[out_name] for frame in frames]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        in_dir = tmp_dir / "in"
        out_dir = tmp_dir / "out"
        in_dir.mkdir()
        for i, frame in enumerate(frames):
            (in_dir / f"{in_name}_{i}.bin").write_bytes(frame)
        subprocess.run(
            [
                str(dx_open_rt),
                "--model", str(graph_path),
                "--inputs", str(in_dir),
                "--outputs", str(out_dir),
                "--frames", str(len(frames)),
            ],
            check=True,
        )
        return [(out_dir / f"{out_name}_{i}.bin").read_bytes() for i in range(len(frames))]


def prepare_monitoring(data, frames, inputs_dir, graphs_dir, **runner):
    raw_imgs = [
        np.ascontiguousarray(tensor(data, "input_img", i, (1382400,), np.uint8), dtype=np.uint8).tobytes()
        for i in range(frames)
    ]
    calibs = [tensor(data, "calib", i, (3,), np.float32) for i in range(frames)]
    img_s2d_frames = run_graph(
        graphs_dir / "monitoring_prep.dxnn", "input_img", "img_s2d", raw_imgs, **runner
    )
    for i in range(frames):
        (inputs_dir / f"img_s2d_{i}.bin").write_bytes(img_s2d_frames[i])
        calibs[i].astype("<f4", copy=False).tofile(inputs_dir / f"calib_{i}.bin")


def prepare_driving(data, frames, inputs_dir, graphs_dir, **runner):
    raw_imgs = [
        np.ascontiguousarray(tensor(data, "imgs", i, DRIVING_INPUTS["imgs"], np.uint8), dtype=np.uint8).tobytes()
        for i in range(frames)
    ]
    extras = [
        {name: tensor(data, name, i, shape, np.float32) for name, shape in DRIVING_INPUTS.items() if name != "imgs"}
        for i in range(frames)
    ]
    imgs_frames = run_graph(
        graphs_dir / "driving_prep.dxnn", "imgs_u8", "imgs", raw_imgs, **runner
    )
    for i in range(frames):
        (inputs_dir / f"imgs_{i}.bin").write_bytes(imgs_frames[i])
        for name, values in extras[i].items():
            values.astype("<f4", copy=False).tofile(inputs_dir / f"{name}_{i}.bin")


def monitoring_outputs(values, graphs_dir, **runner):
    raw = values.astype("<f4", copy=False).tobytes()
    decoded_bytes = run_graph(
        graphs_dir / "monitoring_sigmoid.dxnn", "outputs", "decoded", [raw], **runner
    )[0]
    decoded = np.frombuffer(decoded_bytes, "<f4")
    if decoded.size != 41:
        raise RuntimeError(f"monitoring_sigmoid.dxnn returned {decoded.size} FP32 values, expected 41")
    left_and_right = {}
    for side, first in (("left", 0), ("right", 20)):
        side_values = decoded[first:first + 20]
        probabilities = dict(zip(DRIVER_DESCRIPTORS, side_values[12:20].tolist(), strict=True))
        left_and_right[side] = {
            "face_orientation": side_values[:3].tolist(),
            "face_position": side_values[3:5].tolist(),
            "probabilities": probabilities,
        }
    return {"wheel_on_right": float(decoded[40]), **left_and_right}


def driving_outputs(values):
    return {"action": values[2062:2064].tolist(),
            "action_head": values[2062:2066].tolist(),
            "hidden_state": values[2066:2578].tolist()}


def add_runner_args(subparser):
    group = subparser.add_mutually_exclusive_group()
    group.add_argument("--dx-open-rt", type=Path, help="Path to dx_open_rt binary (default: dx_open module or dx_open_rt on PATH)")
    group.add_argument("--sim", type=Path, help="Path to dxcc-sim binary for host-side simulation without a card")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack", help="Validate the core graphs and add DX-M1 pre/postprocessing")
    pack.add_argument("--driving", type=Path, required=True, help="Driving core graph")
    pack.add_argument("--monitoring", type=Path, required=True, help="Driver-monitoring core graph")
    pack.add_argument("--out", type=Path, required=True, help="New graph directory")
    pack.add_argument("--dxcc", default="dxcc")
    pack.add_argument("--dx-open-rt", default="dx_open_rt", help="Runtime binary for offline --inspect")

    write = commands.add_parser("prepare")
    write.add_argument("model", choices=("monitoring", "driving"))
    write.add_argument("recording", type=Path, help="NPZ of warped camera data and model inputs")
    write.add_argument("inputs", type=Path)
    write.add_argument("--frames", type=int, default=1)
    write.add_argument("--graphs", type=Path, required=True, help="Directory emitted by `dxcc openpilot --out-dir`")
    add_runner_args(write)

    read = commands.add_parser("decode")
    read.add_argument("model", choices=("monitoring", "driving"))
    read.add_argument("tensor", type=Path, help="outputs_<frame>.bin")
    read.add_argument("--graphs", type=Path, help="Directory emitted by `dxcc openpilot --out-dir` (required for monitoring)")
    add_runner_args(read)

    args = parser.parse_args()
    if args.command == "pack":
        export_pack(args.out, args.driving, args.monitoring, args.dxcc, args.dx_open_rt)
        return
    runner = {"dx_open_rt": args.dx_open_rt, "sim": args.sim}
    if args.command == "prepare":
        if args.frames < 1:
            parser.error("--frames must be positive")
        args.inputs.mkdir(parents=True, exist_ok=True)
        with np.load(args.recording, allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files if not name.startswith("ref_")}
        if args.model == "monitoring":
            prepare_monitoring(data, args.frames, args.inputs, args.graphs, **runner)
        else:
            prepare_driving(data, args.frames, args.inputs, args.graphs, **runner)
    else:
        values = np.fromfile(args.tensor, "<f4")
        expected = 553 if args.model == "monitoring" else 2580
        if values.size != expected or not np.isfinite(values).all():
            parser.error(f"expected {expected} finite FP32 values")
        if args.model == "monitoring":
            if args.graphs is None:
                parser.error("decode monitoring requires --graphs DIR")
            decoded = monitoring_outputs(values, args.graphs, **runner)
        else:
            decoded = driving_outputs(values)
        print(json.dumps(decoded, indent=2))


if __name__ == "__main__":
    main()
