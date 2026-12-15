#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prepare replay tensors and decode outputs for two openpilot v0.11.2 graphs."""

import argparse
import json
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


def tensor(data, name, index, shape, dtype):
    frame = data[name][index]
    if frame.shape != shape or frame.dtype != dtype or not np.isfinite(frame).all():
        raise ValueError(f"{name}[{index}]: expected {dtype} {shape}")
    return frame


def monitoring_inputs(data, index):
    pixels = tensor(data, "input_img", index, (1382400,), np.uint8).astype(np.float32) / 255
    tiles = pixels.reshape(960, 360, 4).transpose(1, 0, 2).reshape(360, 240, 16)
    return {"img_s2d": tiles.transpose(2, 1, 0),
            "calib": tensor(data, "calib", index, (3,), np.float32)}


def driving_inputs(data, index):
    pixels = tensor(data, "imgs", index, DRIVING_INPUTS["imgs"], np.uint8)
    result = {name: tensor(data, name, index, shape, np.float32)
              for name, shape in DRIVING_INPUTS.items() if name != "imgs"}
    result["imgs"] = (pixels.astype(np.float32) - 127.5) / 63.75
    return result


def sigmoid(x):
    return float(1 / (1 + np.exp(-np.clip(x, -80, 80))))


def monitoring_outputs(values):
    left_and_right = {}
    for side, first in (("left", 0), ("right", 20)):
        side_values = values[first:first + 20]
        probabilities = dict(zip(DRIVER_DESCRIPTORS, map(sigmoid, side_values[12:20]), strict=True))
        left_and_right[side] = {
            "face_orientation": side_values[:3].tolist(),
            "face_position": side_values[3:5].tolist(),
            "probabilities": probabilities,
        }
    return {"wheel_on_right": sigmoid(values[40]), **left_and_right}


def driving_outputs(values):
    return {"action": values[2062:2064].tolist(),
            "action_head": values[2062:2066].tolist(),
            "hidden_state": values[2066:2578].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("prepare")
    write.add_argument("model", choices=("monitoring", "driving"))
    write.add_argument("recording", type=Path, help="NPZ of warped camera data and model inputs")
    write.add_argument("inputs", type=Path)
    write.add_argument("--frames", type=int, default=1)
    read = commands.add_parser("decode")
    read.add_argument("model", choices=("monitoring", "driving"))
    read.add_argument("tensor", type=Path, help="outputs_<frame>.bin")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.frames < 1:
            parser.error("--frames must be positive")
        args.inputs.mkdir(parents=True, exist_ok=True)
        prepare = monitoring_inputs if args.model == "monitoring" else driving_inputs
        with np.load(args.recording, allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files if not name.startswith("ref_")}
        for frame in range(args.frames):
            for name, values in prepare(data, frame).items():
                values.astype("<f4", copy=False).tofile(args.inputs / f"{name}_{frame}.bin")
    else:
        values = np.fromfile(args.tensor, "<f4")
        expected = 553 if args.model == "monitoring" else 2580
        if values.size != expected or not np.isfinite(values).all():
            parser.error(f"expected {expected} finite FP32 values")
        decode = monitoring_outputs if args.model == "monitoring" else driving_outputs
        print(json.dumps(decode(values), indent=2))


if __name__ == "__main__":
    main()
