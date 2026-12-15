# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare two DX-COM 2.5.1 builds with identical calibration responses."""

import argparse
import hashlib
import json
import struct
from pathlib import Path



WIDTH = 576
LANES = 64
MATRIX_OFFSET = 8 * WIDTH


def section_locations(path):
    with path.open("rb") as stream:
        magic, version, length = struct.unpack("<4sII", stream.read(12))
        if (magic, version) != (b"DXNN", 9):
            raise ValueError(f"{path}: expected DXNN v9")
        stream.seek(32)
        header = json.loads(stream.read(length))
        base = header["payload_offset"]
        graphs = header["data"]["compiled_data"]["M1A_4K"]
        if len(graphs) != 1:
            raise ValueError(f"{path}: expected one compiled graph")
        return {name: (base + section["offset"], section["size"])
                for name, section in next(iter(graphs.values())).items()
                if name in ("rmap", "weight", "rmap_info")}


def sections(path):
    data = path.read_bytes()
    result = {}
    for name, (offset, length) in section_locations(path).items():
        value = data[offset:offset + length]
        if len(value) != length:
            raise ValueError(f"{path}: truncated {name}")
        result[name] = value
    return result


def pack_matrix(matrix):
    # Input index first inside each tile of 64 output channels.
    return matrix.astype("int8").reshape(WIDTH // LANES, LANES, WIDTH).transpose(0, 2, 1).tobytes()


def fixtures(root):
    import numpy as np

    a, b = (next((root / tag).glob("*.dxnn")) for tag in ("a", "b"))
    left, right = sections(a), sections(b)
    if left["rmap"] != right["rmap"] or left["rmap_info"] != right["rmap_info"]:
        raise ValueError("weight swap requires identical register maps and metadata")
    with np.load(root / "weights.npz") as data:
        a_matrix, b_matrix = data["a"], data["b"]
        for section, matrix in zip((left, right), (a_matrix, b_matrix), strict=True):
            if pack_matrix(matrix) != section["weight"][MATRIX_OFFSET:]:
                raise ValueError("weight tile map does not match every compiled INT8 byte")
    offset, size = section_locations(a)["weight"]
    image = a.read_bytes()
    (root / "swap-full.dxnn").write_bytes(image[:offset] + right["weight"] + image[offset + size:])
    prefix = left["weight"][:MATRIX_OFFSET]
    (root / "swap-matrix.dxnn").write_bytes(image[:offset] + prefix + pack_matrix(b_matrix)
                                           + image[offset + size:])
    (root / "inputs").mkdir(exist_ok=True)
    (root / "fp32").mkdir(exist_ok=True)
    rng = np.random.default_rng(36)
    for frame in range(4):
        sample = rng.uniform(-0.5, 0.5, WIDTH).astype("<f4")
        sample.tofile(root / "inputs" / f"x_{frame}.bin")
        for name, matrix in (("a", a_matrix), ("b", b_matrix)):
            expected = (matrix.astype(np.float32) / 128) @ sample
            expected.astype("<f4").tofile(root / "fp32" / f"{name}_{frame}.bin")



def compile_probe(root):
    import dx_com
    import numpy as np
    import onnx
    import torch
    from onnx import TensorProto, helper, numpy_helper
    from torch.utils.data import DataLoader

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    width = WIDTH
    shape = [1, width, 1, 1]
    rng = np.random.default_rng(714)
    first = rng.integers(-127, 128, size=(width, width), dtype=np.int16)
    first[:, :2] = [-127, 127]
    permutation = rng.permutation(width)
    second = first[:, permutation]
    calibration = [
        torch.full((width, 1, 1), float(value))
        for value in np.linspace(-1, 1, 17)
    ]
    np.savez(root / "weights.npz", a=first, b=second, permutation=permutation)
    for tag, quant in (("a", first), ("b", second)):
        target = root / tag
        target.mkdir(exist_ok=True)
        filename = target / "conv.onnx"
        weight = np.ascontiguousarray(quant.reshape(width, width, 1, 1), dtype="f4") / 128
        graph = helper.make_graph(
            [helper.make_node("Conv", ["x", "weight"], ["y"], name="conv", kernel_shape=[1, 1])],
            "conv",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
            [numpy_helper.from_array(weight, name="weight")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(model)
        onnx.save(model, filename)
        dx_com.compile(
            model=str(filename), output_dir=str(target), use_gpu=False,
            dataloader=DataLoader(calibration, batch_size=1),
            calibration_method="minmax", calibration_num=len(calibration),
            opt_level=0, gen_log=True, export_html=True,
        )


def compare(root):
    a, b = (sections(next((root / tag).glob("*.dxnn"))) for tag in ("a", "b"))
    result = {}
    for name in a:
        left, right = a[name], b[name]
        result[name] = {
            "sizes": [len(left), len(right)],
            "sha256": [hashlib.sha256(data).hexdigest() for data in (left, right)],
            "equal": left == right,
            "different_bytes": sum(x != y for x, y in zip(left, right)) + abs(len(left) - len(right)),
        }
    result["weight_prefix"] = {
        "size": MATRIX_OFFSET,
        "first_half_differences": sum(x != y for x, y in zip(a["weight"][:4 * WIDTH], b["weight"][:4 * WIDTH])),
        "second_half_differences": sum(x != y for x, y in zip(a["weight"][4 * WIDTH:MATRIX_OFFSET],
                                                            b["weight"][4 * WIDTH:MATRIX_OFFSET])),
    }
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--fixtures", action="store_true", help="pack and save two swap controls")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if not args.compare_only:
        compile_probe(args.directory)
    compare(args.directory)
    if args.fixtures:
        fixtures(args.directory)


if __name__ == "__main__":
    main()
