# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tests for the dx_open module.

Device-free tests always run. Device tests need DX-M1 hardware and these variables:
DX_TEST_MODEL (a .dxnn), DX_TEST_INPUTS (its <tensor>_0.bin inputs), DX_TEST_OUTPUTS (the
dx_open_rt outputs for frame 0), DX_TEST_PACK / DX_TEST_GRAPHS / DX_TEST_IDS /
DX_TEST_TOKENS (an LLM pack, a prompt ids file and the dx_open_llm .tokens for it).
Run with `python -m pytest` or `python test_dx_open.py`.
"""

import json
import os
import struct
import tempfile
import zlib
from pathlib import Path

import dx_open


def synthetic_linear(k=128, n=64, out_align=16):
    """A DXNN v9 container for x[1,k] -> y[1,n] with zero-filled command and weight sections."""
    def tensor(name, region, ch, align, size, transpose):
        return {"name": name, "dtype": "FLOAT32", "dtype_encoded": "FLOAT32", "layout": "ALIGNED",
                "align_unit": align, "scale": None, "bias": None, "transpose": transpose,
                "memory": {"name": region, "type": "DRAM", "offset": 0, "size": size},
                "shape": [1, ch, 1, 1], "shape_encoded": [1, 1, 1, ch]}
    in_bytes = -(-k // 64) * 64 * 4
    out_stride = -(-n // out_align) * out_align * 4
    rmap, weight = bytes(960 * 2), bytes(8 * 64 + 64 * k)
    info = {"name": "npu_0", "version": {"npu": "M1A_4K"}, "counts": {"cmd": 2},
            "memory": [{"name": r, "type": "DRAM", "offset": 0, "size": s} for r, s in
                       [("RMAP", len(rmap)), ("WEIGHT", len(weight)), ("INPUT", in_bytes),
                        ("OUTPUT", out_stride), ("TEMP", 0)]],
            "inputs": [tensor("x", "INPUT", k, 64, in_bytes, "CHANNEL_FIRST_TO_LAST")],
            "outputs": [tensor("y", "OUTPUT", n, out_align, out_stride, "CHANNEL_LAST_TO_FIRST")]}
    graph = {"graphs": [{"name": "npu_0", "device": "NPU"}], "toposort_order": ["npu_0"],
             "inputs": ["x"], "outputs": ["y"]}
    payload, refs = b"", []
    for kind, data in [("str", json.dumps(graph).encode()), ("str", json.dumps(info).encode()),
                       ("bytes", rmap), ("bytes", weight)]:
        refs.append({"type": kind, "offset": len(payload), "size": len(data)})
        payload += data
    offset = 32
    while True:
        header = json.dumps({"version": 9, "schema_version": 1, "payload_offset": offset,
                             "payload_size": len(payload), "hw_config": {"chip_version": "M1A", "mac": 4},
                             "data": {"graph_info": refs[0], "compiled_data": {"M1A_4K": {"npu_0": {
                                 "rmap_info": refs[1], "rmap": refs[2], "weight": refs[3]}}}}}).encode()
        if 32 + len(header) == offset:
            break
        offset = 32 + len(header)
    preamble = struct.pack("<4sIIIIIII", b"DXNN", 9, len(header), 0, zlib.crc32(header), 0, 0, 0)
    return preamble + header + payload


def test_inspect_synthetic_align16():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "k128_n64.dxnn"
        path.write_bytes(synthetic_linear())
        m = dx_open.inspect(str(path))
        assert m["commands"] == 2
        assert m["inputs"] == [{"name": "x", "dtype": "float32", "shape": [1, 128, 1, 1], "bytes": 512}]
        assert m["outputs"] == [{"name": "y", "dtype": "float32", "shape": [1, 64, 1, 1], "bytes": 256}]


def test_errors_map_to_python_exceptions():
    try:
        dx_open.inspect("/nonexistent/model.dxnn")
    except RuntimeError as e:
        assert str(e) == "DXNN v9: cannot open /nonexistent/model.dxnn"
    else:
        raise AssertionError("expected RuntimeError")
    for call in (lambda: dx_open.Session([], submission="bogus"), lambda: dx_open.Session([])):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
    assert dx_open.__version__.count(".") == 2


def device(*names):
    values = [os.environ.get(n) for n in names]
    return values if all(values) else None


def test_runtime_matches_cli():
    env = device("DX_TEST_MODEL", "DX_TEST_INPUTS", "DX_TEST_OUTPUTS")
    if env is None:
        return
    model, inputs, outputs = map(Path, env)
    rt = dx_open.Runtime(str(model))
    result = rt.run({t["name"]: (inputs / f"{t['name']}_0.bin").read_bytes() for t in rt.inputs})
    for t in rt.outputs:
        assert result[t["name"]] == (outputs / f"{t['name']}_0.bin").read_bytes(), t["name"]


def test_llm_matches_cli():
    env = device("DX_TEST_PACK", "DX_TEST_GRAPHS", "DX_TEST_IDS", "DX_TEST_TOKENS")
    if env is None:
        return
    pack, graphs, ids, tokens = env
    prompt = [int(t) for t in Path(ids).read_text().split("\n")[0].split()]
    expected = [int(t) for t in Path(tokens).read_text().split()]
    llm = dx_open.Llm(pack, graphs, lfm3=os.environ.get("DX_TEST_LFM3") == "1",
                      ctx=int(os.environ.get("DX_TEST_CTX", "256")))
    assert llm.generate(prompt, max_new=len(expected)) == expected


def test_contradicting_quant_metadata_is_refused():
    # A packed W4/W6 graph whose xylo_ext quant section declares W8; refused before any device open.
    fixture = Path(__file__).resolve().parents[2] / "dx-pack" / "tests" / "data" / "ffn.packed.w8-ext.dxnn"
    want = f"{fixture}: command 2 PE0 fetches W4 weights; default_bits declares W8"
    for open_graph in (lambda: dx_open.Session([str(fixture)]), lambda: dx_open.Runtime(str(fixture))):
        try:
            open_graph()
        except RuntimeError as e:
            assert str(e) == want, str(e)
        else:
            raise AssertionError("a graph with contradicting quant metadata opened")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
