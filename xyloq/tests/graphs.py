"""Run the reference evaluator against the independent numerical corpus."""

import json
from pathlib import Path

import numpy as np

from xyloq import File
from xyloq._arrays import array, dtype
from xyloq.core import Session, VM

SPEC = Path(__file__).resolve().parents[1] / "spec"
CORPUS = SPEC / "conformance"
NAMES = dict(bool="bool", uint8="u8", int8="i8", int16="i16", int32="i32", int64="i64",
             float16="f16", bfloat16="bf16", float32="f32", float64="f64")


def load(path):
    return json.loads(path.read_text())


def tensor(info):
    return array(info["data"], NAMES[info["dtype"]]).reshape(info["shape"])


def compare(actual, expected, tolerances):
    assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
    for key, data in expected.items():
        left, right = actual[key], tensor(data)
        assert dtype(left) == dtype(right) and left.shape == right.shape, (key, dtype(left), left.shape)
        if right.dtype.kind == "f":
            limits = tolerances.get(data["dtype"], tolerances["float32_and_float64"])
            assert np.isfinite(left).all()
            np.testing.assert_allclose(left, right, **limits, equal_nan=False, err_msg=key)
        else:
            np.testing.assert_array_equal(left, right, err_msg=key)


def graphs():
    models = load(CORPUS / "manifest.json")["models"]
    tolerances = load(CORPUS / "limits.json")
    scenarios = 0
    calls = 0
    for name, model in models.items():
        inputs = load(CORPUS / "fixtures" / name / "inputs.json")
        outputs = load(CORPUS / "fixtures" / name / "outputs.json")
        assert set(inputs) == set(outputs) == set(model["scenarios"])
        for scenario, steps in inputs.items():
            path = SPEC / "examples" / f"{name}.{scenario}.xyloq"
            try:
                with File(path) as file:
                    assert len(steps) == model["scenarios"][scenario]
                    assert len(steps) == len(outputs[scenario])
                    file.verify()
                    session = Session(VM(file))
                    history = []
                    for i, (step, reference) in enumerate(zip(steps, outputs[scenario])):
                        args = {
                            k: history[t["call"]][t["output"]] if "call" in t else tensor(t)
                            for k, t in step["inputs"].items()
                        }
                        entry = step["entry"] + "." + str(i)
                        result = session.run(entry, args)
                        compare(result, reference, tolerances)
                        history.append(result)
            except Exception as error:
                raise AssertionError(f"{name}.{scenario}") from error
            scenarios += 1
            calls += len(steps)
    print(f"Graphs: {len(models)} models, {scenarios} scenarios, {calls} calls")
