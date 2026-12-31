"""Numerical test of the XyloQ 1.0 in-place decoder with a CPU backend."""
import json
from pathlib import Path

import numpy as np

from xyloq import File
from xyloq.admission import group, probe
from xyloq.core import Session, VM
from xyloq.dispatch import NONE, Member, Slot, encode
from xyloq.validate import check, replacement

LIMIT = 8
VOCAB = 13


def program(scope, width):
    # Slot order is token, K, V, logits, hidden, code, tied embedding, K and V weights.
    sizes = [
        8,
        4 * LIMIT * width,
        4 * LIMIT * width,
        4 * VOCAB,
        4 * width,
        8,
        4 * VOCAB * width,
        4 * width * width,
        4 * width * width,
    ]
    rows = [""] * 5 + [scope + ":" + s for s in ("code", "embed", "wk", "wv")]
    slots = [Slot(1, 0, i, 0, n, row) for i, (n, row) in enumerate(zip(sizes, rows))]
    steps = []
    for pc, r, w in [(0, [0, 1, 6, 7], [1, 4]), (1, [2, 4, 8], [2]), (2, [1, 2, 4, 6], [3])]:
        steps.append([0, r, w, [pc - 1] if pc else [], [0, NONE, [Member(0, NONE, [(0, 5, pc)])]]])
    return encode(dict(slots=slots, patches=[], tables=[], variants=[[1, [0, 1, 2], [3, 1, 2], steps]]))


class Device(Session):
    """An allowlisted CPU test backend. No callback or code is loaded from the file."""

    def __init__(self, file, pinned):
        check(file.root == pinned, "test root")
        file.verify()
        self.arena = {}
        super().__init__(VM(file))

    def reset(self, entries=None):
        g = self.vm.g
        names = group(g, entries) if entries is not None else set(g["states"])
        super().reset(entries)
        for k in names:
            _, dims, _ = g["states"][k]
            self.arena[k] = np.empty((dims[0][1], dims[1]), "f4")
            self.state[k] = self.arena[k][:0]

    def fork(self):
        child = object.__new__(Device)
        child.vm = self.vm
        child.owned = self.owned
        child.invalid = self.invalid.copy()
        child.arena = {k: np.empty_like(a) for k, a in self.arena.items()}
        child.state = {}
        for k, x in self.state.items():
            child.state[k] = child.arena[k][: len(x)]
            child.state[k][:] = x
        return child

    def step(self, entry, token, *, fail=False, checkpoint=False, preview=False):
        if preview:
            return self.fork().step(entry, token, fail=fail)
        f = self.vm.file
        probe(f, dict(program=entry, variants=[1], keys=[], measurement=True, entry=entry))
        e = self.vm.g["entries"][entry]
        k, v = e["read"]
        check(self.invalid.isdisjoint((k, v)), "invalid state, reset required")
        n = len(self.state[k])
        check(0 <= token < VOCAB and n == len(self.state[v]) and n < LIMIT, "extent")
        plan = f.dispatch[entry]
        slots = plan["slots"]
        check(
            f.read(slots[5].row) == b"KVcpu-v1"
            and f.read(entry + ":schedule") == program(entry, self.arena[k].shape[1]),
            "unsupported program",
        )
        _, ins, outs, steps = plan["variants"][0]
        data = dict(zip(ins, [token, self.arena[k], self.arena[v]]))
        for i in [6, 7, 8]:
            data[i] = self.vm.tensor(slots[i].row)
        saved = {s: x.copy() for s, x in self.state.items() if s in (k, v)} if checkpoint else {}
        try:
            for _, reads, writes, _, detail in steps:
                pc = detail[2][0].phases[0][2]
                if pc == 0:
                    t, keys, embed, w = [data[i] for i in reads]
                    data[writes[1]] = embed[t]
                    keys[n] = embed[t] @ w
                elif pc == 1:
                    if fail:
                        raise OSError("value launch failed after key write")
                    values, q, w = [data[i] for i in reads]
                    values[n] = q @ w
                else:
                    keys, values, q, head = [data[i] for i in reads]
                    score = (keys[: n + 1] @ q) / np.sqrt(np.float32(q.size))
                    p = np.exp(score - score.max())
                    data[writes[0]] = ((p / p.sum()) @ values[: n + 1] + q) @ head.T
            logits = data[outs[0]]
            check(logits.shape == (VOCAB,) and np.isfinite(logits).all(), "logits")
            updates = {}
            for dest, i in zip(e["write"], outs[1:], strict=True):
                view = data[i][: n + 1]
                replacement(self.vm.g["states"][dest], "f32", view.shape)
                check(np.isfinite(view).all(), "cache")
                updates[dest] = view
            self.state.update(updates)
            return logits
        except Exception:
            if saved:
                for key, x in saved.items():
                    self.arena[key][: len(x)] = x
                    self.state[key] = self.arena[key][: len(x)]
            else:
                self.invalid.update(e["read"] + e["write"])
            raise


def check_open(f, expected_root):
    dev = Device(f, expected_root)
    ref = Session(VM(f))
    scoped = Session(VM(f), ["model"])
    assert set(scoped.state) == {"model.K", "model.V"}
    try:
        scoped.reset(["draft"])
    except ValueError as err:
        assert "outside session" in str(err)
    else:
        raise AssertionError("unowned reset")
    errors = []

    def compare(a, b):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
        errors.append(float(np.max(np.abs(a - b), initial=0)))

    def check_step(device, plain, name, t):
        before = device.arena.copy()
        result = device.step(name, t)
        compare(result, plain.run(name, dict(token=np.array(t, "i8")))["logits"])
        for k, x in plain.state.items():
            assert device.arena[k] is before[k]
            if k not in device.invalid:
                compare(device.state[k], x)
        return int(result.argmax())

    assert all(x.size == 0 for x in dev.state.values())
    t = 3
    for _ in range(3):
        t = check_step(dev, ref, "model", t)
    for tok in [4, 7]:
        check_step(dev, ref, "draft", tok)
    branch, plain = dev.fork(), ref.fork()
    draft = check_step(branch, plain, "draft", t)
    check_step(branch, plain, "model", draft)
    assert len(dev.state["model.K"]) == 3 and len(branch.state["model.K"]) == 4
    assert not np.shares_memory(branch.state["model.K"], dev.state["model.K"])
    compare(
        dev.step("model", draft, preview=True),
        ref.run("model", dict(token=np.array(draft)), commit=False)["logits"],
    )
    assert len(dev.state["model.K"]) == 3

    def fault(backup):
        try:
            dev.step("model", 2, fail=True, checkpoint=backup)
        except OSError:
            return
        raise AssertionError("missing injected error")

    fault(True)
    check_step(dev, ref, "model", t)
    fault(False)
    try:
        dev.step("model", 0)
    except ValueError as err:
        assert "invalid state" in str(err)
    else:
        raise AssertionError("read of invalid cache")
    assert dev.invalid == {"model.K", "model.V"}
    check_step(dev, ref, "draft", t)
    dev.reset(["model"])
    ref.reset(["model"])
    assert len(dev.state["draft.K"]) == 3 and not len(dev.state["model.K"])
    for i in range(LIMIT):
        check_step(dev, ref, "model", i)
    try:
        dev.step("model", 0)
    except ValueError as err:
        assert "extent" in str(err)
    else:
        raise AssertionError("over capacity")
    assert len(dev.state["model.K"]) == LIMIT and not dev.invalid
    receipt = dict(
        root=f.root,
        model=f.index.subject,
        programs={k: v["subject"] for k, v in f.m["programs"].items()},
        comparisons=len(errors),
        max_abs=max(errors),
        lengths={k: len(x) for k, x in dev.state.items()},
        failure_after_key=True,
        restored=True,
        invalid_without_backup=True,
        isolated_fork=True,
    )
    print(f"Stateful decoder: {receipt['comparisons']} comparisons, max absolute error {receipt['max_abs']:.3g}")
    return receipt


def stateful():
    spec = Path(__file__).resolve().parents[1] / "spec"
    cases = json.loads((spec / "conformance/cases.json").read_text())
    case = next(c for c in cases if c["file"] == "examples/stateful.xyloq" and "request" not in c)
    with File(spec / case["file"]) as model:
        return check_open(model, case["root"])
