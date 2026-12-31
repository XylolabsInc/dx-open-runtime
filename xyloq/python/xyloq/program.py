"""Program policy and an inert, allowlisted two-kernel CPU simulator."""

import math

import numpy as np

from .core import VM, Session, dtype
from .dispatch import NONE, Member, Patch, Slot, encode
from .validate import check
from .wire import canonical, sha

# Example application profile. These tolerances are not file defaults.
DEFAULT_POLICY = {"values": (50_000_000, 20_000_000)}


def receipt(inputs, reference, candidate, lm=False):
    def digest(xs):
        return sha(
            b"".join(canonical([dtype(x), list(x.shape), x.nbytes]) + b"\n" + x.tobytes() for x in xs)
        ).hex()

    check(inputs and len(inputs) == len(reference) == len(candidate), "comparison cases")
    for a, b in zip(reference, candidate):
        check(
            a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all() and np.isfinite(b).all(),
            "comparison",
        )
    if lm:

        def logp(rows):
            t = np.concatenate(rows).astype("f8")
            t -= t.max(-1, keepdims=True)
            return t - np.log(np.exp(t).sum(-1, keepdims=True))

        a, b = logp(reference), logp(candidate)
        x = max(0.0, float((np.exp(a) * (a - b)).sum(-1).mean()))
        y = float((a.argmax(-1) == b.argmax(-1)).mean())
    else:
        errors = np.concatenate([np.abs(a.astype("f8") - b).ravel() for a, b in zip(reference, candidate)])
        x, y = float(errors.max()), float(errors.mean())
    return [
        "measured",
        "lm" if lm else "values",
        digest(inputs),
        digest(reference),
        len(inputs),
        math.ceil(x * 1e9),
        (math.floor if lm else math.ceil)(y * 1e9),
    ]


def admits(promise, policy):
    if policy == "portable" or promise is None:
        return False
    if promise == "exact":
        return policy == "exact" or isinstance(policy, dict)
    _, kind, _, _, _, x, y = promise
    if not isinstance(policy, dict) or kind not in policy:
        return False
    a, b = policy[kind]
    return x <= a and (y >= b if kind == "lm" else y <= b)


def relocate(p, i, image, bases):
    out = bytearray(image)
    for step, at, width, key, delta, unit in p["patches"]:
        if step != i:
            continue
        space, device, bank, offset, *_ = p["slots"][key]
        value, rem = divmod(bases[space, device, bank] + offset + delta, unit)
        check(rem == 0 and 0 <= value < 1 << (8 * width) and not any(out[at : at + width]), "relocation")
        out[at : at + width] = value.to_bytes(width, "little")
    return bytes(out)


def oracle(x, packed):
    """Independent Python integers and explicit nibble arithmetic."""
    values = []
    for byte in packed.ravel().tolist():
        for n in (byte % 16, byte // 16):
            values.append(n if n < 8 else n - 16)
    out = []
    for row in x.tolist():
        sums = []
        for j in range(0, len(values), 8):
            acc = 0
            for a, w in zip(row, values[j : j + 8], strict=True):
                acc = min(524287, max(-524288, acc + a * w))
            sums.append(acc)
        out.append(sums)
    return np.array(out, dtype="i4")


def plan(subject, kind, rows, promise, backend="mock/linear"):
    exact = kind == "mac20"
    n, m, w = (16 * rows, 8 * rows, 8) if exact else (16 * rows, 12 * rows, 48)
    slots = {
        "input": ["host", 0, 0, 0, n, 0, 1],
        "act": ["dram", 0, 0, 0, n, 0, 2],
        "params": ["dram", 0, 1, 0, w, 0, 2],
        "result": ["dram", 0, 0, 128, m, 1, 3],
        "host": ["host", 0, 0, 0, m, 2, 3 if exact else 4],
    }
    steps = [
        [["copy"], ["input"], ["act"], []],
        [["run", "image", 0, 0], ["act", "params"], ["result"], [0]],
        [["copy"], ["result"], ["host"], [1]],
    ]
    if not exact:
        slots["final"] = ["host", 0, 0, 128, m, 3, 4]
        steps.append([["host", "std/silu"], ["host"], ["final"], [2]])
    return dict(
        fn="project",
        target=[backend, 1, 1],
        subject=subject,
        promise=promise,
        needs=dict(
            rows=rows,
            kernel=kind,
            cores=[0],
            phase="both",
            layout="dense",
            precision="a16w4" if exact else "f32",
        ),
        slots=slots,
        inputs=["input"],
        outputs=["host" if exact else "final"],
        weights={"weight": "params"},
        steps=steps,
        patches=[[1, 8, 8, "params", 0, 8]],
    )


def lower(template, label):
    """Lower the mock backend's symbolic buffer names into one schedule."""
    keys = list(template["slots"])
    indices = {name: i for i, name in enumerate(keys)}
    init = {slot: key for key, slot in template["weights"].items()}
    slots = [
        Slot(
            {"host": 0, "dram": 1, "local": 2}[space], dev, domain, off, n, init.get(k, "")
        )
        for k, (space, dev, domain, off, n, first, end) in template["slots"].items()
    ]

    def ids(names):
        return [indices[k] for k in names]

    steps = []
    patches = []
    for j, (engine, r, w, after) in enumerate(template["steps"]):
        op = {"run": 0, "copy": 1, "host": 2}[engine[0]]
        detail = None
        if op == 0:
            _, image, entry, dev = engine
            k = len(slots)
            slots.append(Slot(2, dev, 1, 0, template.get("imageSize", 24), image))
            detail = (dev, NONE, [Member(0, NONE, [(1, k, entry)])])
            for step, at, n, source, disp, scale in template["patches"]:
                if step == j:
                    shift = scale.bit_length() - 1
                    patches.append(
                        Patch(k, at, 0, 8 * n - shift, shift, shift, indices[source], disp, 0, n, 0)
                    )
        elif op == 2:
            detail = engine[1]
        steps.append((op, ids(r), ids(w), after, detail))
    raw = encode(
        dict(
            slots=slots,
            patches=patches,
            tables=[],
            variants=[(0,ids(template["inputs"]),ids(template["outputs"]),steps)],
        )
    )
    decl = {k: template[k] for k in ("fn", "subject", "target", "needs", "promise")}
    decl["schedule"] = "schedule." + label
    return decl, raw


def attach(m, items, label, template):
    decl, raw = lower(template, label)
    m["requires"]["xyloq/dispatch"] = [1, "1.0"]
    m["programs"][label] = decl
    items[decl["schedule"]] = raw


class Mock:
    """Authorize only locally regenerated templates and a separate trusted subject."""

    def __init__(self, trusted, backend="mock/linear", budget=256, precision=("a16w4", "f32")):
        self.backend, self.trusted, self.budget, self.precision = backend, trusted, budget, precision
        self.trace = []
        self.probes = {}

    def run(self, file, x, policy=DEFAULT_POLICY, required=False, inject=None, base=4096):
        entry = file.m["graph"]["entries"]["project"]
        vm = VM(file, fast=True)
        check(x.ndim == 2 and 1 <= len(x) <= 4 and np.isfinite(x).all(), "input shape")
        chosen, why = None, "missing target"
        for name, p in file.m["programs"].items():
            if p["target"] != [self.backend, 1, 1]:
                continue
            kind = p["needs"].get("kernel")
            rows = p["needs"].get("rows")
            if rows not in (1, 4) or len(x) > rows:
                why = "row count"
                continue
            local = plan(self.trusted, kind, rows, p["promise"], self.backend)
            decl, raw = lower(local, name)
            check(
                kind in ("mac20", "rounded")
                and p["subject"] == self.trusted
                and p == decl
                and file.read(decl["schedule"]) == raw,
                "untrusted plan",
            )
            if p["needs"]["precision"] not in self.precision:
                why = "precision"
                continue
            if not admits(p["promise"], policy):
                why = "policy"
                continue
            p = local
            if any(s[3] + s[4] > self.budget for s in p["slots"].values()):
                why = "bank budget"
                continue
            chosen = p
            break
        if chosen is None:
            check(not required, why)
            return Session(VM(file)).run("project", {"x": x})["y"]
        exact = kind == "mac20"
        check(
            dtype(x) == ("i16" if exact else "f32")
            and x.shape[1] == (8 if exact else 4)
            and entry["fn"] == chosen["fn"],
            "input type or shape",
        )
        image = file.read("image")
        check(image == bytes(24), "mock image")
        weight = file.tensor("weight")
        check(weight.nbytes == p["slots"]["params"][4], "binding")
        code = relocate(p, 1, image, {("dram", 0, 1): base})
        check(int.from_bytes(code[8:16], "little") * 8 == base, "base")
        data = {"input": np.pad(x, ((0, rows - len(x)), (0, 0))), "params": weight}
        done = set()
        for i, (engine, reads, writes, after) in enumerate(p["steps"]):
            check(set(after) <= done, "waiting")
            self.trace.append((name, i, engine[0]))
            if inject == i:
                raise OSError(f"{name} step {i} delivery error")
            args = [data[k] for k in reads]
            if engine[0] == "copy":
                result = [args[0].copy()]
            elif engine[0] == "run":
                a, w = args
                result = [oracle(a, w) if exact else a @ (np.rint(w * 100) / 100)]
            else:
                result = vm.call(engine[1], *args)
            for key, value in zip(writes, result, strict=True):
                check(value.nbytes == p["slots"][key][4], "slot bytes")
                self.probes[name, i, key] = data[key] = value
            done.add(i)
        return data[p["outputs"][0]][: len(x)]
