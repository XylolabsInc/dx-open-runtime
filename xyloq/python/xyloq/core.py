"""Core operations and transaction boundary. No importer or model handlers."""

import math
import time
from collections import Counter
from contextvars import ContextVar
from functools import wraps

import numpy as np

from ._arrays import DT, array, bfloat16, dtype
from .validate import FLOAT, Limit, check, replacement, require_budget, state_bounds
from .wire import canonical, sha


def cast(x, d):
    src = dtype(x)
    if src == d:
        return x
    if d in ("bf16", "f16", "f32") and (
        src in ("i64", "u64") or (src in ("i32", "u32", "f64") and d == "bf16")
    ):
        # Direct rounding of the integer ratio avoids two roundings through binary32.
        precision, emin = {"bf16": (8, -126), "f16": (11, -14), "f32": (24, -126)}[d]

        def one(t):
            if not t:
                return float(t)
            a, b = t.as_integer_ratio() if type(t) is float else (t, 1)
            shift = max(emin, abs(a).bit_length() - b.bit_length()) - precision + 1
            q, r = divmod(abs(a) << max(0, -shift), b << max(0, shift))
            q += (r * 2, q % 2) > (b << max(0, shift), 0)
            return math.copysign(math.ldexp(q, shift), a)

        if src == "i64" and (x.size == 0 or (x.min() >= -(2**24) and x.max() <= 2**24)):
            return array(x, d)
        return array([one(t.item()) for t in x.flat], d).reshape(x.shape)
    if d in FLOAT or d == "bool":
        if src == "bf16" and d == "f32":
            return x.view("<f4")
        return array(x, d)
    info = np.iinfo(DT[d])
    if src in FLOAT:
        t = np.rint(x.astype("f8"))
        if d in ("u64", "i64"):
            high = t >= float(int(info.max) + 1)
            return np.where(
                high,
                np.array(info.max, DT[d]),
                np.where(high, 0.0, np.maximum(t, float(info.min))).astype(DT[d]),
            )
        return t.clip(info.min, info.max).astype(DT[d])
    if src == "u64":
        return np.minimum(x, np.uint64(info.max)).astype(DT[d])
    if d == "u64":
        return np.maximum(x.astype("i8"), 0).astype("u8")
    return x.astype("i8").clip(info.min, info.max).astype(DT[d])


def scalar(t):
    check(t.shape == (), "scalar")
    return t.item()


BUDGET = ContextVar("budget", default=1 << 30)


def bound(shape, itemsize=8, budget=None):
    check(len(shape) <= 8 and all(0 <= v < 2**31 for v in shape), "dimension")
    check(math.prod(shape) * itemsize <= 2**40, "value size")
    require_budget(
        math.prod(shape) * itemsize <= (BUDGET.get() if budget is None else budget), "allocation limit"
    )
    return shape


def budgeted(fn):
    @wraps(fn)
    def run(self, *a, **kw):
        token = BUDGET.set(getattr(self, "vm", self).value_budget)
        try:
            return fn(self, *a, **kw)
        finally:
            BUDGET.reset(token)

    return run


def extreme(x, y, maximum):
    op = np.maximum if maximum else np.minimum
    out = op(x, y)
    if dtype(x) not in FLOAT:
        return out
    same = (x == 0) & (y == 0)
    signed = np.signbit(x) & np.signbit(y) if maximum else np.signbit(x) | np.signbit(y)
    return np.where(same, np.where(signed, -0.0, 0.0).astype(x.dtype), out)


def reduce_tree(x, axis, op):
    if not x.shape[axis]:
        check(op == "sum", "empty largest")
        return np.zeros(x.shape[:axis] + x.shape[axis + 1 :], x.dtype)
    v = np.moveaxis(x, axis, 0)
    low_precision = dtype(x) == "bf16"
    while len(v) > 1:
        n = len(v) // 2 * 2
        a, b = v[:n:2], v[1:n:2]
        v2 = a + b if op == "sum" else extreme(a, b, True)
        v2 = sane(bfloat16(v2) if low_precision else v2)
        v = np.concatenate([v2, v[-1:]]) if n < len(v) else v2
    return v[0]


def sane(x):
    x = np.asarray(x)
    bound(x.shape, x.itemsize)
    if dtype(x) in FLOAT:
        check(np.isfinite(x).all(), "nonfinite")
    return x


ELEM = dict(
    add=np.add,
    sub=np.subtract,
    mul=np.multiply,
    div=np.divide,
    min=np.minimum,
    max=np.maximum,
    floor_div=np.floor_divide,
    mod=np.remainder,
    lt=np.less,
    eq=np.equal,
    select=np.where,
    exp=np.exp,
    log=np.log,
    sin=np.sin,
    cos=np.cos,
    tanh=np.tanh,
    sqrt=np.sqrt,
    round=np.rint,
)
ELEM.update({"and": np.logical_and, "or": np.logical_or})


def primitive(op, xs, a):
    result = _primitive(op, xs, a)
    if op in {"lit", "cast", "nonzero", "dim", "range", "order", "bits", "eq", "lt"}:
        return result
    source = xs[1] if op == "select" else xs[0]
    return bfloat16(result) if dtype(source) == "bf16" else result


def _primitive(op, xs, a):
    if op == "lit":
        return cast(np.array(a[1], dtype="i8"), a[0])
    x, *rest = xs
    if op == "nonzero":
        capacity = a[0]
        bound([capacity, x.ndim])
        count = int(np.count_nonzero(x))
        out = np.full((capacity, x.ndim), -1, "i8")
        if count and capacity and x.ndim:
            j = 0
            for i in np.ndindex(x.shape):
                if x[i]:
                    out[j] = i
                    j += 1
                    if j == capacity:
                        break
        return out, np.array(count, "i8")
    if op in ("bit_and", "bit_or", "bit_xor", "shl", "shr"):
        bound(np.broadcast_shapes(x.shape, rest[0].shape), x.itemsize)
        if op in ("shl", "shr"):
            check(np.all(rest[0] < 8 * x.itemsize), "shift count")
        return {
            "bit_and": np.bitwise_and,
            "bit_or": np.bitwise_or,
            "bit_xor": np.bitwise_xor,
            "shl": np.left_shift,
            "shr": np.right_shift,
        }[op](*xs)
    if op in ELEM:
        if rest:
            bound(np.broadcast_shapes(*(v.shape for v in xs)), 1 if op in ("eq", "lt") else xs[-1].itemsize)
        if op in ("floor_div", "mod", "div"):
            check(np.all(rest[0] != 0), "division by zero")
        if op in ("min", "max"):
            return extreme(x, rest[0], op == "max")
        return ELEM[op](*xs)
    if op == "cast":
        bound(x.shape, np.dtype(DT[a[0]]).itemsize)
        return cast(x, a[0])
    if op == "erf":
        return np.fromiter((math.erf(t) for t in x.flat), x.dtype, count=x.size).reshape(x.shape)
    if op == "range":
        n = scalar(x)
        bound([n])
        return np.arange(n, dtype="i8")
    if op == "reshape":
        shape = [scalar(t) for t in rest]
        check(all(-1 <= t < 2**31 for t in shape), "reshape")
        return x.reshape(shape)
    if op == "bits":
        w, signed = a
        pos = rest[0]
        bound(pos.shape)
        check(np.all(pos >= 0) and np.all(pos <= x.size * 8 - w), "bit range")
        y = np.zeros_like(pos)
        for bit in range(w):
            offset = pos + bit
            y |= ((x.ravel()[offset // 8].astype("i8") >> (offset % 8)) & 1) << bit
        return (y ^ (1 << (w - 1))) - (1 << (w - 1)) if signed else y
    axis = a[0]
    if op == "expand":
        bound(x.shape + (1,), x.itemsize)
        return np.expand_dims(x, axis)
    check(-x.ndim <= axis < x.ndim, "axis")
    axis %= x.ndim
    if op == "squeeze":
        return x.squeeze(axis)
    if op == "dim":
        return np.array(x.shape[axis], dtype="i8")
    if op == "swap":
        return x.swapaxes(*a)
    if op == "cat":
        shape = list(x.shape)
        check(
            all(
                t.ndim == x.ndim
                and t.shape[:axis] + t.shape[axis + 1 :] == x.shape[:axis] + x.shape[axis + 1 :]
                for t in xs
            ),
            "cat shape",
        )
        shape[axis] = sum(t.shape[axis] for t in xs)
        bound(shape, x.itemsize)
        return np.concatenate(xs, axis)
    if op == "order":
        bound(x.shape)
        ranked = np.argsort(np.flip(x, axis=axis), axis=axis, kind="stable")
        return (x.shape[axis] - 1 - np.flip(ranked, axis=axis)).astype("i8")
    if op == "scatter":
        ids, updates = rest
        check(
            ids.shape == updates.shape
            and ids.ndim == x.ndim
            and all(i == axis or n == ids.shape[i] for i, n in enumerate(x.shape)),
            "scatter shape",
        )
        check(np.all(ids >= 0) and np.all(ids < x.shape[axis]), "index")
        bound(x.shape, x.itemsize)
        out = x.copy()
        for p in np.ndindex(ids.shape):
            dest = p[:axis] + (ids[p],) + p[axis + 1 :]
            update = (out[dest] + updates[p] if a[1] == "add"
                      else extreme(out[dest], updates[p], a[1] == "max"))
            out[dest] = sane(bfloat16(update) if dtype(x) == "bf16" else update)
        return out
    if op == "prefix":
        bound(x.shape, x.itemsize)
        add = len(a) == 1 or a[1] == "add"
        if add and dtype(x) != "bf16":
            return np.cumsum(x, axis=axis, dtype=x.dtype)
        out = np.moveaxis(x.copy(), axis, 0)
        for j in range(1, len(out)):
            out[j] = (sane(bfloat16(out[j - 1] + out[j])) if add
                      else extreme(out[j - 1], out[j], a[1] == "max"))
        return np.moveaxis(out, 0, axis)
    if op in ("sum", "largest"):
        bound(x.shape[:axis] + x.shape[axis + 1 :], x.itemsize)
        return reduce_tree(x, axis, op)
    if op in ("take", "along"):
        j = rest[0]
        check(np.all(j >= 0) and np.all(j < x.shape[axis]), "index")
        if op == "take":
            bound(x.shape[:axis] + j.shape + x.shape[axis + 1 :], x.itemsize)
            return np.take(x, j, axis)
        check(
            x.ndim == j.ndim and all(i == axis or n == j.shape[i] for i, n in enumerate(x.shape)), "along"
        )
        bound(j.shape, x.itemsize)
        return np.take_along_axis(x, j, axis=axis)
    raise ValueError("no core implementation " + op)


class VM:
    def __init__(self, file, fast=False, fuel=2_000_000, deadline=math.inf, value_budget=1 << 30):
        self.value_budget = value_budget
        self.file, self.g = file, file.m["graph"]
        self.fuel, self.deadline = fuel, deadline
        self.cache, self.hits, self.impl = {}, Counter(), {}
        self.trace = None
        for _, _, row in self.g["resources"].values():
            for _ in self.file.blocks(row):
                pass
        if fast:
            from .library import implementations

            for k, f in self.g["functions"].items():
                if "/" in k:
                    triple = k, self.g["sets"][k], sha(canonical(f)).hex()
                    if triple in implementations:
                        self.impl[k] = implementations[triple]

    def tensor(self, k):
        if k not in self.cache:
            d, shape = self.file.index[k][:2]
            bound(shape, np.dtype(DT[d]).itemsize)
            self.cache[k] = self.file.tensor(k)
        return self.cache[k]

    def tick(self):
        self.fuel -= 1
        require_budget(self.fuel >= 0 and time.monotonic() < self.deadline, "work/time limit")

    @budgeted
    def call(self, name, *xs):
        self.tick()
        f = self.g["functions"][name]
        args, outputs = self.file.signatures[name]
        check([dtype(x) for x in xs] == args, "argument types " + name)
        if name in self.impl:
            from .library import accepts
        if name in self.impl and accepts(name, xs):
            self.hits[name] += 1
            result = [sane(x) for x in self.impl[name](*xs)]
        else:
            env = {key: v for (key, _), v in zip(f["in"], xs)}
            uses = Counter(r for _, _, rs, _ in f["body"] for r in rs)
            uses.update(f["out"])

            def get(k):
                if k.startswith("$"):
                    return self.tensor(k[1:])
                uses[k] -= 1
                return env.pop(k) if uses[k] == 0 else env[k]

            for i, (dst, op, refs, attr) in enumerate(f["body"]):
                try:
                    self.tick()
                    values = [get(r) for r in refs]
                    if "/" in op or op == "call":
                        ys = self.call(attr[0] if attr else op, *values)
                    elif op == "if":
                        ys = self.call(attr[0 if scalar(values[0]) else 1], *values[1:])
                    elif op == "loop":
                        n, carried, count = scalar(values[0]), values[1:], 0
                        check(0 <= n <= attr[1], "loop cap")
                        for j in range(n):
                            *carried, again = self.call(attr[0], np.array(j, dtype="i8"), *carried)
                            count += 1
                            if not scalar(again):
                                break
                        ys = carried + [np.array(count, dtype="i8")]
                    else:
                        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                            raw = primitive(op, values, attr)
                            ys = [sane(v) for v in raw] if op == "nonzero" else [sane(raw)]
                    if self.trace:
                        self.trace(name, i, op, ys)
                    env.update(zip(dst, ys, strict=True))
                except Limit:
                    raise
                except (ValueError, IndexError, OverflowError, FloatingPointError) as e:
                    raise ValueError(f"{name}[{i}] {op}: {e}") from None
            result = [get(k) for k in f["out"]]
        check([dtype(x) for x in result] == outputs, "result types " + name)
        return result


class Session:
    def __init__(self, vm, entries=None):
        from .admission import group

        self.vm = vm
        self.owned = frozenset(vm.g["states"] if entries is None else group(vm.g, entries))
        self.reset()

    @budgeted
    def reset(self, entries=None):
        from .admission import group

        states = self.vm.g["states"]
        keys = group(self.vm.g, entries) if entries is not None else self.owned
        check(keys <= self.owned, "state outside session")
        fresh = {}
        for k in keys:
            d, shape, init = states[k]
            shape, _ = state_bounds(shape)
            bound(shape, np.dtype(DT[d]).itemsize)
            fresh[k] = np.zeros(shape, DT[d]) if init is None else self.vm.tensor(init)
        self.state = {**getattr(self, "state", {}), **fresh}
        self.invalid = getattr(self, "invalid", set()) - keys

    def fork(self):
        other = object.__new__(Session)
        other.vm, other.state = self.vm, self.state.copy()
        other.invalid = self.invalid.copy()
        other.owned = self.owned
        return other

    @budgeted
    def run(self, entry, data, units=None, commit=True):
        vm = self.vm
        e = vm.g["entries"][entry]
        check(self.owned.issuperset(e["read"] + e["write"]), "state outside session")
        check(self.invalid.isdisjoint(e["read"] + e["write"]), "invalid state, reset required")
        dims = {}

        def ports(spec, tensors):
            check(len(spec) == len(tensors), "port count")
            for (key, d, shape, _), x in zip(spec, tensors):
                check(dtype(x) == d and x.ndim == len(shape), "port " + key)
                for symbol, actual in zip(shape, x.shape):
                    if isinstance(symbol, str):
                        lo, hi = e["bounds"][symbol]
                        check(lo <= actual <= hi, "bound " + symbol)
                        symbol = dims.setdefault(symbol, actual)
                    check(symbol == actual, "shape " + key)
                sane(x)

        expected = {k: unit for k, _, _, unit in e["in"]}
        check(data.keys() == expected.keys() and (units is None or units == expected), "input names/units")
        args = [data[k] for k in expected]
        ports(e["in"], args)
        ys = vm.call(e["fn"], *args, *(self.state[k] for k in e["read"]))
        n = len(e["out"])
        ports(e["out"], ys[:n])
        updates = {}
        for k, x in zip(e["write"], ys[n:], strict=True):
            replacement(self.vm.g["states"][k], dtype(x), x.shape)
            sane(x)
            updates[k] = x.copy()
        answer = {p[0]: x.copy() for p, x in zip(e["out"], ys)}
        vm.tick()
        if commit:
            self.state.update(updates)
        return answer
