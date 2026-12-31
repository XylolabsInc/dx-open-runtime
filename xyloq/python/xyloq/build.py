"""A small expression builder. Each object below names an SSA value."""

from copy import deepcopy

import numpy as np

from .core import dtype
from ._arrays import array
from .validate import infer


def empty():
    return dict(
        graph={k: {} for k in ("sets", "states", "resources", "functions", "entries")},
        assets={},
        programs={},
        requires={},
        optional={},
        extra={},
    )


def cat(xs, axis=-1):
    return xs[0].b.op("cat", *xs, attr=[axis])


def stack(xs, axis=0):
    return cat([x.E(axis) for x in xs], axis)


class X:
    def __init__(self, b, name, d):
        self.b, self.name, self.d = b, name, d

    def coerce(self, x):
        return x if isinstance(x, X) else self.b.lit(x, self.d)

    def op(self, op, *args, attr=()):
        return self.b.op(op, self, *args, attr=attr)

    def __add__(self, y):
        return self.op("add", self.coerce(y))

    def __sub__(self, y):
        return self.op("sub", self.coerce(y))

    def __mul__(self, y):
        return self.op("mul", self.coerce(y))

    def __truediv__(self, y):
        return self.op("div", self.coerce(y))

    def __floordiv__(self, y):
        return self.op("floor_div", self.coerce(y))

    def __mod__(self, y):
        return self.op("mod", self.coerce(y))

    def __lt__(self, y):
        return self.op("lt", self.coerce(y))

    def __le__(self, y):
        return ~(self.coerce(y) < self)

    def __gt__(self, y):
        return self.coerce(y) < self

    def __ge__(self, y):
        return ~(self < y)

    def __neg__(self):
        return self.coerce(0) - self

    def __and__(self, y):
        return self.op("and", y)

    def __or__(self, y):
        return self.op("or", y)

    def __invert__(self):
        return self.eq(0)

    def __rsub__(self, y):
        return self.coerce(y) - self

    def __rtruediv__(self, y):
        return self.coerce(y) / self

    __radd__ = __add__
    __rmul__ = __mul__

    def eq(self, y):
        return self.op("eq", self.coerce(y))

    def max(self, y):
        return self.op("max", self.coerce(y))

    def min(self, y):
        return self.op("min", self.coerce(y))

    def cast(self, d="f32"):
        return self if self.d == d else self.op("cast", attr=[d])

    def E(self, a=-1):
        return self.op("expand", attr=[a])

    def S(self, a=-1):
        return self.op("squeeze", attr=[a])

    def T(self, a=-1, b=-2):
        return self.op("swap", attr=[a, b])

    def R(self, *dims):
        return self.op("reshape", *(self.b.ix(x) for x in dims))

    def dim(self, a=-1):
        return self.op("dim", attr=[a])

    def sum(self, a=-1):
        return self.op("sum", attr=[a])

    def largest(self, a=-1):
        return self.op("largest", attr=[a])

    def order(self, a=-1):
        return self.op("order", attr=[a])

    def mean(self, a=-1):
        return self.sum(a) / self.dim(a).cast(self.d)

    def take(self, i, a=-1):
        return self.op("take", self.b.ix(i), attr=[a])

    def along(self, i, a=-1):
        return self.op("along", i, attr=[a])

    def slice(self, start, stop, a=-1):
        return self.take(self.b.range(stop - start) + start, a)

    def sqrt(self):
        return self.op("sqrt")

    def exp(self):
        return self.op("exp")

    def log(self):
        return self.op("log")

    def tanh(self):
        return self.op("tanh")

    def sigmoid(self):
        t = self.min(-self).exp()
        return (self < 0).choose(t, 1) / (1 + t)

    def silu(self):
        return self * self.sigmoid()

    def norm(self):
        return self / (self * self).sum().sqrt().max(1e-12).E()

    def argmax(self):
        return self.order().take(0)

    def softmax(self):
        e = (self - self.largest().E()).exp()
        return e / e.sum().E()

    def choose(self, yes, no):
        ref = yes if isinstance(yes, X) else no
        return self.op("select", ref.coerce(yes), ref.coerce(no))

    def __matmul__(self, y):
        if self.d == "f32" and not self.b.closed:
            return self.b.std("matmul", self, y)
        return (self.E() * y.E(-3)).sum(-2)


class Builder:
    def __init__(self, m, items, name, inputs, closed=False):
        self.g, self.items, self.name, self.closed = m["graph"], items, name, closed
        self.fs = self.g["functions"]
        self.f = {"in": [[k, d] for k, d in inputs.items()], "body": [], "out": []}
        self.fs[name] = self.f
        self.args = {k: X(self, k, d) for k, d in inputs.items()}
        self.literals = {}
        self.counter = 0

    def w(self, name):
        return X(self, "$" + name, dtype(self.items[name]))

    def constant(self, x, d="f32"):
        from .wire import sha

        array = array(x, d)
        k = "c" + sha(str((array.shape, d)).encode() + array.tobytes()).hex()[:24]
        self.items[k] = array
        return self.w(k)

    def lit(self, x, d="f32"):
        if isinstance(x, X):
            return x
        if int(x) != x or abs(x) >= 2**53:
            if self.closed:
                raise ValueError("pass fractional constants as arguments")
            return self.constant(x, d)
        key = (int(x), d)
        if key not in self.literals:
            self.literals[key] = self.op("lit", attr=[d, int(x)])
        return self.literals[key]

    def ix(self, x):
        return self.lit(x, "i64")

    def range(self, x):
        return self.ix(x).op("range")

    def op(self, op, *xs, attr=(), outputs=None):
        ds = outputs or infer(op, [x.d for x in xs], list(attr), None)
        names = ["r" + str(i) for i in range(self.counter, self.counter + len(ds))]
        self.counter += len(ds)
        self.f["body"].append([names, op, [x.name for x in xs], list(attr)])
        values = [X(self, k, d) for k, d in zip(names, ds)]
        return values[0] if len(values) == 1 else values

    def std(self, op, *xs):
        from .library import registry

        k = "std/" + op
        lib = registry[k]
        self.g["sets"][k] = lib["version"]
        for name, fn in lib.get("helpers", {}).items():
            if name in self.fs and self.fs[name] != fn:
                raise ValueError("helper collision " + name)
            self.fs[name] = deepcopy(fn)
        if k not in self.fs:
            self.fs[k] = deepcopy(lib["definition"])
        return self.op(k, *xs, outputs=lib["outputs"])

    def finish(self, ys):
        self.f["out"] = [x.name for x in ys]

    def entry(self, name, ins, outs, bounds=None, read=(), write=()):
        self.g["entries"][name] = {
            "fn": self.name,
            "in": ins,
            "out": outs,
            "bounds": bounds or {},
            "read": list(read),
            "write": list(write),
        }
