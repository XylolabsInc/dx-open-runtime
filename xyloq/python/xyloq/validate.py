"""Static validation shared by the reference writer and reader."""

import math
import re

WIDTH = dict(bool=1, u8=1, i8=1, i16=2, u16=2, i32=4, i64=8,
             f16=2, bf16=2, f32=4, f64=8, u32=4, u64=8)
FLOAT = {"bf16", "f16", "f32", "f64"}
ID = re.compile("[A-Za-z][A-Za-z0-9_.-]{0,254}")


class Malformed(ValueError):
    pass


class Unsupported(ValueError):
    pass


class Policy(ValueError):
    pass


class Limit(ValueError):
    pass


def require_budget(ok, message="resource budget"):
    if not ok:
        raise Limit(message)


def check(ok, message="invalid graph"):
    if not ok:
        raise Malformed(message)


def size(d, shape):
    return WIDTH[d] * math.prod(shape)


def integer(x, lo=0, hi=9007199254740991):
    return type(x) is int and lo <= x <= hi


def ident(x):
    return type(x) is str and ID.fullmatch(x)


RESERVED = {"xyloq", "std", "text", "data", "example", "mock", "app", "test", "research"}


def namespace(ns):
    return ident(ns) and (
        ns in RESERVED
        or (
            "." in ns
            and all(re.fullmatch("[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", k) for k in ns.split("."))
        )
    )


def qualified(x):
    if not isinstance(x, str) or x.count("/") != 1:
        return False
    ns, key = x.split("/")
    return namespace(ns) and ident(key)


def row_id(x):
    return isinstance(x, str) and x.count(":") <= 1 and all(map(ident, x.split(":")))


def digest(x):
    return type(x) is str and re.fullmatch("[a-f0-9]{64}", x)


def exact(x, fields):
    check(type(x) is dict and set(x) == set(fields.split()), "fields " + fields)


def pairs(x, valid=ident):
    check(type(x) is dict and all(valid(k) for k in x), "dictionary")
    return x.items()


def version(x):
    return integer(x, 1, 2147483647)


def vector(x, count=None):
    check(type(x) is list and (count is None or len(x) == count), "list")
    return x


def distinct(x):
    vector(x)
    check(len(set(x)) == len(x), "duplicate")


def shape_check(d, shape, bounds):
    check(d in WIDTH and len(vector(shape)) <= 8, "dtype or rank")
    maxima = []
    for n in shape:
        if ident(n):
            n = bounds[n][1]
        check(integer(n, 0, 2147483647), "dimension")
        maxima.append(n)
    check(size(d, maxima) <= 2**40, "value size")


UNARY = "exp log sin cos tanh erf sqrt round".split()
BINARY = "add sub mul min max div mod floor_div lt eq and or".split()
AXES = "sum largest prefix order dim expand squeeze cat take along swap".split()
CORE = (
    UNARY
    + BINARY
    + AXES
    + "lit cast select range reshape bits call if loop scatter nonzero bit_and bit_or bit_xor shl shr".split()
)


def infer(op, ts, a, invoke):
    def arity(n, attrs=0):
        check(len(ts) == n and len(a) == attrs, "arity " + op)

    if qualified(op) or op == "call":
        arity(len(ts), int(op == "call"))
        return invoke(a[0] if a else op, ts)
    check(op in CORE, "unknown op " + str(op))
    if op == "if":
        check(len(a) == 2 and ts[0] == "bool", "if")
        result = invoke(a[0], ts[1:])
        check(invoke(a[1], ts[1:]) == result, "arms")
        return result
    if op == "loop":
        check(len(a) == 2 and integer(a[1], 0, 2147483647) and len(ts) >= 2 and ts[0] == "i64", "loop")
        check(invoke(a[0], ts) == ts[1:] + ["bool"], "carry")
        return ts[1:] + ["i64"]
    if op == "lit":
        arity(0, 2)
        check(a[0] in WIDTH and integer(a[1], 1 - 2**53), "literal")
        return [a[0]]
    d = ts[0]
    if op == "scatter":
        arity(3, 2)
        check(
            d != "bool" and ts == [d, "i64", d] and integer(a[0], -8, 7) and a[1] in ("add", "min", "max"),
            "scatter",
        )
    elif op == "nonzero":
        arity(1, 1)
        check(ts == ["bool"] and integer(a[0], 0, 2147483647), "nonzero")
        return ["i64", "i64"]
    elif op in ("bit_and", "bit_or", "bit_xor", "shl", "shr"):
        arity(2)
        check(d in ("u32", "u64") and ts[1] == d, "unsigned operands")
    elif op == "prefix" and len(a) == 2:
        arity(1, 2)
        check(d != "bool" and integer(a[0], -8, 7) and a[1] in ("add", "min", "max"), "prefix")
    elif op in UNARY:
        arity(1)
        check(d in FLOAT, "float")
    elif op in BINARY:
        arity(2)
        check(d == ts[1], "binary types " + op)
        if op != "eq":
            check((op in ("and", "or")) == (d == "bool"), op)
        if op in ("div", "floor_div", "mod"):
            check((d in FLOAT) == (op == "div"), op)
        if op in ("lt", "eq"):
            d = "bool"
    elif op in AXES:
        arity(2 if op in ("take", "along") else len(ts) if op == "cat" else 1, 2 if op == "swap" else 1)
        check(all(integer(axis, -8, 7) for axis in a), "axis")
        if op in ("sum", "largest", "prefix", "order"):
            check(d != "bool", "reduction")
        if op in ("take", "along"):
            check(ts[1] == "i64", "indices")
        if op in ("order", "dim"):
            d = "i64"
        if op == "cat":
            check(len(set(ts)) == 1, "cat")
    elif op == "cast":
        arity(1, 1)
        check(a[0] in WIDTH, "cast")
        d = a[0]
    elif op == "select":
        arity(3)
        check(d == "bool" and ts[1] == ts[2], "select")
        d = ts[1]
    elif op == "range":
        arity(1)
        check(d == "i64", "range")
    elif op == "reshape":
        check(not a and len(ts) <= 9 and all(x == "i64" for x in ts[1:]), "reshape")
    elif op == "bits":
        arity(2, 2)
        check(ts == ["u8", "i64"] and integer(a[0], 1, 32) and type(a[1]) is bool, "bits")
        d = "i64"
    return [d]


def graph(g, idx):
    exact(g, "sets functions entries states resources")
    for k, v in pairs(g["sets"], qualified):
        check(version(v), "namespace")
    fs, states = g["functions"], g["states"]
    pairs(fs, lambda k: ident(k) or qualified(k) and k in g["sets"])
    for _, r in pairs(g["resources"]):
        fmt, v, key = vector(r, 3)
        check(qualified(fmt) and version(v) and idx[key][0] != "blob", "resource")
    for k, s in pairs(states):
        d, shape, init = vector(s, 3)
        low, high = state_bounds(shape)
        shape_check(d, high, {})
        check(init is None or idx[init][:2] == (d, tuple(low)), "state init")
    sig, depth, active = {}, {}, set()
    check(all(k in fs for k in g["sets"]), "unbound function version")

    def visit(name):
        if name in sig:
            return sig[name]
        check(name not in active and len(active) < 32, "cycle or depth")
        active.add(name)
        f = fs[name]
        exact(f, "in out body")
        local, callees = {}, set()
        closed = qualified(name)
        for item in vector(f["in"]):
            key, d = vector(item, 2)
            check(ident(key) and key not in local and d in WIDTH, "parameter")
            local[key] = d
        inputs = list(local.values())

        def invoke(fn, types):
            args, ret = visit(fn)
            check(args == types, "call signature " + fn)
            callees.add(fn)
            return ret

        def resolve(ref):
            if ref.startswith("$"):
                check(not closed, "definition captures row")
                d = idx[ref[1:]][0]
                check(d in WIDTH, "blob reference")
                return d
            return local[ref]

        for node in vector(f["body"]):
            names, op, refs, attr = vector(node, 4)
            result = infer(op, [resolve(x) for x in vector(refs)], vector(attr), invoke)
            for key, d in zip(vector(names, len(result)), result):
                check(ident(key) and key not in local, "SSA")
                local[key] = d
        check(vector(f["out"]), "empty result")
        sig[name] = inputs, [resolve(x) for x in f["out"]]
        depth[name] = 1 + max((depth[k] for k in callees), default=0)
        check(depth[name] <= 32, "depth")
        active.remove(name)
        return sig[name]

    for k in fs:
        visit(k)
    check(g["entries"], "entries")
    for _, e in pairs(g["entries"]):
        exact(e, "fn in out bounds read write")
        for _, pair in pairs(e["bounds"]):
            lo, hi = vector(pair, 2)
            check(integer(lo) and integer(hi, lo, 2147483647), "bounds")
        for port, effect, expected in zip(("in", "out"), ("read", "write"), sig[e["fn"]]):
            seen, ds = set(), []
            for rec in vector(e[port]):
                k, d, shape, unit = vector(rec, 4)
                check(ident(k) and k not in seen and type(unit) is str and unit, "name/unit")
                shape_check(d, shape, e["bounds"])
                seen.add(k)
                ds.append(d)
            distinct(e[effect])
            check(ds + [states[k][0] for k in e[effect]] == expected, "entry types")
    return sig


def state_bounds(shape):
    lo, hi = [], []
    for axis in vector(shape):
        if type(axis) is list:
            a, b = vector(axis, 2)
            check(integer(a, 0, 2147483647) and integer(b, a + 1, 2147483647), "state bounds")
        else:
            a = b = axis
        lo.append(a)
        hi.append(b)
    return lo, hi


def replacement(state, actual_dtype, actual_shape):
    """Check a proposed result before committing any session write."""
    dtype, shape, _ = state
    lo, hi = state_bounds(shape)
    check(
        actual_dtype == dtype
        and len(actual_shape) == len(lo)
        and all(integer(n, a, b) for a, n, b in zip(lo, actual_shape, hi)),
        "state shape",
    )


def features(m):
    supported = {"xyloq/core": 1, "xyloq/dispatch": 1, "xyloq/state-bounds": 1}
    for group in ("requires", "optional"):
        for key, spec in pairs(m[group], qualified):
            v, since = vector(spec, 2)
            check(version(v) and type(since) is str and since, "feature")
    check(not m["requires"].keys() & m["optional"].keys(), "feature conflict")
    for key, (v, since) in m["requires"].items():
        if supported.get(key) != v:
            local = "v1" if key in supported else "unknown"
            raise Unsupported(f"need {key} v{v} since {since}, local {local}")


def manifest(m, idx):
    features(m)
    check(type(m["extra"]) is dict, "extra")
    for _, asset in pairs(m["assets"]):
        fmt, v, row = vector(asset, 3)
        check(qualified(fmt) and version(v) and idx[row][0] == "blob", "asset")
    sig = graph(m["graph"], idx)
    if any(type(axis) is list for _, shape, _ in m["graph"]["states"].values() for axis in shape):
        check("xyloq/state-bounds" in m["requires"], "state bounds feature")
    subjects={}
    for _, p in pairs(m["programs"]):
        exact(p, "fn target subject needs promise schedule")
        check("xyloq/dispatch" in m["requires"], "dispatch feature")
        name=p["fn"]
        check(name in sig and type(p["needs"]) is dict,"program function")
        if name not in subjects:subjects[name]=idx.program_subject(m["graph"],name)
        check(p["subject"]==subjects[name],"function/subject")
        backend, v, n = vector(p["target"], 3)
        check(qualified(backend) and version(v) and integer(n, 1, 65536), "target")
        if p["promise"] is not None and p["promise"] != "exact":
            tag, kind, inp, ref, count, x, y = vector(p["promise"], 7)
            check(
                tag == "measured"
                and digest(inp)
                and digest(ref)
                and integer(count, 1)
                and integer(x)
                and integer(y)
                and ((kind == "lm" and y <= 10**9) or (kind == "values" and y <= x)),
                "promise",
            )
        d, _, part, *_ = idx[p["schedule"]]
        check(d == "blob" and part == 0, "schedule must be inline")
    return sig
