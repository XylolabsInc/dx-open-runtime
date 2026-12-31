"""Carried definitions built with the ordinary graph authoring API."""

from .build import Builder, cat, empty, stack
from .wire import canonical, sha


def keyed(key, counter):
    # Non-cryptographic counter mixer. Every product wraps to 32 bits.
    x = counter + key * 2654435769
    for shift, factor in ((16, 2246822507), (13, 3266489909)):
        x = x.op("bit_xor", x.op("shr", x.coerce(shift))) * factor
    return x.op("bit_xor", x.op("shr", x.coerce(16)))


def product(x, y):
    a, b = x.take(0), x.take(1)
    c, d = y.take(0), y.take(1)
    return stack([a * c - b * d, a * d + b * c], -1)


def fft(m, b, x, stages, inverse):
    """Radix-two Stockham transform, pairs in last axis."""
    body = Builder(m, {}, "std/fft_stage", dict(i="i64", x="f32", sign="f32"), closed=True)
    i, v, sign = body.args.values()
    width = body.lit(1, "u32").op("shl", i.cast("u32")).cast("i64")
    half = v.dim(0) // 2
    first = v.slice(0, half, 0).R(-1, width, 2)
    second = v.slice(half, v.dim(0), 0).R(-1, width, 2)
    angle = sign * (body.lit(13176795) / 4194304) * body.range(width).cast() / width.cast()
    odd = product(second, stack([angle.op("cos"), angle.op("sin")], -1))
    z = cat([first + odd, first - odd], 1).R(-1, 2)
    body.finish([z, sign, body.lit(1, "bool")])
    sign = inverse.choose(b.lit(1), -1)
    result, _, _ = b.op("loop", stages, x, sign, attr=["std/fft_stage", 30], outputs=["f32", "f32", "i64"])
    n = b.lit(1, "u32").op("shl", stages.cast("u32")).cast("i64")
    return result.R(n, 2) / inverse.choose(n.cast(), 1)


def grouped(x, w, bias, indices):
    # [N,C,T], [G,O,I,K], [G,O], [P,K].
    n, g, o, i = x.dim(0), w.dim(0), w.dim(1), w.dim(2)
    patch = x.R(n, g, i, -1).take(indices).E(2)
    z = (patch * w.E(3)).sum().sum(3) + bias.E()
    return z.R(n, g * o, indices.dim(0))


def transpose(x, w, bias, indices, length):
    n, g, o, i = x.dim(0), w.dim(0), w.dim(1), w.dim(2)
    data = x.R(n, g, i, -1).E(2).E()
    updates = (data * w.E(3)).sum(3).R(n, g * o, -1)
    gather = indices.R(-1) + x.b.range(n).E().E() * 0 + x.b.range(g * o).E() * 0
    base = (x.b.range(length) * 0 + x.b.range(n).E().E() * 0 + x.b.range(g * o).E() * 0).cast()
    return base.op("scatter", gather, updates, attr=[2, "add"]) + bias.R(1, g * o, 1)


def gated(m, b, q, k, v, decay, beta, gate, valid, state):
    """Sequence on [time, heads, channels] with per-key decay."""
    types = dict(
        state="f32",
        rows="f32",
        q="f32",
        k="f32",
        v="f32",
        decay="f32",
        beta="f32",
        gate="f32",
        valid="bool",
    )
    body = Builder(m, {}, "std/gated_delta_visit", dict(i="i64", **types), closed=True)
    i, old, ys, *signals = body.args.values()
    query, key, value, a, rate, z, active = [s.take(i, 0) for s in signals]

    def normalize(row):
        return row / (row * row).sum().sqrt().max(1 / body.lit(1 << 40)).E()

    query, key = normalize(query), normalize(key)
    prior = old * a.E()
    err = (value - (key.E() * prior).sum(-2)) * rate.sigmoid().E()
    new = active.E().E().choose(prior + key.E() * err.E(-2), old)
    result = active.E().choose((query.E() * new).sum(-2) * z.silu(), 0)
    ids = (body.range(ys.dim(1)).E() * 0 + body.range(ys.dim(2)) * 0 + i).E(0)
    ys = ys.op("scatter", ids, result.E(0), attr=[0, "add"])
    body.finish([new, ys, *signals, body.lit(1, "bool")])
    final, rows, *_ = b.op(
        "loop",
        q.dim(0),
        state,
        v * 0,
        q,
        k,
        v,
        decay,
        beta,
        gate,
        valid,
        attr=["std/gated_delta_visit", 2147483647],
        outputs=[*types.values(), "i64"],
    )
    return rows, final


def register(registry):
    def define(name, args, fn, composite=False):
        key = "std/" + name
        m = empty()
        b = Builder(m, {}, key, args, closed=True)
        out = fn(*([m, b] if composite else []), *b.args.values())
        values = out if isinstance(out, tuple) else [out]
        b.finish(values)
        helper = {k: v for k, v in b.fs.items() if k != key}
        entry = dict(
            version=1, digest=sha(canonical(b.f)).hex(), definition=b.f, outputs=[x.d for x in values]
        )
        if helper:
            entry["helpers"]=helper
            for name,body in helper.items():
                outputs=["f32","f32","bool"] if name=="std/fft_stage" else [d for _,d in body["in"][1:]]+["bool"]
                registry[name]=dict(version=1,digest=sha(canonical(body)).hex(),definition=body,outputs=outputs)
        registry[key] = entry

    define("keyed", dict(key="u32", counter="u32"), keyed)
    define("complex_mul", dict(x="f32", y="f32"), product)
    define("conjugate", dict(x="f32"), lambda x: stack([x.take(0), -x.take(1)], -1))
    define("fft", dict(x="f32", stages="i64", inverse="bool"), fft, True)
    args = dict(x="f32", w="f32", bias="f32", indices="i64")
    define("grouped_conv", args, grouped)
    define("transpose_conv", dict(**args, length="i64"), transpose)
    define(
        "gated_delta",
        dict(q="f32", k="f32", v="f32", decay="f32", beta="f32", gate="f32", valid="bool", state="f32"),
        gated,
        True,
    )
