"""Definition source and local NumPy implementations. Generate registry.json with this file."""

import json
import math
from pathlib import Path

import numpy as np

from .build import Builder, cat, empty
from .validate import CORE, WIDTH
from .wire import canonical, sha

registry, implementations = {}, {}


def define(name, arguments, formula, fast):
    key = "std/" + name
    args = {
        k.rstrip("?!"): ("i64" if k.endswith("!") else "bool" if k.endswith("?") else "f32")
        for k in arguments.split()
    }
    b = Builder(empty(), {}, key, args, closed=True)
    out = formula(*b.args.values())
    multiple = isinstance(out, tuple)
    values = list(out) if multiple else [out]
    b.finish(values)
    h = sha(canonical(b.f)).hex()
    version = 2 if name in ("sigmoid", "silu", "swiglu") else 1
    registry[key] = dict(version=version, definition=b.f, digest=h, outputs=[v.d for v in values])
    implementations[key, version, h] = fast if multiple else lambda *xs: [fast(*xs)]


def soft(x):
    t = np.exp(x - x.max(-1, keepdims=True))
    return t / t.sum(-1, keepdims=True)


def attn(q, k, v, mask, scale):
    score = (q @ k.T()) * scale
    # Recover the maximum over visible scores without a -infinity literal.
    minimum = -(-score).largest().E()
    top = mask.choose(score, minimum).largest().E()
    weight = mask.choose((mask.choose(score, top) - top).exp(), 0)
    return (weight / weight.sum().E()) @ v


def attention(q, k, v, mask, scale):
    scores = (q @ k.swapaxes(-1, -2)) * scale
    return soft(np.where(mask, scores, -np.inf)) @ v


def rotary(x, angle):
    half = x.dim() // 2
    l, r = x.slice(0, half), x.slice(half, x.dim())
    c, s = angle.op("cos"), angle.op("sin")
    return cat([l * c - r * s, l * s + r * c])


def rotate(x, angle):
    l, r = np.split(x, 2, -1)
    c, s = np.cos(angle), np.sin(angle)
    return np.concatenate([l * c - r * s, l * s + r * c], -1)


def layer_norm(x, w, bias, eps):
    z = x - x.mean().E()
    return z / ((z * z).mean() + eps).sqrt().E() * w + bias


def layer(x, w, bias, eps):
    z = x - x.mean(-1, keepdims=True)
    return z / np.sqrt((z * z).mean(-1, keepdims=True) + eps) * w + bias


def conv(x, w, bias):
    # Channels last. Temporal depthwise cross-correlation, unit stride.
    t = x.b.range(x.dim(-2) - w.dim(0) + 1)
    frames = x.take(t.E() + x.b.range(w.dim(0)), -2)
    return (frames * w).sum(-2) + bias


def convolve(x, w, bias):
    frames = np.lib.stride_tricks.sliding_window_view(x, len(w), axis=-2)
    return np.einsum("...tck,kc->...tc", frames, w) + bias


def conv2d(x, w, bias, rows, cols):
    # NCHW. Each index table specifies a gather for every output coordinate.
    patches = x.take(rows, 2).take(cols, 4)
    return (patches.E(1) * w.E(2).E(4)).sum(-1).sum(-2).sum(2) + bias.E().E()


def convolve2d(x, w, bias, rows, cols):
    patches = np.take(np.take(x, rows, 2), cols, 4)
    return np.einsum("nchkwl,ockl->nohw", patches, w) + bias[:, None, None]


def delta(q, k, v, h, decay, beta):
    old = h * decay.E().E()
    error = (v - (k.E() * old).sum(-2)) * beta.E()
    new = old + k.E() * error.E(-2)
    return (q.E() * new).sum(-2), new


def gdn(q, k, v, h, decay, beta):
    old = h * decay[..., None, None]
    error = v - np.einsum("...k,...kv->...v", k, old)
    new = old + k[..., None] * (beta[..., None] * error)[..., None, :]
    return np.einsum("...k,...kv->...v", q, new), new


def ssm(x, h, a, b, c, d):
    new = a * h + x.E() * b
    return (new * c).sum() + d * x, new


def state_space(x, h, a, b, c, d):
    new = a * h + x[..., None] * b
    return np.einsum("...dn,...dn->...d", new, c) + d * x, new


def experts(x, ids, weights, matrices):
    chosen = matrices.take(ids, 0)
    return ((x.E(-2).E(-2) @ chosen).S(-2) * weights.E()).sum(-2)


def topk(x, k):
    indices = x.order().slice(0, k)
    return x.along(indices), indices


def top(x, k):
    if not 0 <= k.item() <= x.shape[-1]:
        raise ValueError("k")
    ids = np.argsort(x, descending=True, stable=True)[..., : k.item()]
    return np.take_along_axis(x, ids, -1), ids


define("matmul", "x y", lambda x, y: x @ y, np.matmul)
define("conv", "x w bias", conv, convolve)
define("conv2d", "x w bias rows! cols!", conv2d, convolve2d)
define("attention", "q k v mask? scale", attn, attention)
define("rotary", "x angle", rotary, rotate)
define(
    "rms",
    "x w eps",
    lambda x, w, e: x / ((x * x).mean() + e).sqrt().E() * w,
    lambda x, w, e: x / np.sqrt((x * x).mean(-1, keepdims=True) + e) * w,
)
define("layer_norm", "x w bias eps", layer_norm, layer)
define("softmax", "x", lambda x: x.softmax(), soft)


def logistic(x):
    t = np.exp(-np.abs(x))
    return np.where(x < 0, t, np.float32(1)) / (np.float32(1) + t)


define("silu", "x", lambda x: x.silu(), lambda x: x * logistic(x))
define("swiglu", "gate up", lambda g, u: g.silu() * u, lambda g, u: g * logistic(g) * u)
define("sigmoid", "x", lambda x: x.sigmoid(), logistic)
define(
    "gelu",
    "x",
    lambda x: x * (1 + (x / x.b.lit(2).sqrt()).op("erf")) / 2,
    lambda x: x * (1 + np.vectorize(math.erf, otypes=[np.float32])(x / np.sqrt(np.float32(2)))) / 2,
)
define("topk", "x k!", topk, top)
define("scan", "x", lambda x: x.op("prefix", attr=[0]), lambda x: np.cumsum(x, axis=0))
define(
    "mel",
    "real imag bank",
    lambda r, i, m: (r * r + i * i) @ m,
    lambda r, i, m: np.matmul(r * r + i * i, m),
)
define("delta", "q k v h decay beta", delta, gdn)
define("ssm", "x h a b c d", ssm, state_space)
define(
    "moe", "x ids! weights matrices", experts, lambda x, i, w, m: np.einsum("td,tkdO,tk->tO", x, m[i], w)
)


from .definitions import register

register(registry)


def document():
    return dict(
        version=[1, 0],
        core=CORE,
        dtypes=WIDTH,
        codes=["blob", *WIDTH],
        features={key: [1, "1.0"] for key in ("xyloq/core", "xyloq/dispatch", "xyloq/state-bounds")},
        library=registry,
        previous=json.loads(Path(__file__).with_name("previous.json").read_text()),
        namespaces=["xyloq", "std", "text", "data", "example", "mock", "app", "test", "research"],
        assets=["tokenizer", "template", "generation", "licence", "source"],
    )


if __name__ == "__main__":
    Path("registry.json").write_text(json.dumps(document(), indent=2) + "\n")


def accepts(name, xs):
    """Use the optimized kernel only for its checked shapes. Otherwise interpret."""
    from .core import bound

    key = name.split("/")[1]
    shapes = [x.shape for x in xs]
    s, *other = shapes

    def dot(a, b):
        if min(len(a), len(b)) < 2 or a[-1] != b[-2]:
            return None
        return bound(np.broadcast_shapes(a[:-2], b[:-2]) + (a[-2], b[-1]), 4)

    def indices(x, n):
        return np.all(x >= 0) and np.all(x < n)

    try:
        if key == "matmul":
            return dot(*shapes) is not None
        if key == "conv":
            w, bias = other
            return len(s) >= 2 and len(w) == 2 and 0 < w[0] <= s[-2] and s[-1] == w[1] and bias == w[1:]
        if key == "conv2d":
            (n, c, h, w), (o, c2, k, l), bias, (oh, kh), (ow, kw) = shapes
            if not (c == c2 and k == kh and l == kw and bias == (o,)):
                return False
            bound((n, c, oh, k, w), 4)
            bound((n, c, oh, k, ow, l), 4)
            bound((n, o, oh, ow), 4)
            return indices(xs[3], h) and indices(xs[4], w)
        if key == "attention":
            k, v, mask, scale = other
            p = dot(s, k[:-2] + (k[-1], k[-2]))
            return (
                scale == ()
                and p
                and np.broadcast_shapes(p, mask) == p
                and np.broadcast_to(xs[3], p).any(-1).all()
                and dot(p, v) is not None
            )
        if key == "rotary":
            target = s[:-1] + (s[-1] // 2,)
            return s[-1] % 2 == 0 and np.broadcast_shapes(target, other[0]) == target
        if key in ("rms", "layer_norm"):
            return s[-1] > 0 and other[-1] == () and all(v == s[-1:] for v in other[:-1])
        if key == "topk":
            return s and other[0] == () and 0 <= xs[1].item() <= s[-1]
        if key == "mel":
            return s == other[0] and dot(s, other[1]) is not None
        if key == "moe":
            (t, d), (t2, k), w, (e, d2, out) = shapes
            bound((t, k, d, out), 4)
            return t == t2 and d == d2 and w == (t, k) and indices(xs[1], e)
        if key == "ssm":
            h, a, b, c, d = other
            return h[:-1] == s and np.broadcast_shapes(a, b, c, h) == h and np.broadcast_shapes(s, d) == s
        if key == "delta":
            k, v, h, a, b = other
            return s == k and s[:-1] == v[:-1] == a == b and h == s + v[-1:]
        if key == "swiglu":
            return s == other[0]
        if key == "scan":
            return bool(s) and s[0] > 0
        if key == "softmax":
            return bool(s) and s[-1] > 0
        return key in ("sigmoid", "silu", "gelu")
    except (ValueError, IndexError):
        return False
