#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Fixtures for the Ling-3.0 host ops in `dx_llm::ling3` (KDA step, absorbed MLA, router).

The reference math follows the publisher's `modeling_bailing_moe_v3.py` (inclusionAI/Ling-3.0-tiny,
`bailing_hybrid`) layer by layer and runs in float64 on inputs rounded to float32; outputs are
rounded to float32. MLA here is the publisher's non-absorbed form (k_nope and v expanded from the
latent by kv_b_proj for every position), so the Rust absorbed cache is checked against it, both with
the host's own W_UK/W_UV and fed from a q_b with W_UK folded in (`mla.q_rows_fold`).

Small random shapes (default) write `runtime/crates/dx-llm/tests/data/ling3_host.golden`:

    python3 tools/ling3/host_fixtures.py

With `--ckpt DIR` the same records come from one checkpoint's real layer weights and shapes (KDA
layer 0, MLA layer 3, the router of layer 1; inputs are embedding rows through the layer norms).
Write them outside the repo and point the ignored Rust test at them:

    python3 tools/ling3/host_fixtures.py --ckpt /path/to/Ling-3.0-tiny --out /tmp/ling3_real.golden
    LING3_HOST_FIXTURES=/tmp/ling3_real.golden cargo test -p dx-llm --test ling3_host -- --ignored

Each line is `tag count hex...`, the hex words being float32 bit patterns (integers are stored as
exact float32 values).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "runtime/crates/dx-llm/tests/data/ling3_host.golden"
L2_EPS = 1e-6


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def l2n(x):
    return x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + L2_EPS)


def kda_ref(rows, conv, a_log, dt_bias, o_norm, heads, d, lb, eps):
    """rows [T, 5n + H] = q | k | v | f | g | b projections; conv [3n, K] (q, k, v channels).
    Returns (out [T, n], S [H, D, D], conv state [K-1, 3n])."""
    t, n, k = rows.shape[0], heads * d, conv.shape[1]
    x, f, g, b = rows[:, : 3 * n], rows[:, 3 * n : 4 * n], rows[:, 4 * n : 5 * n], rows[:, 5 * n :]
    full = torch.cat([x.new_zeros(k - 1, 3 * n), x])
    y = F.silu(sum(full[j : j + t] * conv[:, j] for j in range(k)))
    q, kk, v = (y[:, i * n : (i + 1) * n].view(t, heads, d) for i in range(3))
    qn, kn = l2n(q) * d**-0.5, l2n(kk)
    gl = lb * torch.sigmoid(a_log.exp().view(heads, 1) * (f.view(t, heads, d) + dt_bias.view(heads, d)))
    beta = torch.sigmoid(b)
    s = rows.new_zeros(heads, d, d)
    outs = []
    for i in range(t):
        s = s * gl[i].exp()[..., None]
        u = (kn[i][..., None] * s).sum(-2)
        s = s + (beta[i][:, None] * kn[i])[..., None] * (v[i] - u)[:, None, :]
        outs.append((qn[i][..., None] * s).sum(-2))
    o = torch.stack(outs)
    out = rms(o, o_norm, eps) * torch.sigmoid(g.view(t, heads, d))
    return out.reshape(t, n), s, full[-(k - 1) :]


def rope_cos_sin(t, dim, theta):
    """The publisher's default rotary tables, computed in float32 as its code does."""
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    fr = torch.arange(t).float()[:, None] * inv[None]
    emb = torch.cat([fr, fr], -1)
    return emb.cos().double(), emb.sin().double()


def rope_interleave(x, cos, sin):
    s = x.shape
    x = x.reshape(*s[:-1], s[-1] // 2, 2).transpose(-1, -2).reshape(s)
    h = s[-1] // 2
    return x * cos + torch.cat([-x[..., h:], x[..., :h]], -1) * sin


def mla_ref(a_rows, q_rows, q_a_norm, kv_a_norm, kv_b, sh, theta, eps):
    """a_rows [T, q_rank + kv_rank + rope + H] = q_a | kv_a | g; q_rows [T, H (nope + rope)] = q_b
    on rms(q_a). Non-absorbed attention. Returns (out [T, H v], q_b input [T, q_rank], c, k_rope)."""
    heads, qr, r, nope, rope, vd = sh
    t, qk = a_rows.shape[0], nope + rope
    q_in = rms(a_rows[:, :qr], q_a_norm, eps)
    ckv = a_rows[:, qr : qr + r + rope]
    gate = torch.sigmoid(a_rows[:, qr + r + rope :])
    q = q_rows.view(t, heads, qk).transpose(0, 1)
    c = rms(ckv[:, :r], kv_a_norm, eps)
    cos, sin = rope_cos_sin(t, rope, theta)
    q_rot = rope_interleave(q[..., nope:], cos, sin)
    kr = rope_interleave(ckv[:, r:], cos, sin)
    kv = (c @ kv_b.T).view(t, heads, nope + vd).transpose(0, 1)
    key = torch.cat([kv[..., :nope], kr[None].expand(heads, t, rope)], -1)
    att = (torch.cat([q[..., :nope], q_rot], -1) @ key.transpose(-1, -2)) * qk**-0.5
    mask = torch.ones(t, t, dtype=torch.bool).tril()
    att = att.masked_fill(~mask, float("-inf")).softmax(-1)
    o = (att @ kv[..., nope:]).transpose(0, 1) * gate[..., None]
    return o.reshape(t, heads * vd), q_in, c, kr


def route_ref(logits, bias, groups, keep, top_k, scale, grouped=True):
    s = torch.sigmoid(logits)
    key = s + bias
    n, e = key.shape
    if grouped:
        gs = key.view(n, groups, -1).topk(2, dim=-1)[0].sum(-1)
        gi = gs.topk(keep, dim=-1, sorted=False)[1]
        gm = torch.zeros_like(gs).scatter_(1, gi, 1.0).bool()
        key = key.masked_fill(~gm[:, :, None].expand(n, groups, e // groups).reshape(n, -1), float("-inf"))
    ids = key.topk(top_k, dim=-1)[1]
    w = s.gather(1, ids)
    return ids, w / (w.sum(-1, keepdim=True) + 1e-20) * scale


def route_margin(logits, bias, groups, keep, top_k):
    """The smallest gap at the router's two decisions (the kept groups' cut and the experts' cut)."""
    key = torch.sigmoid(logits) + bias
    n, e = key.shape
    score = key.view(n, groups, -1).topk(2, dim=-1)[0].sum(-1)
    gs = score.sort(-1, descending=True)[0]
    gm = torch.zeros(n, groups, dtype=torch.bool).scatter_(1, score.topk(keep, dim=-1)[1], True)
    kept = key.masked_fill(~gm[:, :, None].expand(n, groups, e // groups).reshape(n, -1), float("-inf"))
    ks = kept.sort(-1, descending=True)[0]
    return torch.minimum(gs[:, keep - 1] - gs[:, keep], ks[:, top_k - 1] - ks[:, top_k])


class Out:
    def __init__(self):
        self.lines = []

    def put(self, tag, x):
        a = torch.as_tensor(x).detach().to(torch.float32).contiguous().numpy().reshape(-1)
        words = " ".join(f"{w:08x}" for w in a.view(np.uint32))
        self.lines.append(f"{tag} {a.size} {words}")

    def write(self, path):
        Path(path).write_text("\n".join(self.lines) + "\n")


def f32(x):
    """Round to float32 and back, so the Rust inputs are exact."""
    return x.to(torch.float32).double()


def kda_case(out, rows, conv, a_log, dt_bias, o_norm, heads, d, lb, eps):
    o, s, cs = kda_ref(rows, conv, a_log, dt_bias, o_norm, heads, d, lb, eps)
    out.put("kda.shape", [heads, d, conv.shape[1], lb, eps])
    for tag, v in [("rows", rows), ("conv", conv), ("a_log", a_log), ("dt_bias", dt_bias), ("o_norm", o_norm)]:
        out.put(f"kda.{tag}", v)
    out.put("kda.out", o)
    out.put("kda.state", s)
    out.put("kda.conv_state", cs)


def fold_q_b(q_b, kv_b, sh):
    """W_UK folded into q_b: per head W_UK_h^T q_b_nope_h (kv_rank rows), then q_b_rope_h."""
    heads, qr, r, nope, rope, vd = sh
    qb = q_b.view(heads, nope + rope, qr)
    uk = kv_b.view(heads, nope + vd, r)[:, :nope]
    return torch.cat([uk.transpose(1, 2) @ qb[:, :nope], qb[:, nope:]], 1).reshape(heads * (r + rope), qr)


def mla_case(out, a_rows, q_b, q_a_norm, kv_a_norm, kv_b, sh, theta, eps):
    """q_b's output in both layouts comes from rms(q_a) in float64, rounded to float32."""
    q_in = rms(a_rows[:, : sh[1]], q_a_norm, eps)
    q_rows, q_rows_fold = f32(q_in @ q_b.T), f32(q_in @ fold_q_b(q_b, kv_b, sh).T)
    o, q_in, c, kr = mla_ref(a_rows, q_rows, q_a_norm, kv_a_norm, kv_b, sh, theta, eps)
    out.put("mla.shape", [*sh, theta, eps])
    for tag, v in [("a_rows", a_rows), ("q_rows", q_rows), ("q_a_norm", q_a_norm), ("kv_a_norm", kv_a_norm)]:
        out.put(f"mla.{tag}", v)
    # The same attention fed from the W_UK-folded q_b (its rounding differs from q_rows).
    out.put("mla.q_rows_fold", q_rows_fold)
    out.put("mla.kv_b", kv_b)
    out.put("mla.q_input", q_in)
    out.put("mla.out", o)
    out.put("mla.latents", c)
    out.put("mla.rope_keys", kr)


def route_case(out, logits, bias, groups, keep, top_k, scale, need_change=True):
    ids, w = route_ref(logits, bias, groups, keep, top_k, scale)
    ids32, _ = route_ref(logits.float(), bias.float(), groups, keep, top_k, scale)
    plain, _ = route_ref(logits, bias, groups, keep, top_k, scale, grouped=False)
    assert torch.equal(ids, ids32), "float32 and float64 picks differ"
    margin = route_margin(logits, bias, groups, keep, top_k).min().item()
    changed = int((ids.sort(-1)[0] != plain.sort(-1)[0]).any(-1).sum())
    assert changed > 0 or not need_change, "the group limit never changes a pick"
    out.put("route.shape", [logits.shape[1], top_k, groups, keep, scale])
    out.put("route.logits", logits)
    out.put("route.bias", bias)
    out.put("route.ids", ids)
    out.put("route.weights", w)
    out.put("route.plain_ids", plain)
    return margin, changed


def synthetic(path):
    g = torch.Generator().manual_seed(20261221)

    def rnd(*s, std=1.0, mean=0.0):
        return f32(torch.randn(*s, generator=g, dtype=torch.float64) * std + mean)

    out = Out()
    heads, d, k, t = 3, 16, 4, 11
    n = heads * d
    rows = torch.cat([rnd(t, 3 * n), rnd(t, n, std=2.0), rnd(t, n), rnd(t, heads)], 1)
    conv, a_log, dt_bias = rnd(3 * n, k, std=0.5), rnd(heads, std=0.7), rnd(n, std=0.5)
    o_norm = rnd(d, std=0.1, mean=1.0)
    kda_case(out, rows, conv, a_log, dt_bias, o_norm, heads, d, -5.0, 1e-6)

    sh = (heads, qr, r, nope, rope, vd) = (4, 12, 24, 8, 6, 10)
    t = 9
    a_rows = rnd(t, qr + r + rope + heads)
    q_b = rnd(heads * (nope + rope), qr, std=0.4)
    q_a_norm = rnd(qr, std=0.1, mean=1.0)
    # theta 10 turns the RoPE angles fast enough to matter over 9 positions.
    kv_a_norm, kv_b = rnd(r, std=0.1, mean=1.0), rnd(heads * (nope + vd), r, std=0.4)
    mla_case(out, a_rows, q_b, q_a_norm, kv_a_norm, kv_b, sh, 10.0, 1e-6)

    groups, keep, top_k, experts = 8, 4, 8, 128
    logits = rnd(16, experts, std=2.0)
    bias = rnd(experts, std=0.05)
    margin, changed = route_case(out, logits, bias, groups, keep, top_k, 2.5)
    out.write(path)
    print(f"{path}: {len(out.lines)} records; router margin {margin:.2e}, group limit changed {changed}/16 picks")


class Ckpt:
    def __init__(self, root):
        from safetensors import safe_open

        self.root = Path(root)
        self.map = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.open = lambda f: safe_open(str(self.root / f), "pt")

    def get(self, name):
        with self.open(self.map[name]) as f:
            return f.get_tensor(name).double()


def real(root, path):
    cfg = json.loads((Path(root) / "config.json").read_text())
    ck = Ckpt(root)
    eps, heads = cfg["rms_norm_eps"], cfg["num_attention_heads"]
    torch.manual_seed(0)
    emb = ck.get("model.word_embeddings.weight")
    tok = torch.randint(0, emb.shape[0], (12,))
    h = emb[tok]
    out = Out()

    p = "model.layers.0."
    x = rms(h, ck.get(p + "input_layernorm.weight"), eps)
    a = p + "attention."
    w = lambda name: ck.get(a + name + ".weight")
    rows = f32(torch.cat([x @ w(m).T for m in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "b_proj")], 1))
    conv = torch.cat([w(m)[:, 0, :] for m in ("q_conv1d", "k_conv1d", "v_conv1d")])
    gates = f32(ck.get(a + "A_log")), f32(ck.get(a + "dt_bias")), f32(w("o_norm"))
    kda_case(out, rows, f32(conv), *gates, heads, cfg["head_dim"], cfg["kda_lower_bound"], eps)

    p = "model.layers.3."
    x = rms(h, ck.get(p + "input_layernorm.weight"), eps)
    a = p + "attention."
    w = lambda name: ck.get(a + name + ".weight")
    dims = ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    sh = (heads, *(cfg[k] for k in dims))
    a_rows = f32(torch.cat([x @ w("q_a_proj").T, x @ w("kv_a_proj_with_mqa").T, x @ w("g_proj").T], 1))
    q_a_norm = f32(w("q_a_layernorm"))
    kv_a_norm, kv_b = f32(w("kv_a_layernorm")), f32(w("kv_b_proj"))
    mla_case(out, a_rows, w("q_b_proj"), q_a_norm, kv_a_norm, kv_b, sh, float(cfg["rope_theta"]), eps)

    p = "model.layers.1."
    x = rms(h, ck.get(p + "post_attention_layernorm.weight"), eps)
    logits = f32(x @ ck.get(p + "mlp.gate.weight").T)
    bias = f32(ck.get(p + "mlp.gate.expert_bias"))
    route = (cfg["n_group"], cfg["topk_group"], cfg["num_experts_per_tok"], cfg["routed_scaling_factor"])
    margin, changed = route_case(out, logits, bias, *route, need_change=False)
    out.write(path)
    print(f"{path}: {len(out.lines)} records; router margin {margin:.2e}, "
          f"group limit changed {changed}/{len(tok)} picks")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", help="a Ling-3.0 checkpoint folder: write real-weight records instead")
    ap.add_argument("--out", default=None, help=f"output file (default {DEFAULT_OUT} without --ckpt)")
    args = ap.parse_args()
    if args.ckpt:
        if not args.out:
            ap.error("--ckpt needs --out")
        real(args.ckpt, args.out)
    else:
        synthetic(args.out or DEFAULT_OUT)


if __name__ == "__main__":
    main()
