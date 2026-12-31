"""Lower the conformance modules to portable functions. No framework or reference outputs."""

import math

import numpy as np

from .build import Builder, cat, stack
from .core import dtype


class Export(Builder):
    def __init__(self, m, items, key, inputs):
        super().__init__(m, items, key, {k: dtype(v) for k, v in inputs.items()})
        self.shapes = {k: v.shape for k, v in inputs.items()}

    def linear(self, stem, x):
        y = x @ self.w(stem + ".weight").T()
        bias = stem + ".bias"
        return y + self.w(bias) if bias in self.items else y

    def zeros(self, shape, d="f32"):
        # Zero extents cannot be storage rows.
        return self.lit(0, d).E().take(self.range(math.prod(shape)) * 0).R(*shape)

    def conv1(self, stem, frame):
        w = self.w(stem + ".weight").S(1)
        return ((frame * w).sum() + self.w(stem + ".bias")).silu()

    def rotary(self, x, pos):
        half = x.dim() // 2
        freq = ((-self.range(half).cast() / half.cast()) * math.log(1000)).exp()
        return self.std("rotary", x, pos.cast().E() * freq)

    def attention(self, q, k, v, mask):
        return self.std("attention", q, k, v, mask, 1 / q.dim().cast().sqrt())

    def adaptive_loop(self, tokens, threshold, limit, key=None, value=None, seen=None):
        batch, t = self.shapes["tokens"]
        if key is None:
            key = value = self.zeros([4, batch, 0, 8])
            seen = self.zeros([4, batch, 0], "bool")
        ys, counts = [], []
        table = self.w("embed.weight")
        for i in range(t):
            x = h = table.take(tokens.take(i), 0)
            count = self.zeros([batch], "i64")
            active = count.eq(0)
            ks, vs, ss = [], [], []
            for visit in range(4):
                active = active & (limit > visit)
                z = self.std(
                    "layer_norm", h + x * 0.2, self.w("norm.weight"), self.w("norm.bias"), self.lit(1e-5)
                )
                q, k, v = split(self.linear("qkv", z), 8, 8, 8)
                keys = cat([key.take(visit, 0), k.E(1)], 1)
                vals = cat([value.take(visit, 0), v.E(1)], 1)
                mask = cat([seen.take(visit, 0), count.E().eq(count.E())], 1)
                u = h + self.linear("out", self.attention(q.E(1), keys, vals, mask.E(1)).S(1))
                z = self.std("layer_norm", u, self.w("mlp.0.weight"), self.w("mlp.0.bias"), self.lit(1e-5))
                u = u + self.linear("mlp.3", self.std("gelu", self.linear("mlp.1", z)))
                h = active.E().choose(u, h)
                ks.append(active.E().choose(k, 0))
                vs.append(active.E().choose(v, 0))
                ss.append(active)
                count = count + active.cast("i64")
                active = active & (self.linear("halt", h).S().sigmoid() < threshold.take(i))
            key = cat([key, stack(ks).E(2)], 2)
            value = cat([value, stack(vs).E(2)], 2)
            seen = cat([seen, stack(ss).E(2)], 2)
            counts.append(count)
            ys.append(h @ table.T())
        return dict(logits=stack(ys, 1), iterations=stack(counts, 1), key=key, value=value, seen=seen)

    def gated_deltanet(self, x, lengths, tail=None, state=None):
        b, t, _ = self.shapes["x"]
        if tail is None:
            tail, state = self.zeros([b, 20, 2]), self.zeros([b, 2, 3, 4])
        ys = []
        for j in range(t):
            row = x.take(j, 1)
            active = lengths > j
            frame = cat([tail, self.linear("qkv", row).E()])
            tail = active.E().E().choose(frame.slice(1, 3), tail)
            q, k, v = split(self.conv1("conv", frame).R(b, 2, 10), 3, 3, 4)
            g, beta = split(self.linear("gates", row), 2, 2)
            q, k = q.norm(), k.norm()
            _, new = self.std("delta", q, k, v, state, 1 / (1 + g.exp()), beta.sigmoid())
            state = active.E().E().E().choose(new, state)
            read = (q.E() * state).sum(-2).R(b, 8)
            out = self.linear("out", read * self.linear("out_gate", row).silu())
            ys.append(active.E().choose(out, 0))
        return dict(y=stack(ys, 1), tail=tail, state=state)

    def window_hybrid(self, x, position, global_kv=None, local_kv=None):
        b, t, _ = self.shapes["x"]
        if global_kv is None:
            global_kv = local_kv = self.zeros([b, 2, 0, 4])
        pos = self.range(t) + position
        both = []
        for i, past in enumerate((global_kv, local_kv)):
            q = self.rotary(self.linear(f"q.{i}", x).R(b, t, 2, 4).T(1, 2), pos)
            k, v = split(self.linear(f"kv.{i}", x), 4, 4)
            kv = cat([past, stack([self.rotary(k, pos), v], 1)], 2)
            ids = self.range(kv.dim(2)) + position - past.dim(2)
            allowed = ids <= pos.E()
            if i:
                allowed = allowed & (ids > pos.E() - 3)
            out = self.attention(q, kv.take(0, 1).E(1), kv.take(1, 1).E(1), allowed)
            x = x + self.linear(f"proj.{i}", out.T(1, 2).R(b, t, 8))
            both.append(kv)
        n = both[1].dim(2)
        return dict(
            y=x, global_kv=both[0], local_kv=both[1].slice((n - 3).max(0), n, 2), position=position + t
        )

    def mla(self, x, latent=None, rope_keys=None):
        b, t, _ = self.shapes["x"]
        if latent is None:
            latent, rope_keys = self.zeros([b, 0, 4]), self.zeros([b, 0, 2])
        pos = self.range(t) + latent.dim(1)

        def low(stem, z):
            return self.std("rms", z, self.w(stem + "_norm.weight"), self.lit(2**-23))

        q, r = split(self.linear("q_up", low("q", self.linear("q_down", x))).R(b, t, 2, 6).T(1, 2), 4, 2)
        h, p = split(self.linear("kv_down", x), 4, 2)
        latent = cat([latent, low("kv", h)], 1)
        rope_keys = cat([rope_keys, self.rotary(p, pos)], 1)
        k, v = split(self.linear("kv_up", latent).R(b, -1, 2, 7).T(1, 2), 4, 3)
        q = cat([q, self.rotary(r, pos)])
        k = cat([k, stack([rope_keys, rope_keys], 1)])
        y = self.attention(q, k, v, self.range(latent.dim(1)) <= pos.E()).T(1, 2).R(b, t, 6)
        return dict(y=self.linear("out", y), latent=latent, rope_keys=rope_keys)

    def selective_ssm(self, x, tail=None, memory=None):
        b, t, _ = self.shapes["x"]
        if tail is None:
            tail, memory = self.zeros([b, 12, 2]), self.zeros([b, 2, 3, 3])
        ys = []
        for i in range(t):
            u, dt, z = split(self.linear("input", x.take(i, 1)), 12, 2, 4)
            frame = cat([tail, u.E()])
            tail = frame.slice(1, 3)
            u, B, C = split(self.conv1("conv", frame), 6, 3, 3)
            dt = (1 + dt.exp()).log()
            a = (-self.w("a_log").exp() * dt).exp()
            y, memory = self.std(
                "ssm",
                u.R(b, 2, 3),
                memory,
                a.E().E(),
                dt.E().E() * B.E(1).E(2),
                C.E(1).E(2),
                self.w("skip").E(),
            )
            ys.append(self.linear("out", (z.R(b, 2, 2).silu().mean().E() * y).R(b, 6)))
        return dict(y=stack(ys, 1), tail=tail, memory=memory)

    def rwkv_time_mix(self, x, previous=None, matrix=None):
        b, t, _ = self.shapes["x"]
        if previous is None:
            previous, matrix = self.zeros([b, 8]), self.zeros([b, 2, 3, 3])
        ys = []
        for j in range(t):
            token = x.take(j, 1)
            r, w, k, v, a, g = [
                self.linear(f"streams.{i}", token + self.w("mix").take(i, 0) * (previous - token)).R(
                    b, 2, 3
                )
                for i in range(6)
            ]
            previous = token
            d = k.norm()
            erase = (-d.E() * matrix).sum(-2)
            matrix = (
                (-(-w).exp()).exp().E() * matrix + (d * a.sigmoid()).E() * erase.E(-2) + k.E() * v.E(-2)
            )
            ys.append(self.linear("out", ((r.E() * matrix).sum(-2) * g.sigmoid()).R(b, 6)))
        return dict(y=stack(ys, 1), previous=previous, matrix=matrix)

    def grouped_moe(self, x, enabled):
        flat = x.R(-1, 8)
        scores = self.linear("route", flat).sigmoid()
        corrected = enabled.choose(scores + self.w("correction"), -1e30)
        groups = corrected.R(-1, 3, 2).largest().order().slice(0, 2)
        allowed = (groups.E().eq(self.range(6) // 2).cast("i64").sum(1) > 0) & enabled
        ids = allowed.choose(corrected, -1e30).order().slice(0, 2)
        weights = scores.along(ids)
        weights = 1.25 * weights / weights.sum().E()
        mixed = self.linear("shared", flat)
        counts = []
        for i in range(6):
            hit = ids.eq(i)
            a, b = split(self.linear(f"up.{i}", flat), 5, 5)
            out = self.linear(f"down.{i}", a.silu() * b)
            mixed = mixed + out * hit.choose(weights, 0).sum().E()
            counts.append(hit.cast("i64").sum().sum())
        return dict(
            y=mixed.R(*self.shapes["x"]),
            experts=ids.R(*self.shapes["x"][:-1], 2),
            weights=weights,
            counts=stack(counts),
        )

    def block_diffusion(self, tokens, prefix, block_size, quotas):
        b, n = self.shapes["tokens"]
        rounds = self.shapes["quotas"][0]
        order = self.range(n)
        snapshots, frontiers, filled = [tokens], [], []
        start, count = prefix, self.ix(0)
        # Advance the frontier only after all current lanes have committed.
        # A dense bounded schedule keeps completed rounds inert.
        for j in range(n):
            stop = (start + block_size).min(n)
            in_block = (order >= start) & (order < stop)
            allowed = ((order <= order.E()) | (in_block.E() & in_block)) & (order < stop)
            for k in range(rounds):
                active = tokens.eq(0) & in_block
                live = active.cast("i64").sum().sum() > 0
                h = self.w("emb.weight").take(tokens, 0) + self.w("pos.weight").take(order, 0)
                q, key, v = split(self.linear("qkv", h), 8, 8, 8)
                prob = self.linear("out", h + self.attention(q, key, v, allowed)).softmax()
                rank = active.choose(prob.largest(), -1).order()
                # Inverse permutation via equality, including stable ties.
                inverse = (rank.E().eq(order).cast("i64") * order.E()).sum(-2)
                reveal = active & (inverse < quotas.take(k, 0))
                tokens = reveal.choose(prob.argmax() + 1, tokens)
                snapshots.append(tokens)
                frontiers.append(stop)
                filled.append(reveal.cast("i64").sum())
                count = count + live.cast("i64")
                frontiers[-1] = live.choose(stop, -1)
            unfinished = (tokens.eq(0) & in_block).cast("i64").sum().sum() > 0
            start = unfinished.choose(n, stop)
        frontier = stack(frontiers)
        indices = (frontier >= 0).cast("i64").order().slice(0, count)
        return dict(
            tokens=tokens,
            snapshots=cat([snapshots[0].E(0), stack(snapshots[1:]).take(indices, 0)], 0),
            frontiers=frontier.take(indices, 0),
            filled=stack(filled).take(indices, 0),
        )

    def quantized_linear3(self, x):
        j = self.range(13)
        offsets = (self.range(5) * 40).E() + 3 * j
        codes = self.w("packed").op("bits", offsets, attr=[3, True])
        w = (codes - self.w("zero").take(j // 5)).cast() * self.w("scales").take(j // 5).cast()
        return dict(unpacked=codes.cast("i8"), dequantized=w, values=x.cast() @ w.T() + self.w("bias"))

    def lookup_memory(self, tokens, history=None):
        b, n = self.shapes["tokens"]
        if history is None:
            history = self.zeros([b, 2], "i64")
        t = self.w("remap").take(tokens, 0)
        ids = cat([history, t])
        p, q = ids.slice(0, n), ids.slice(1, n + 1)
        h = self.w("emb.weight").take(tokens, 0)
        ple = self.w("ple.weight").take(tokens, 0).R(b, n, 2, 3)
        hashed = [(3 * t + 5 * q) % 7, (3 * t + 2 * q + 5 * p) % 7]
        for i, k in enumerate(hashed):
            v = self.w("lookup").take(i, 0).take(k, 0)
            gate = (self.linear(f"gates.{i}", h).norm() * v.norm()).sum().sigmoid()
            h = h + self.linear(f"mix.{i}", cat([ple.take(i, 2), gate.E() * v]))
        return dict(y=h, history=ids.slice(n, n + 2), lookup_ids=stack(hashed))

    def hyper_connections(self, streams):
        b, n, *_ = self.shapes["streams"]
        pre, post, res = split(self.linear("route", streams.R(b, n, 18)), 3, 3, 9)
        z = res.R(b, n, 3, 3).exp()
        for _ in range(12):
            z = z / z.sum().E()
            z = z / z.sum(-2).E(-2)
        mixed = (pre.softmax().E() * streams).sum(-2)
        y = z @ streams + post.sigmoid().E() * self.linear("core", mixed).tanh().E(-2)
        return dict(streams=y, mixing=z)

    def convolution(self, pixels, size):
        b, _, h, w = self.shapes["pixels"]
        oh, ow = (h + 1) // 2, w + 1
        rows, cols = self.range(oh) * 2, self.range(ow)
        # Six depthwise filters, each with six taps at dilated coordinates.
        samples = [
            pixels.take((rows + i - 2).max(0).min(h - 1), 2).take((cols + 2 * j - 1).max(0).min(w - 1), 3)
            for i in range(3)
            for j in range(2)
        ]
        patch = stack(samples, -1).take(self.range(6) // 2, 1)
        y = (patch * self.w("dw.weight").R(1, 6, 1, 1, 6)).sum() + self.w("dw.bias").R(1, 6, 1, 1)
        grid = (y.T(1, 3) @ self.w("mix.weight").R(4, 6).T() + self.w("mix.bias")).silu().T(1, 3)
        # Ceil pooling drops windows whose start falls outside the input.
        ph, pw = (oh + 1) // 2, ow // 2
        yy, xx = self.range(ph) * 2, self.range(pw) * 2
        parts, counts = [], []
        for i in range(2):
            for j in range(3):
                valid = ((yy + i) < oh).E() & ((xx + j) < ow)
                parts.append(
                    valid.choose(grid.take((yy + i).min(oh - 1), 2).take((xx + j).min(ow - 1), 3), 0)
                )
                counts.append(valid.cast())
        z = stack(parts).sum(0) / stack(counts).sum(0)
        for axis, length in [(2, ph), (3, pw)]:
            extent = size.take(axis - 2)
            center = (self.range(extent).cast() + 0.5) * (length / extent.cast()) - 0.5
            center = center.max(0).min(length - 1)
            lo = (((2 * self.range(extent) + 1) * length - extent) // (extent * 2)).max(0)
            frac = center - lo.cast()
            if axis == 2:
                frac = frac.E()
            z = z.take(lo, axis) * (1 - frac) + z.take((lo + 1).min(length - 1), axis) * frac
        return dict(features=z, logits=self.linear("head", grid.mean().mean()))

    def speech_codec(self, entry, waveform=None, tail=None, codes=None, overlap=None):
        if entry == "flush":
            return dict(waveform=overlap, overlap=overlap * 0)
        book = self.w("codebook")
        b, n = self.shapes["waveform"] if entry == "encode" else self.shapes["codes"][:2]
        if entry == "encode":
            raw = cat([self.zeros([b, 2]) if tail is None else tail, waveform])
            count = (self.shapes.get("tail", (b, 2))[1] + n - 2) // 2
            if not count:
                return dict(codes=self.zeros([b, 0, 2], "i64"), tail=raw)
            residual = raw.take(2 * self.range(count).E() + self.range(4)) @ self.w("analysis.weight").R(
                4, 4
            ).T() + self.w("analysis.bias")
            ids = []
            for i in range(2):
                lut = book.take(i, 0)
                diff = residual.E(-2) - lut
                index = (-(diff * diff).sum()).argmax()
                ids.append(index)
                residual = residual - lut.take(index, 0)
            return dict(codes=stack(ids, -1), tail=raw.slice(count * 2, raw.dim()))
        if overlap is None:
            overlap = self.zeros([b, 2])
        if not n:
            return dict(waveform=overlap.slice(0, 0), overlap=overlap)
        latent = book.take(0, 0).take(codes.take(0), 0) + book.take(1, 0).take(codes.take(1), 0)
        frames = latent @ self.w("synthesis.weight").R(4, 4)
        a, b2 = split(frames, 2, 2)
        previous = cat([overlap.E(1), b2.slice(0, n - 1, 1)], 1)
        return dict(waveform=(a + previous).R(b, 2 * n), overlap=b2.take(n - 1, 1))

    def flow_action(
        self,
        entry,
        views=None,
        view_mask=None,
        tokens=None,
        proprio=None,
        actions=None,
        context=None,
        time=None,
        schedule=None,
        valid=None,
    ):
        if entry == "condition":
            v = (self.linear("vision", views) * view_mask.E().cast()).sum(1) / view_mask.cast().sum(1).max(
                1
            ).E()
            return dict(
                context=v + self.w("text.weight").take(tokens, 0).mean(1) + self.linear("state", proprio)
            )
        b, n, _ = self.shapes["actions"]
        cond = context.E(1).take(self.range(n) * 0, 1)

        def velocity(x, t):
            z = x.slice(0, 1) * 0 + t
            return self.linear(
                "vector_field.2", self.linear("vector_field.0", cat([x, cond, z, z * z])).silu()
            )

        if entry == "velocity":
            return dict(velocity=velocity(actions, time))
        trace = [actions]
        for j in range(self.shapes["schedule"][0] - 1):
            a, t = schedule.take(j), schedule.take(j + 1)
            actions = valid.E().choose(actions + (t - a) * velocity(actions, a), actions)
            trace.append(actions)
        return dict(
            action=valid.E().choose(actions * self.w("scale") + self.w("center"), 0), trace=stack(trace)
        )

    def decision_embedding(self, entry, tokens, valid=None, option_indices=None, enabled=None):
        x = self.w("text.weight").take(tokens, 0)
        q, k, v = split(self.linear("qkv", x), 8, 8, 8)
        mask = valid.E(1) if valid is not None else self.lit(1, "bool")
        h = x + self.attention(q, k, v, mask)
        if entry == "encode":
            vectors = valid.E().choose(self.linear("embed", h).norm(), 0)
            return dict(pooled=(vectors.sum(1) / valid.cast().sum(1).E()).norm(), vectors=vectors)
        indices = option_indices.E() + self.range(8) * 0
        scores = self.linear("head", h.along(indices, 1)).S()
        winner = enabled.choose(scores, -1e30).argmax()
        return dict(scores=scores, winner=winner, token_position=option_indices.along(winner.E()).S())

    def sparse_indexer(self, x, k_limit, key=None, value=None, index_key=None):
        b, n, _ = self.shapes["x"]
        if key is None:
            key, value, index_key = [self.zeros([b, 0, d]) for d in (4, 6, 3)]
        pos = self.range(n) + key.dim(1)
        key, value, index_key = [
            cat([p, self.linear(s, x)], 1) for p, s in zip((key, value, index_key), ("key", "value", "ik"))
        ]
        width = key.dim(1)
        scores = self.linear("iq", x) @ index_key.T()
        order = (self.range(width) <= pos.E()).choose(scores, -1e30).order()
        rank = self.range(k_limit)
        ids = order.take(rank.min(width - 1))
        valid = (rank <= pos.E()) & (ids >= 0)

        def gather(store, d):
            flat = ids + self.range(b).E().E() * width
            return store.R(-1, d).take(flat, 0)

        y = self.attention(self.linear("query", x).E(-2), gather(key, 4), gather(value, 6), valid.E(-2)).S(
            -2
        )
        return dict(y=y, indices=valid.choose(ids, -1), key=key, value=value, index_key=index_key)

    def multi_token_verify(self, entry, state=None, tokens=None, proposals=None):
        def gru(ids, h):
            x = self.w("emb.weight").take(ids, 0)
            ir, iz, ig = split(x @ self.w("cell.weight_ih").T() + self.w("cell.bias_ih"), 8, 8, 8)
            hr, hz, hg = split(h @ self.w("cell.weight_hh").T() + self.w("cell.bias_hh"), 8, 8, 8)
            gate = (iz + hz).sigmoid()
            return (1 - gate) * (ig + (ir + hr).sigmoid() * hg).tanh() + gate * h

        if entry == "prefill":
            b, n = self.shapes["tokens"]
            if state is None:
                state = self.zeros([b, 8])
            for j in range(n):
                state = gru(tokens.take(j), state)
            return dict(state=state, logits=self.linear("base", state))
        if entry == "draft":
            logits = stack([self.linear(f"drafters.{j}", state) for j in range(3)], 1)
            proposals = logits.argmax()
            for j in range(3):
                state = gru(proposals.take(j), state)
            return dict(logits=logits, proposals=proposals, tentative=state)
        b, n = self.shapes["proposals"]
        counts = self.zeros([b], "i64")
        running = counts.eq(0)
        committed = []
        for j in range(n):
            target = self.linear("base", state).argmax()
            committed.append(running.choose(target, -1))
            state = running.E().choose(gru(target, state), state)
            running = running & target.eq(proposals.take(j))
            counts = counts + running.cast("i64")
        return dict(
            state=state, accepted=counts, committed=stack(committed, 1), logits=self.linear("base", state)
        )

    def plane_rotated_linear(
        self, entry, weight_codes=None, activation_codes=None, x=None, max_block=None, activation_scale=None
    ):
        def planes(w, a):
            hi = (w + 2) // 4
            lo = w - 4 * hi
            return dict(high=hi, low=lo, accumulator=(4 * a) @ hi.T() + a @ lo.T())

        if entry == "planes":
            return planes(weight_codes, activation_codes)
        weight = self.w("weight")
        block = max_block.min(4)

        def transform(x, shape):
            h = np.ones((1, 1))
            y = x
            for d in (2, 4):
                h = np.block([[h, h], [h, -h]])
                z = (x.R(-1, d) @ self.constant(h / math.sqrt(d))).R(*shape)
                y = block.eq(d).choose(z, y)
            return y

        hx, hw = transform(x, self.shapes["x"]), transform(weight, (8, 12))
        scale = hw.max(-hw).largest().max(1e-8) / 29
        w = (hw / scale.E()).op("round").max(-34).min(29).cast("i64")
        a = (hx / activation_scale).op("round").max(-8159).min(8159).cast("i64")
        p = planes(w, a)
        return dict(
            **p,
            weight_codes=w,
            activation_codes=a,
            normalized_input=hx,
            quant_output=p["accumulator"].cast() * scale * activation_scale,
            baseline=x @ weight.T(),
            rotated=hx @ hw.T(),
            block=block,
        )

    def mesh_projection(self, entry, x=None, tensor=None):
        if entry == "forward":
            return dict(out=self.linear("second", self.linear("first", x).silu()))
        if entry == "stage0":
            w = self.w("first.weight")
            a, b = [x.slice(j, j + 4) @ w.slice(j, j + 4).T() for j in (0, 4)]
            y = (a.cast("f64") + b.cast("f64")).cast() + self.w("first.bias")
        else:
            z = tensor.silu()
            a, b = [
                z @ self.w("second.weight").slice(j, j + 5, 0).T() + self.w("second.bias").slice(j, j + 5)
                for j in (0, 5)
            ]
            y = cat([a, b])
        return dict(rank0=a, rank1=b, out=y)

    def multimodal_merge(
        self,
        entry,
        pixels=None,
        frames=None,
        tokens=None,
        picture=None,
        picture_slots=None,
        speech=None,
        speech_slots=None,
    ):
        if entry == "vision":
            b, c, h, w = self.shapes["pixels"]
            idx = self.range(h // 2).E() * 2 + self.range(2)
            jdx = self.range(w // 2).E() * 2 + self.range(2)
            patch = pixels.take(idx, 2).take(jdx, 4).T(1, 2).T(2, 4).T(3, 4).R(b, -1, 12)
            out = patch @ self.w("vision_patch.weight").R(8, 12).T() + self.w("vision_patch.bias")
            return dict(features=out, grid=stack([self.ix(h // 2), self.ix(w // 2)]))
        if entry == "audio":
            b, t, c = self.shapes["frames"]
            patch = frames.take(self.range((t - 1) // 2).E() * 2 + self.range(3), 1).T().R(b, -1, 6)
            return dict(
                features=patch @ self.w("audio_subsample.weight").R(8, 6).T()
                + self.w("audio_subsample.bias")
            )
        x = self.w("text.weight").take(tokens, 0)
        ids = self.range(self.shapes["tokens"][1])
        for values, slots in ((picture, picture_slots), (speech, speech_slots)):
            if values is not None:
                mask = slots.E().eq(ids).T()
                x = (mask.cast("i64").sum() > 0).E().choose(mask.cast() @ values, x)
        q, k, v = split(self.linear("qkv", x), 8, 8, 8)
        return dict(fused=x, logits=self.linear("out", x + self.attention(q, k, v, ids <= ids.E())))

    def lower(self, model, entry):
        method = getattr(self, model)
        ys = (
            method(**self.args)
            if entry == "forward" and model not in ("plane_rotated_linear", "mesh_projection")
            else method(entry, **self.args)
        )
        self.finish(ys.values())
        return ys


def split(x, *sizes):
    start = 0
    for n in sizes:
        yield x.slice(start, start + n)
        start += n
