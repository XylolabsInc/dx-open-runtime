"""The sole schedule representation. Record order is specified in SPEC §10."""

from collections import defaultdict, namedtuple
from heapq import heappop, heappush
from struct import Struct, pack

from .validate import WIDTH, check, exact, integer, require_budget

NONE = 0xFFFFFFFF
Slot = namedtuple("Slot", "space device domain offset length row")
Patch = namedtuple(
    "Patch", "image at dst width src shift source delta expected word relative", defaults=(8, 0)
)
Member = namedtuple("Member", "unit parent phases")
SLOT = Struct("<BHHQQ")
SITE = Struct("<IQ6BIqQ")
PHASE = Struct("<HIQ")
U = Struct("<I")


def encode(plan):
    exact(plan, "slots patches tables variants")
    data = bytearray()

    def u(v):
        check(type(v) is int, "integer")
        data.extend(U.pack(v))

    def name(s):
        u(len(s))
        data.extend(s.encode("ascii"))

    def many(items, write):
        u(len(items))
        for v in items:
            write(v)

    def slot(s):
        sp, d, g, off, n, row = Slot(*s)
        data.extend(SLOT.pack(sp, d, g, off, n))
        name(row)

    def site(s):
        p = Patch(*s)
        data.extend(
            SITE.pack(
                p.image,
                p.at,
                p.word,
                p.relative,
                p.dst,
                p.width,
                p.src,
                p.shift,
                p.source,
                p.delta,
                p.expected,
            )
        )

    def column(c):
        i, row, offset = c
        u(i)
        name(row)
        data.extend(pack("<Q", offset))

    def replacement(row):
        key, cols = row
        u(key)
        many(cols, column)

    def member(x):
        unit, parent, phases = x
        u(unit)
        u(parent)
        many(phases, lambda p: data.extend(PHASE.pack(*p)))

    def step(s):
        op, r, w, a, detail = s
        u(op)
        for group in (r, w, a):
            many(group, u)
        if op == 0:
            dev, table, members = detail
            u(dev)
            u(table)
            many(members, member)
        elif op == 1:
            check(detail is None, "copy payload")
        elif op == 2:
            name(detail)
        elif op == 3:
            u(detail[0])
            name(detail[1])
        else:
            raise ValueError("engine")

    def variant(pair):
        key,inputs,outputs,steps=pair
        u(key)
        many(inputs,u)
        many(outputs,u)
        many(steps, step)

    many(plan["slots"], slot)
    many(plan["patches"], site)
    many(plan["tables"], lambda t: many(t, replacement))
    many(plan["variants"], variant)
    return bytes(data)


def decode(data, idx, sig, program, credits=None):
    def charge(n):
        if credits is not None:
            credits[0] -= n
            require_budget(credits[0] >= 0, "implicit schedule references")

    pos = 0

    def read(fmt):
        nonlocal pos
        check(pos + fmt.size <= len(data), "truncated record")
        r = fmt.unpack_from(data, pos)
        pos += fmt.size
        return r

    def u():
        return read(U)[0]

    def count(minimum):
        n = u()
        check(n <= (len(data) - pos) // minimum, "list extent")
        return range(n)

    def name():
        nonlocal pos
        n = u()
        check(n <= 511 and n <= len(data) - pos, "name extent")
        pos += n
        return data[pos - n : pos].decode("ascii")

    def ids():
        v = [u() for _ in count(4)]
        check(len(v) == len(set(v)), "duplicate reference")
        return v

    slots = []
    devices = program["target"][2]
    for _ in count(SLOT.size + 4):
        sp, d, g, off, n = read(SLOT)
        row = name()
        check(
            sp <= 2
            and d < devices
            and (sp or d == g == 0)
            and 0 < n <= 2**40
            and off + n < 2**64,
            "slot interval",
        )
        check(not row or idx[row][4] == n, "initializer")
        slots.append(Slot(sp, d, g, off, n, row))

    def slot(i):
        check(i < len(slots), "unknown slot")
        return slots[i]

    args, ret = sig[program["fn"]]
    patches = []
    masks = defaultdict(int)
    sources = defaultdict(set)
    for _ in count(SITE.size):
        image, at, word, relative, dst, width, src, shift, source, delta, expected = read(SITE)
        a, b = slot(image), slot(source)
        check(
            a.space and b.space and a.device == b.device and a.row and idx[a.row][0] == "blob",
            "patch slots",
        )
        check(
            word in (1, 2, 4, 8)
            and relative <= 1
            and at % word == 0
            and at + word <= a.length
            and 1 <= width <= word * 8
            and dst + width <= word * 8
            and src + width <= 64
            and shift <= 63
            and expected < 1 << width,
            "patch extent",
        )
        # Aligned subwords never span two 8-byte units. Compare the physical bits.
        mask = ((1 << width) - 1) << (dst + 8 * (at % 8))
        group = (image, at // 8)
        check(not masks[group] & mask, "overlapping fields")
        masks[group] |= mask
        sources[image].add(source)
        patches.append(Patch(image, at, dst, width, src, shift, source, delta, expected, word, relative))
    tables = []
    columns = []
    for _ in count(4):
        rows = []
        for _ in count(8):
            key = u()
            check(not rows or key > rows[-1][0], "key order")
            cols = []
            for _ in count(16):
                i, row, offset = u(), name(), read(Struct("<Q"))[0]
                s = slot(i)
                target = idx[row]
                check(
                    s.row
                    and s.space
                    and idx[s.row][0] == target[0]
                    and offset % safe_width(target[0]) == 0
                    and offset + s.length <= target[4],
                    "table replacement",
                )
                cols.append((i, row, offset))
            column = [x[0] for x in cols]
            check(column and len(column) == len(set(column)), "binding columns")
            if not rows:
                columns.append(column)
            check(columns[-1] == column, "binding column order")
            rows.append((key, cols))
        check(rows, "empty binding table")
        tables.append(rows)
    images = set()
    variants = []
    for _ in count(16):
        key = u()
        check((not variants or variants[-1][0] < key), "opaque key order")
        inputs,outputs=ids(),ids()
        check(len(inputs)==len(args) and len(outputs)==len(ret)
              and all(not slot(i).row for i in inputs+outputs),"port binding")
        initial=dict(zip(inputs,args))
        final=dict(zip(outputs,ret))
        check(all(initial[i]==final[i] for i in initial.keys() & final.keys()),"in-place dtype")
        steps = []
        written = set()
        used = set(inputs + outputs)
        required = set()
        bound = set()
        launches = 0
        times = count(16)
        life={i:[0,0] for i in inputs}

        def touch(i,t):
            if i in life: life[i][1]=t
            else:life[i]=[t,t]
            return slot(i)

        for t in times:
            op = u()
            r, w, after = ids(), ids(), ids()
            check(all(j < t for j in after), "dependency")
            for i in r:
                s = touch(i, t)
                check(s.row or i in initial or i in written, "unready read")
            for i in w:
                s = touch(i, t)
                check(not s.row and (i not in initial or i in final) and i not in written, "nonfresh write")
                written.add(i)
            used.update(r + w)
            detail = None
            if op == 0:
                launches += 1
                dev, table = u(), u()
                check(
                    dev < devices and all(slots[i].space and slots[i].device == dev for i in r + w),
                    "launch device",
                )
                if table != NONE:
                    check(table < len(tables), "unknown table")
                    charge(len(columns[table]))
                    for i in columns[table]:
                        check(touch(i, t).device == dev, "binding device")
                        bound.add(i)
                members = []
                seen = set()
                for _ in count(12):
                    unit, parent = u(), u()
                    check(
                        unit != NONE and unit not in seen and (parent == NONE or parent in seen), "member"
                    )
                    seen.add(unit)
                    phases = []
                    tags = set()
                    for _ in count(PHASE.size):
                        tag, i, entry = read(PHASE)
                        s = touch(i, t)
                        check(
                            tag not in tags
                            and s.space
                            and s.device == dev
                            and s.row
                            and idx[s.row][0] == "blob"
                            and entry < s.length,
                            "phase",
                        )
                        tags.add(tag)
                        phases.append((tag, i, entry))
                        images.add(i)
                        used.add(i)
                        charge(len(sources.get(i, ())))
                        for k in sources.get(i, ()):
                            touch(k, t)
                            required.add(k)
                    check(phases, "empty phases")
                    members.append(Member(unit, parent, phases))
                check(members, "empty launch")
                detail = (dev, table, members)
            elif op == 1:
                check(len(r) == len(w) == 1 and slots[r[0]].length == slots[w[0]].length, "copy")
            elif op == 2:
                detail = name()
                fi, fo = sig[detail]
                check(
                    len(fi) == len(r) and len(fo) == len(w) and all(slots[i].space == 0 for i in r + w),
                    "host",
                )
            elif op == 3:
                mode, d = u(), name()
                detail = (mode, d)
                check(0 <= mode <= 3 and d in WIDTH and d != "bool" and len(r) == len(w) >= 2, "collective")
                n = slots[r[0]].length
                extent=collective_bytes(n,len(r),devices,mode)
                check(
                    n % WIDTH[d] == 0
                    and len({slots[i].device for i in r}) == len(r)
                    and all(
                        slots[x].space
                        and slots[y].space
                        and slots[x].device == slots[y].device
                        and slots[x].length == n
                        and slots[y].length == extent
                        for x, y in zip(r, w)
                    ),
                    "collective lanes",
                )
            else:
                check(False, "engine")
            steps.append((op, r, w, after, detail))
        check(launches and written.issuperset(outputs) and required <= used, "incomplete variant")
        for i in outputs:touch(i,len(times)-1)
        intervals(slots,life)
        variants.append((key,inputs,outputs,steps))
    check(
        pos == len(data)
        and variants
        and images.issuperset(sources)
        and all(images.isdisjoint(cols) for cols in columns),
        "unused patch or image binding",
    )
    return dict(
        slots=slots, patches=patches, tables=tables, variants=variants
    )


def collective_bytes(n,lanes,devices,mode):
    check(2<=lanes<=devices,"collective device count")
    out=n*(lanes if mode==3 else 1)
    check(out<2**64,"collective length")
    return out

def safe_width(d):
    return WIDTH.get(d, 1)


def intervals(slots, used):
    """Sweep by step. A Fenwick tree counts live starts and ends by byte position."""
    groups = defaultdict(list)
    for i,(first,last) in used.items():
        s = slots[i]
        groups[s[:3]].append((first,last, s.offset, s.offset + s.length))
    for spans in groups.values():
        if len(spans) < 2:
            continue
        order = {x: i + 1 for i, x in enumerate(sorted({x for s in spans for x in s[2:]}))}
        start = [0] * (len(order) + 1)
        end = start.copy()

        def add(tree, i, delta):
            while i < len(tree):
                tree[i] += delta
                i += i & -i

        def total(tree, i):
            n = 0
            while i:
                n += tree[i]
                i -= i & -i
            return n

        live = []
        for first, last, a, b in sorted(spans):
            while live and live[0][0] < first:
                _, x, y = heappop(live)
                add(start, x, -1)
                add(end, y, -1)
            x, y = order[a], order[b]
            check(total(start, y - 1) == total(end, x), "live overlap")
            heappush(live, (last, x, y))
            add(start, x, 1)
            add(end, y, 1)


def binding(plan, table, key):
    for k, cols in plan["tables"][table]:
        if key == k:
            return {i: (r, o) for i, r, o in cols}
    raise ValueError("binding key")


def relocate(plan, read, placed, variant=None, image_budget=None):
    images = None
    if variant is not None:
        variants = {key: steps for key, _, _, steps in plan["variants"]}
        check(variant in variants, "unknown variant")
        images = {
            image for engine, _, _, _, detail in variants[variant] if engine == 0
            for member in detail[2] for _, image, _ in member.phases
        }
    out = {}

    def placement(slot):
        value = placed.get(slot)
        check(integer(value, 0, 2**64 - 1), "missing or invalid placement")
        return value

    for p in plan["patches"]:
        if images is not None and p.image not in images:
            continue
        if p.image not in out:
            slot = plan["slots"][p.image]
            if image_budget is not None:
                require_budget(slot.length <= image_budget, "relocation images")
                image_budget -= slot.length
            out[p.image] = bytearray(read(slot.row))
        buf = out[p.image]
        w = int.from_bytes(buf[p.at : p.at + p.word], "little")
        mask = (1 << p.width) - 1
        check((w >> p.dst) & mask == p.expected, "patch template")
        dest = placement(p.source) + p.delta
        site = placement(p.image) + p.at
        check(0 <= dest < 2**64 and 0 <= site < 2**64, "placed offset")
        value = dest - site if p.relative else dest
        check(
            (not p.relative or -(2**63) <= value < 2**63) and value % (1 << p.shift) == 0,
            "patch alignment/range",
        )
        w = (w & ~(mask << p.dst)) | (((value >> p.src) & mask) << p.dst)
        buf[p.at : p.at + p.word] = w.to_bytes(p.word, "little")
    return {i: bytes(data) for i, data in out.items()}
