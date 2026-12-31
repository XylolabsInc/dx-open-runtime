"""Wire, directory and checked block reads. No graph execution here."""

import hashlib
import json
import os
import re
import stat
import struct
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .validate import (
    WIDTH,
    Limit,
    Malformed,
    Policy,
    Unsupported,
    check,
    exact,
    features,
    integer,
    manifest,
    require_budget,
    row_id,
    size,
)

HEADER = struct.Struct("<8sHHBBHQQHHI")
DEFAULT_BUDGET = 512 << 20
ROW = struct.Struct("<QBBH8IQQI")
MAGIC, ROOT, SIGN = b"XYLOQ\r\n\x1a", b"XyloQ/root/1\0", b"XyloQ/sign/1\0"
BLOCK = 1 << 20
CODES = ["blob", *WIDTH]


def sha(data):
    return hashlib.sha256(data).digest()


def align(n):
    return (n + 4095) & -4096


def canonical(o):
    return json.dumps(
        o, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode()


def parse(data, strict=True, budget=DEFAULT_BUDGET):
    def walk(x, depth=0):
        if type(x) in (dict, list):
            check(depth < 48, "depth")
            if type(x) is dict:
                check(all(re.fullmatch("[ -~]{1,511}", k) for k in x), "key")
            for v in x.values() if type(x) is dict else x:
                walk(v, depth + 1)
        elif type(x) is str:
            check(not re.search(r"[\x00-\x1f\ud800-\udfff]", x), "string")
        else:
            check(
                x is None
                or type(x) is bool
                or (integer(x, 1 - 2**53, 2**53 - 1) if strict else integer(x, -(2**63), 2**64 - 1)),
                "number",
            )

    def pairs(xs):
        d = dict(xs)
        check(len(xs) == len(d), "duplicate")
        return d

    require_budget(
        len(data) <= budget and data.count(b",") + data.count(b":") <= budget // 32, "JSON budget"
    )

    def small(s):
        check(s != "-0" and len(s.lstrip("-")) <= (16 if strict else 20), "integer spelling")
        return int(s)

    try:
        obj = json.loads(data.decode(), object_pairs_hook=pairs, parse_int=small)
        walk(obj)
        check(not strict or canonical(obj) == data, "noncanonical")
        return obj
    except RecursionError:
        raise Malformed("depth") from None


def open_directory(path):
    path = Path(path)
    flags = os.O_RDONLY | os.O_DIRECTORY
    current = os.open("/" if path.is_absolute() else ".", flags)
    try:
        for part in path.parts[int(path.is_absolute()):]:
            child = os.open(part, flags, dir_fd=current)
            os.close(current)
            current = child
        return current
    except BaseException:
        os.close(current)
        raise


def regular_at(directory, name):
    if not stat.S_ISREG(os.stat(name, dir_fd=directory).st_mode):
        raise Policy("expected regular file")
    fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK, dir_fd=directory)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise Policy("expected regular file")
    return os.fdopen(fd, "rb")


def regular(path):
    path = Path(path)
    current = open_directory(path.parent)
    try:
        return regular_at(current, path.name)
    finally:
        os.close(current)


def descriptor(value):
    if isinstance(value, bytes):
        return "blob", (), value
    from ._arrays import dtype, to_bytes

    return dtype(value), value.shape, to_bytes(value)


def validate_values(d, data):
    if d == "bool":
        check(max(data, default=0) <= 1, "bool")
        return
    spec = {"f16": (2, 10, 5), "bf16": (2, 7, 8), "f32": (4, 23, 8), "f64": (8, 52, 11)}
    if d not in spec:
        return
    width, shift, exponent = spec[d]
    bits = int.from_bytes(data, "little")
    two = bits & (bits >> 1)
    four = two & (two >> 2)
    if exponent == 5:
        full = four & (bits >> 4)
    else:
        full = four & (four >> 4)
        if exponent == 11:
            full &= (two >> 8) & (bits >> 10)
    lanes = int.from_bytes((1 << shift).to_bytes(width, "little") * (len(data) // width), "little")
    check(not full & lanes, "nonfinite float")


def directory(items, parts):
    rows, names, hashes, payloads = bytearray(), bytearray(), bytearray(), {}
    for key, value in sorted(items.items()):
        d, shape, raw = descriptor(value)
        p = parts.get(key, 0)
        dest = payloads.setdefault(p, bytearray())
        check(row_id(key) and len(shape) <= 8 and raw, "row")
        rows += ROW.pack(
            len(names),
            CODES.index(d),
            len(shape),
            p,
            *shape,
            *([0] * (8 - len(shape))),
            len(dest),
            len(raw),
            len(hashes) // 32,
        )
        names += key.encode()
        padded = raw + bytes(align(len(raw)) - len(raw))
        dest += padded
        for at in range(0, len(padded), BLOCK):
            hashes += sha(padded[at : at + BLOCK])
    index = bytes(rows + names + hashes)
    return (
        [len(items), len(hashes) // 32, max(payloads, default=0), sha(index).hex(), len(names)],
        index,
        payloads,
    )


def envelope(m, index, inline, signer=None, raw=None, minor=0):
    j = canonical(m) if raw is None else raw
    k = sha(signer.public_key().public_bytes_raw()) if signer else b""
    siglen = 64 if signer else 0
    body = HEADER.size + 32 + len(k) + siglen + len(j) + len(index)
    area = align(body)
    h = HEADER.pack(
        MAGIC, 1, minor, 1, int(signer is not None), 0, len(j), area + inline, 32, len(k), siglen
    )
    r = sha(ROOT + h + k + j)
    s = signer.sign(SIGN + r) if signer else b""
    return h + r + k + s + j + index + bytes(area - body)


def index_info(m):
    exact(m, "requires optional index graph assets programs extra")
    n, l, p, digest, names = m["index"]
    check(
        integer(n, 0, 2**32 - 1)
        and integer(l, n, 2**32 - 1)
        and integer(p, 0, min(n, 65535))
        and integer(names, n, 511 * n),
        "index counts",
    )
    return n, l, p, digest, names


class Index:
    """Keep a compact byte table. Binary search needs no per-row objects."""

    def __init__(self, m, data, cache_budget=0):
        self.n, l, p, digest, self.name_bytes = index_info(m)
        self.hash_base = self.n * 64 + self.name_bytes
        check(len(data) == self.hash_base + l * 32 and sha(data).hex() == digest, "index hash")
        self.data = data
        self.lookup = {} if m["programs"] and self.n * 192 + self.name_bytes <= cache_budget else None
        self.lengths = [0] * (p + 1)
        parts = [hashlib.sha256() for _ in self.lengths]
        subject = hashlib.sha256(canonical(m["graph"]))
        last, cursor = b"", 0
        for j in range(self.n):
            i = j * 64
            off, typ, rank, part, *tail = ROW.unpack_from(data, i)
            length = tail[9]
            key = self.name(j, off)
            label = key.decode()
            check(key > last and row_id(label), "row order/id")
            if self.lookup is not None:
                self.lookup[label] = i
            last = key
            check(typ < len(CODES) and rank <= 8 and not any(tail[rank:8]), "row type")
            dims = tail[:rank]
            check(not rank or (typ and min(dims) > 0 and max(dims) < 2**31), "row dimensions")
            check(0 < length <= 2**40 and (not typ or size(CODES[typ], dims) == length), "row size")
            check(part <= p and tail[8] == self.lengths[part] and cursor == tail[10], "row offset")
            self.lengths[part] += align(length)
            check(self.lengths[part] < 2**64, "payload extent")
            start = cursor
            cursor += (length + BLOCK - 1) // BLOCK
            check(cursor <= l, "hash cursor")
            if part or typ:
                hashes = data[self.hash_base + start * 32 : self.hash_base + cursor * 32]
                prefix = len(key).to_bytes(2, "little") + key
                if part:
                    parts[part].update(prefix + data[i + 8 : i + 10] + data[i + 12 : i + 60] + hashes)
                if typ:
                    subject.update(
                        prefix
                        + data[i + 8 : i + 10]
                        + data[i + 12 : i + 44]
                        + data[i + 52 : i + 60]
                        + hashes
                    )
        check(all(self.lengths[1:]) and cursor == l, "parts or blocks")
        self.parts = [p.hexdigest() + ".xqp" for p in parts]
        self.subject = subject.hexdigest()

    def program_subject(self, graph, key):
        """Hash the named transitive function closure and its captured tensor descriptors."""
        functions={}
        versions={}
        names=set()
        pending=[key]
        while pending:
            k=pending.pop()
            if k in functions:continue
            f=functions[k]=graph["functions"][k]
            if k in graph["sets"]:versions[k]=graph["sets"][k]
            names.update(v[1:] for v in f["out"] if v.startswith("$"))
            for _,op,refs,attr in f["body"]:
                names.update(v[1:] for v in refs if v.startswith("$"))
                if "/" in op:pending.append(op)
                elif op=="if":pending.extend(attr)
                elif op in ("call","loop"):pending.append(attr[0])
        digest=hashlib.sha256(canonical([key,functions,versions]))
        for name in sorted(names):
            d,shape,_,_,length,first=self[name]
            check(d!="blob","captured blob")
            head=struct.pack("<H",len(name))+name.encode()
            desc=struct.pack("<BB8IQ",CODES.index(d),len(shape),*shape,*([0]*(8-len(shape))),length)
            start=self.hash_base+first*32
            digest.update(head+desc)
            digest.update(self.data[start:start+32*((length+BLOCK-1)//BLOCK)])
        return digest.hexdigest()

    def name(self, j, off=None):
        i = j * 64
        if off is None:
            off = struct.unpack_from("<Q", self.data, i)[0]
        end = self.name_bytes if j + 1 == self.n else struct.unpack_from("<Q", self.data, i + 64)[0]
        check((j or not off) and off < end <= self.name_bytes and end - off <= 511, "name range")
        a = 64 * self.n
        return self.data[a + off : a + end]

    def keys(self):
        for j in range(self.n):
            yield self.name(j).decode()

    def __getitem__(self, name):
        if self.lookup is not None:
            off = self.lookup.get(name)
            if off is None:
                raise Malformed("missing row " + str(name))
            r = ROW.unpack_from(self.data, off)
            return (CODES[r[1]], r[4 : 4 + r[2]], r[3], *r[12:])
        check(row_id(name), "bad row id")
        want = name.encode()
        lo, hi = 0, self.n
        while lo < hi:
            mid = (lo + hi) // 2
            key = self.name(mid)
            if key == want:
                r = ROW.unpack_from(self.data, mid * 64)
                return (CODES[r[1]], r[4 : 4 + r[2]], r[3], *r[12:])
            if key < want:
                lo = mid + 1
            else:
                hi = mid
        raise Malformed("missing row " + name)


def bind_subject(m, items, parts=None, fn=None):
    desc, data, _ = directory(items, parts or {})
    idx = Index(dict(m, index=desc), data)
    return idx.subject if fn is None else idx.program_subject(m["graph"], fn)


@dataclass(frozen=True)
class TrustPolicy:
    require_signature: bool = False
    expected_root: bytes | None = None
    public_keys: tuple[bytes, ...] = ()

    def verify(self, root, key_id, signature, legacy=None):
        if self.expected_root is not None and root != self.expected_root:
            raise Policy("unexpected root")
        if not key_id:
            if self.require_signature:
                raise Policy("unsigned")
            return
        raw = next((key for key in self.public_keys if len(key) == 32 and sha(key) == key_id), None)
        public = (legacy or {}).get(key_id.hex())
        if raw is None and (public is None or sha(public.public_bytes_raw()) != key_id):
            raise Policy("untrusted signature")
        try:
            from cryptography.exceptions import InvalidSignature
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
            from nacl.bindings import crypto_core_ed25519_is_valid_point
        except ImportError:
            raise Unsupported("Ed25519 needs the signatures extra") from None
        if raw is not None:
            public = Ed25519PublicKey.from_public_bytes(raw)
        if not all(crypto_core_ed25519_is_valid_point(point)
                   for point in (public.public_bytes_raw(), signature[:32])):
            raise Policy("signature point")
        try:
            public.verify(signature, SIGN + root)
        except InvalidSignature:
            raise Policy("signature") from None


@dataclass(frozen=True)
class Row:
    name: str
    dtype: str
    shape: tuple[int, ...]
    part: int
    offset: int
    length: int


class File:
    """An opened model. Close it after all concurrent readers have finished."""

    def __init__(self, path, trust=None, signed_only=False, budget=DEFAULT_BUDGET, dispatch_budget=None,
                 *, policy=None):
        import time

        t = time.perf_counter_ns()
        self.path = Path(path)
        self.budget = budget
        self._directory = None
        self._source = None
        try:
            self._directory = open_directory(self.path.parent)
            self._source = regular_at(self._directory, self.path.name)
            f = self._source
            total = os.fstat(f.fileno()).st_size
            self.file_bytes = total
            h = f.read(HEADER.size)
            check(len(h) >= len(MAGIC), "short magic")
            check(h[:8] == MAGIC, "magic")
            check(len(h) >= 10, "short major version")
            major = int.from_bytes(h[8:10], "little")
            if major != 1:
                raise Unsupported(f"major version {major}")
            check(len(h) >= 13, "short hash algorithm")
            if h[12] != 1:
                raise Unsupported(f"hash algorithm {h[12]}")
            if len(h) >= 14 and h[13] not in (0, 1):
                raise Unsupported(f"signature algorithm {h[13]}")
            check(len(h) == HEADER.size, "short header")
            _, _, self.minor, _, sigalg, flags, n, length, dl, kl, sl = HEADER.unpack(h)
            check(flags == 0, "flags")
            self.signed = bool(sigalg)
            check((dl, kl, sl) == ((32, 32, 64) if sigalg else (32, 0, 0)), "algorithm lengths")
            self.header = HEADER.size + dl + kl + sl
            check(n > 0 and length == total and self.header + n <= total, "length")
            require_budget(n <= budget, "manifest budget")
            root, k, s = f.read(dl), f.read(kl), f.read(sl)
            self.signer = k.hex() if self.signed else None
            j = f.read(n)
            hasher = hashlib.sha256(ROOT + h + k)
            hasher.update(j)
            check(len(j) == n and len(root) == dl and len(k) == kl and len(s) == sl
                  and hasher.digest() == root, "root")
            self.root = root.hex()
            (policy or TrustPolicy(require_signature=signed_only)).verify(root, k, s, trust)
            self.m = parse(j, budget=budget)
            del j
            features(self.m)
            exact(self.m, "requires optional index graph assets programs extra")
            check(type(self.m["extra"]) is dict, "extra")
            rows, hashes, _, _, names = index_info(self.m)
            span = 64 * rows + names + dl * hashes
            self.base = align(self.header + n + span)
            check(self.base <= length, "short index")
            require_budget(n + span <= budget, "index budget")
            self.manifest_bytes = n
            self.index = Index(self.m, f.read(span), (budget - n - span) // 4)
            gap = self.base - self.header - n - span
            check(f.read(gap) == bytes(gap), "index padding")
            check(self.base + self.index.lengths[0] == length, "payload length")
            self.signatures = manifest(self.m, self.index)
            from .dispatch import decode

            programs = self.m["programs"]
            self.dispatch_bytes = sum(self.index[p["schedule"]][4] for p in programs.values())
            require_budget(self.dispatch_bytes <= budget - n - span and
                           (dispatch_budget is None or self.dispatch_bytes <= dispatch_budget), "schedule budget")
            credits = [budget // 32]
            self.dispatch = {
                key: decode(self.read(p["schedule"]), self.index, self.signatures, p, credits)
                for key, p in programs.items()
            }
        except (Limit, Policy, Unsupported, Malformed):
            self.close()
            raise
        except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError, struct.error) as e:
            self.close()
            raise Malformed("metadata: " + str(e)[:120]) from None
        except BaseException:
            self.close()
            raise
        self.open_ns = time.perf_counter_ns() - t

    def close(self):
        source, directory = self._source, self._directory
        self._source = self._directory = None
        if source is not None:
            source.close()
        if directory is not None:
            os.close(directory)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_directory", None) is not None:
            self.close()

    @property
    def subject(self):
        return self.index.subject

    def row(self, name):
        d, shape, p, off, n, _ = self.index[name]
        return Row(name, d, shape, p, off, n)

    def rows(self):
        for name in self.index.keys():
            yield self.row(name)

    def programs(self):
        return self.m["programs"].items()

    def program_subject(self, function):
        return self.index.program_subject(self.m["graph"], function)

    def schedule(self, name):
        return self.dispatch[name]

    def relocate(self, program, variant, placements, *, image_budget=DEFAULT_BUDGET):
        from .dispatch import relocate

        return relocate(self.schedule(program), self.read, placements, variant, image_budget)

    def check_request(self, request):
        from .admission import probe

        return probe(self, request)

    @contextmanager
    def _part(self, p):
        if self._source is None:
            raise ValueError("closed model")
        if p == 0:
            check(os.fstat(self._source.fileno()).st_size == self.file_bytes, "primary length changed")
            yield self._source.fileno()
        else:
            with regular_at(self._directory, self.index.parts[p]) as file:
                check(os.fstat(file.fileno()).st_size == self.index.lengths[p], "part length")
                yield file.fileno()

    def _blocks(self, info, fd, start, stop):
        d, _, p, off, n, first = info
        base = 0 if p else self.base
        for j in range(start // BLOCK, (stop - 1) // BLOCK + 1):
            pos = j * BLOCK
            raw = min(BLOCK, n - pos)
            count = align(raw)
            b = os.pread(fd, count, base + off + pos)
            h = self.index.hash_base + (first + j) * 32
            check(len(b) == count and sha(b) == self.index.data[h:h + 32], "block hash")
            check(not any(memoryview(b)[raw:]), "padding")
            validate_values(d, memoryview(b)[:raw])
            lo, hi = max(start - pos, 0), min(stop - pos, raw)
            yield b[lo:hi]

    def blocks(self, name, start=0, stop=None):
        """Yield bytes for a half-open range, checking complete blocks."""
        info = self.index[name]
        p, n = info[2], info[4]
        stop = n if stop is None else stop
        check(integer(start, 0, n) and integer(stop, start, n), "slice")
        if start == stop:
            return
        with self._part(p) as fd:
            yield from self._blocks(info, fd, start, stop)

    def read(self, name, start=0, stop=None):
        n = self.index[name][4]
        stop = n if stop is None else stop
        check(integer(start, 0, n) and integer(stop, start, n), "slice")
        require_budget(stop - start <= self.budget, "range allocation")
        return b"".join(self.blocks(name, start, stop))

    def read_range(self, name, offset, length):
        check(integer(length, 0, 2**40), "range length")
        return self.read(name, offset, offset + length)

    def tensor(self, name):
        from ._arrays import from_bytes

        d, shape = self.index[name][:2]
        check(d in WIDTH, "expected tensor")
        return from_bytes(self.read(name), d, shape)

    def verify(self):
        from array import array
        from collections import defaultdict

        sites = defaultdict(list)
        for plan in self.dispatch.values():
            for patch in plan["patches"]:
                sites[plan["slots"][patch.image].row, patch.at // BLOCK].append(patch)
        # Group compact row numbers by part to cap the open file count.
        groups = [array("I") for _ in self.index.parts]
        data = self.index.data
        for j in range(self.index.n):
            p = struct.unpack_from("<H", data, 64 * j + 10)[0]
            groups[p].append(j)
        for p, group in enumerate(groups):
            with self._part(p) as fd:
                for j in group:
                    r = ROW.unpack_from(data, 64 * j)
                    n = r[13]
                    info = (CODES[r[1]], (), p, *r[12:])
                    name = self.index.name(j).decode() if sites else None
                    for i, block in enumerate(self._blocks(info, fd, 0, n)):
                        if sites:
                            for patch in sites.get((name, i), ()):
                                at = patch.at % BLOCK
                                word = int.from_bytes(block[at:at + patch.word], "little")
                                check((word >> patch.dst) & ((1 << patch.width) - 1) == patch.expected,
                                      "patch template")
                length = self.index.lengths[p] + (0 if p else self.base)
                check(os.fstat(fd).st_size == length, "payload length changed")
        return self.root

    def text(self):
        check(not self.signed and self.minor == 0, "text requires unsigned 1.0")
        self.verify()
        rows = {}
        plans = {p["schedule"]: self.dispatch[k] for k, p in self.m["programs"].items()}
        for k in self.index.keys():
            d, shape, part = self.index[k][:3]
            rows[k] = [d, list(shape), part, plans[k] if k in plans else self.read(k).hex()]
        return dict({k: v for k, v in self.m.items() if k != "index"}, rows=rows)


# Preserve the reference helpers used by model builders.
def write(*args, **kwargs):
    from .writer import write as implementation

    return implementation(*args, **kwargs)


def write_sources(*args, **kwargs):
    from .writer import write_sources as implementation

    return implementation(*args, **kwargs)


def assemble(*args, **kwargs):
    from .writer import assemble as implementation

    return implementation(*args, **kwargs)
