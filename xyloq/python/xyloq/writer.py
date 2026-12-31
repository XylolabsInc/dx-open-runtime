"""Streaming XyloQ writer and text packing."""

import binascii
import hashlib
import io
import os
import shutil
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from .dispatch import encode
from .validate import WIDTH, check, exact, integer, require_budget, row_id, size
from .wire import (
    BLOCK, CODES, DEFAULT_BUDGET, ROW, File, Index, TrustPolicy, align, canonical, descriptor,
    envelope, open_directory, parse, regular, regular_at, sha, validate_values,
)


class Writer:
    """Consume rows in ASCII order. Use as a context manager to clean up the spool."""

    def __init__(self, path, budget=DEFAULT_BUDGET):
        self.path = Path(path)
        check(bool(self.path.name), "output file name")
        self.budget = budget
        self._dir = open_directory(self.path.parent)
        try:
            self._stage = TemporaryDirectory(prefix=".xyloq-", dir=self.path.parent)
        except BaseException:
            os.close(self._dir)
            raise
        self._root = Path(self._stage.name)
        self._rows, self._names, self._hashes = bytearray(), bytearray(), bytearray()
        self._lengths = {}
        self._last = ""
        self._active = None
        self._failed = False
        self._finished = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._active is not None:
            self._active[1].close()
            self._active = None
        if self._dir is not None:
            os.close(self._dir)
            self._dir = None
            self._stage.cleanup()

    def _ready(self):
        check(self._dir is not None and not self._failed and not self._finished, "writer unavailable")

    def _spool(self, part):
        return self._root / f"payload-{part}"

    def add_row(self, name, dtype, shape, length, source, part=0, expected_sha256=None):
        """Write exactly length bytes from an EOF-terminated binary stream."""
        self._ready()
        try:
            self._append(name, dtype, shape, length, source, part, expected_sha256)
        except BaseException:
            self._failed = True
            raise

    def _append(self, name, dtype, shape, length, source, part, expected):
        check(row_id(name) and name > self._last, "row name or order")
        check(dtype in CODES and integer(part, 0, 65535), "row type or part")
        shape = tuple(shape)
        check(len(shape) <= 8 and all(integer(n, 1, 2147483647) for n in shape), "row shape")
        check(integer(length, 1, 2**40), "row length")
        check((not shape if dtype == "blob" else size(dtype, shape) == length), "row size")
        offset = self._lengths.get(part, 0)
        end = offset + align(length)
        check(end < 2**64, "payload extent")
        blocks = (length + BLOCK - 1) // BLOCK
        first = len(self._hashes) // 32
        require_budget(len(self._rows) // 64 < 2**32 - 1 and first + blocks < 2**32 and
                       len(self._rows) + len(self._names) + len(self._hashes) +
                       64 + len(name) + blocks * 32 <= self.budget, "writer index budget")
        if self._active is None or self._active[0] != part:
            if self._active is not None:
                self._active[1].close()
            self._active = (part, self._spool(part).open("ab"))
        out = self._active[1]
        digest = hashlib.sha256() if expected is not None else None
        for at in range(0, length, BLOCK):
            raw = min(BLOCK, length - at)
            block = _exact_read(source, raw)
            validate_values(dtype, block)
            if digest is not None:
                digest.update(block)
            block += bytes(align(raw) - raw)
            self._hashes += sha(block)
            out.write(block)
        check(not source.read(1), "long row source")
        if digest is not None:
            check(digest.hexdigest() == expected, "row source digest")
        self._rows += ROW.pack(len(self._names), CODES.index(dtype), len(shape), part,
                               *shape, *([0] * (8 - len(shape))), offset, length, first)
        self._names += name.encode("ascii")
        self._lengths[part] = end
        self._last = name

    def _index(self):
        data = b"".join((self._rows, self._names, self._hashes))
        return [len(self._rows) // 64, len(self._hashes) // 32, max(self._lengths, default=0),
                sha(data).hex(), len(self._names)], data

    def subject(self, graph, function=None):
        self._ready()
        desc, data = self._index()
        idx = Index({"index": desc, "graph": graph, "programs": {}, "assets": {},
                     "requires": {}, "optional": {}, "extra": {}}, data)
        return idx.subject if function is None else idx.program_subject(graph, function)

    def finish(self, manifest, signer=None):
        """Verify and atomically replace the primary. Return the opened model."""
        self._ready()
        self._finished = True
        exact(manifest, "requires optional graph assets programs extra")
        if self._active is not None:
            self._active[1].close()
            self._active = None
        desc, data = self._index()
        self._rows.clear()
        self._names.clear()
        self._hashes.clear()
        doc = dict(manifest, index=desc)
        payload = self._lengths.get(0, 0)
        raw = canonical(doc)
        require_budget(len(raw) + len(data) <= self.budget, "writer metadata budget")
        parse(raw, budget=self.budget)
        idx = Index(doc, data)
        primary = self._root / "primary"
        with primary.open("xb") as out:
            out.write(envelope(doc, data, payload, signer, raw))
            if payload:
                with self._spool(0).open("rb") as source:
                    shutil.copyfileobj(source, out, BLOCK)
            out.flush()
            os.fsync(out.fileno())
        parts = idx.parts[1:]
        del data, idx
        for number, name in enumerate(parts, 1):
            path = self._root / name
            self._spool(number).rename(path)
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        policy = TrustPolicy(public_keys=(signer.public_key().public_bytes_raw(),)) if signer else None
        file = File(primary, policy=policy, budget=self.budget)
        try:
            file.verify()
            parent = os.dup(self._dir)
            os.close(file._directory)
            file._directory = parent
            for name in parts:
                staged = self._root / name
                try:
                    os.link(staged, name, dst_dir_fd=self._dir)
                except FileExistsError:
                    with staged.open("rb") as ours, regular_at(self._dir, name) as existing:
                        while True:
                            block = ours.read(BLOCK)
                            check(block == existing.read(BLOCK), "existing part differs")
                            if not block:
                                break
            os.fsync(self._dir)
            os.replace(primary, self.path.name, dst_dir_fd=self._dir)
            os.fsync(self._dir)
        except BaseException:
            file.close()
            raise
        file.path = self.path
        return file


def _exact_read(source, length):
    first = source.read(length)
    if len(first) == length:
        return first
    result = bytearray(first)
    while len(result) < length:
        more = source.read(length - len(result))
        check(bool(more), "short row source")
        result.extend(more)
    check(len(result) == length, "row source returned too many bytes")
    return bytes(result)


class _HexStream:
    def __init__(self, text):
        check(type(text) is str and len(text) % 2 == 0, "hex row")
        self.text = text
        self.offset = 0

    def read(self, count):
        text = self.text[self.offset:self.offset + 2 * count]
        self.offset += len(text)
        try:
            raw = binascii.unhexlify(text)
            check(raw.hex() == text, "lowercase hex required")
            return raw
        except (ValueError, binascii.Error):
            raise ValueError("invalid hex row") from None


def _text_schedule(plan):
    # struct.pack coerces bool into integers. Text carries exact typed integers.
    for s in plan["slots"]:
        check(len(s) == 6 and all(type(s[k]) is int for k in range(5)), "text slot")
    for p in plan["patches"]:
        check(len(p) == 11 and all(type(n) is int for n in p), "text patch")
    for table in plan["tables"]:
        for _, columns in table:
            for _, _, offset in columns:
                check(type(offset) is int, "binding offset")
    for _, _, _, steps in plan["variants"]:
        for engine, _, _, _, detail in steps:
            if engine == 0:
                for _, _, phases in detail[2]:
                    check(all(len(p) == 3 and all(type(n) is int for n in p) for p in phases), "phase sequence")
            if engine == 3:
                check(len(detail) == 2, "collective detail")
    return encode(plan)


def assemble(path, doc, budget=DEFAULT_BUDGET):
    """Pack a parsed unsigned 1.0 text document."""
    exact(doc, "requires optional rows graph assets programs extra")
    manifest = {k: v for k, v in doc.items() if k != "rows"}
    schedules = {p["schedule"] for p in manifest["programs"].values()}
    with Writer(path, budget) as writer:
        for name, (dtype, shape, part, value) in sorted(doc["rows"].items()):
            check((name in schedules) == (type(value) is dict) and type(shape) is list, "schedule text")
            if name in schedules:
                raw = _text_schedule(value)
                writer.add_row(name, dtype, shape, len(raw), io.BytesIO(raw), part)
            else:
                reader = _HexStream(value)
                writer.add_row(name, dtype, shape, len(value) // 2, reader, part)
        return writer.finish(manifest)


def write(path, manifest, items, parts=None, signer=None):
    """Convenience writer for bytes and NumPy arrays."""
    parts = parts or {}
    with Writer(path) as writer:
        for name, value in sorted(items.items()):
            dtype, shape, raw = descriptor(value)
            writer.add_row(name, dtype, shape, len(raw), io.BytesIO(raw), parts.get(name, 0))
        return writer.finish(manifest, signer)


def write_sources(path, manifest, sources):
    """Write (dtype, shape, bytes or Path, optional raw digest) entries inline."""
    manifest = deepcopy(manifest)
    with Writer(path) as writer:
        for name, (dtype, shape, source, expected) in sorted(sources.items()):
            stream = regular(source) if isinstance(source, Path) else io.BytesIO(source)
            with stream:
                length = os.fstat(stream.fileno()).st_size if isinstance(source, Path) else len(source)
                writer.add_row(name, dtype, shape, length, stream, expected_sha256=expected)
        if manifest["programs"]:
            graph = manifest["graph"]
            desc, data = writer._index()
            idx = Index(dict(manifest, index=desc), data)
            for prog in manifest["programs"].values():
                prog["subject"] = idx.program_subject(graph, prog["fn"])
        return writer.finish(manifest)
