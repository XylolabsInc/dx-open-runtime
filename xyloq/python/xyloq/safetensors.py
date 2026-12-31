"""Lossless conversion of plain tensor rows between safetensors and XyloQ."""

import base64
import json
import os
import struct
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from .validate import Unsupported, WIDTH, check, exact, integer, row_id, size
from .wire import DEFAULT_BUDGET, File, open_directory, regular
from .writer import Writer

SAFE = {
    "bool": "BOOL", "u8": "U8", "i8": "I8", "i16": "I16", "u16": "U16", "i32": "I32",
    "i64": "I64", "f16": "F16", "bf16": "BF16", "f32": "F32", "f64": "F64", "u32": "U32",
    "u64": "U64",
}
XYLOQ = {v: k for k, v in SAFE.items()}
MAX_HEADER = 100_000_000


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    length: int


def _unique_object(items):
    result = dict(items)
    check(len(result) == len(items), "duplicate safetensors key")
    return result


def inspect(stream):
    """Read and validate the safetensors tensor directory and absolute extents."""
    prefix = stream.read(8)
    check(len(prefix) == 8, "safetensors prefix")
    length = struct.unpack("<Q", prefix)[0]
    total = os.fstat(stream.fileno()).st_size
    check(1 <= length <= min(MAX_HEADER, total - 8), "safetensors header length")
    raw = stream.read(length)
    check(len(raw) == length and raw[:1] == b"{", "safetensors header")
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeError, RecursionError, ValueError) as exc:
        raise ValueError("invalid safetensors header") from exc
    metadata = doc.pop("__metadata__", {})
    check(type(metadata) is dict and all(type(v) is str for v in metadata.values()), "safetensors metadata")
    base = 8 + length
    entries = []
    for name, row in doc.items():
        exact(row, "dtype shape data_offsets")
        dtype = XYLOQ.get(row["dtype"])
        if dtype is None:
            raise Unsupported("safetensors dtype " + str(row["dtype"]))
        shape, offsets = row["shape"], row["data_offsets"]
        check(type(shape) is list and len(shape) <= 8 and
              all(integer(n, 0, 2147483647) for n in shape), "safetensors shape")
        if 0 in shape:
            raise Unsupported("zero-length tensor cannot be stored as a XyloQ row")
        check(type(offsets) is list and len(offsets) == 2 and
              all(integer(n, 0, total - base) for n in offsets), "safetensors offsets")
        start, end = offsets
        check(0 < end - start <= 2**40 and end - start == size(dtype, shape), "safetensors extent")
        entries.append(Tensor(name, dtype, tuple(shape), base + start, end - start))
    cursor = base
    for tensor in sorted(entries, key=lambda t: t.offset):
        check(tensor.offset == cursor, "safetensors overlap or hole")
        cursor += tensor.length
    check(cursor == total, "safetensors trailing bytes")
    return entries, metadata


class _Span:
    def __init__(self, file, offset, length):
        self.fd, self.offset, self.remaining = file.fileno(), offset, length

    def read(self, length):
        if not self.remaining:
            return b""
        data = os.pread(self.fd, min(length, self.remaining), self.offset)
        self.offset += len(data)
        self.remaining -= len(data)
        return data


def _portable_manifest():
    # A tensor-only file has a portable entry that returns its scalar input.
    return {
        "requires": {}, "optional": {}, "assets": {}, "programs": {}, "extra": {},
        "graph": {
            "resources": {}, "sets": {}, "states": {},
            "functions": {"identity": {"in": [["x", "u8"]], "body": [], "out": ["x"]}},
            "entries": {"identity": {
                "fn": "identity", "in": [["x", "u8", [], "1"]], "out": [["y", "u8", [], "1"]],
                "bounds": {}, "read": [], "write": [],
            }},
        },
    }


def _encoded(text):
    return base64.b64encode(text.encode("utf-8", errors="surrogatepass")).decode("ascii")


def _decoded(code):
    return base64.b64decode(code, validate=True).decode("utf-8", errors="surrogatepass")


def from_safetensors(source, output, *, budget=DEFAULT_BUDGET):
    """Write a XyloQ file containing the same tensor bytes and safetensors names."""
    with regular(source) as stream, Writer(output, budget) as writer:
        tensors, metadata = inspect(stream)
        used = {t.name for t in tensors if row_id(t.name)}
        mapping, rows = {}, {}
        number = 0
        for tensor in sorted(tensors, key=lambda t: t.name):
            name = tensor.name
            if not row_id(name):
                while True:
                    alias = f"safetensors:t{number}"
                    number += 1
                    if alias not in used:
                        break
                mapping[alias] = _encoded(name)
                name = alias
            rows[name] = tensor
        for name, t in sorted(rows.items()):
            writer.add_row(name, t.dtype, t.shape, t.length, _Span(stream, t.offset, t.length))
        manifest = _portable_manifest()
        if mapping or metadata:
            manifest["extra"]["safetensors"] = {
                "names": mapping,
                "metadata": _encoded(json.dumps(metadata, sort_keys=True)),
            }
        return writer.finish(manifest)


def to_safetensors(source, output, *, policy=None):
    """Export plain tensors. Graphs, schedules and opaque assets have no safetensors representation."""
    output = Path(output)
    context = nullcontext(source) if isinstance(source, File) else File(source, policy=policy)
    with context as file:
        file.verify()
        hints = file.m["extra"].get("safetensors", {})
        check(type(hints) is dict, "safetensors conversion metadata")
        aliases = hints.get("names", {})
        check(type(aliases) is dict, "safetensors names")
        header = {}
        if "metadata" in hints:
            header["__metadata__"] = json.loads(_decoded(hints["metadata"]), object_pairs_hook=_unique_object)
            check(type(header["__metadata__"]) is dict and
                  all(type(val) is str for val in header["__metadata__"].values()), "safetensors metadata")
        ordered, offset = [], 0
        for row in file.rows():
            if row.dtype not in WIDTH:
                continue
            name = _decoded(aliases[row.name]) if row.name in aliases else row.name
            check(name != "__metadata__" and name not in header, "safetensors name collision")
            header[name] = {"dtype": SAFE[row.dtype], "shape": list(row.shape),
                            "data_offsets": [offset, offset + row.length]}
            ordered.append(row.name)
            offset += row.length
        raw = json.dumps(header, ensure_ascii=True, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        check(len(raw) <= MAX_HEADER, "safetensors header size")
        directory = open_directory(output.parent)
        try:
            with NamedTemporaryFile(dir=output.parent, prefix=".safetensors-", delete=False) as f:
                stage = Path(f.name)
                try:
                    f.write(struct.pack("<Q", len(raw)))
                    f.write(raw)
                    for name in ordered:
                        for block in file.blocks(name):
                            f.write(block)
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(stage, output.name, dst_dir_fd=directory)
                    os.fsync(directory)
                finally:
                    stage.unlink(missing_ok=True)
        finally:
            os.close(directory)
    return output
