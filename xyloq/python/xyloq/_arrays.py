"""NumPy representations used by the reference evaluator."""

import numpy as np

# NumPy does not expose a native bfloat16 dtype. A dtype marker distinguishes the
# widened values from plain f32. Each bfloat16 result is rounded before reuse.
BF16 = np.dtype("<f4", metadata={"xyloq": "bf16"})
DT = dict(
    bool="?", u8="u1", i8="i1", i16="<i2", u16="<u2", i32="<i4", i64="<i8",
    f16="<f2", bf16=BF16, f32="<f4", f64="<f8", u32="<u4", u64="<u8",
)
_TYPES = {np.dtype(t): k for k, t in DT.items() if k != "bf16"}


def dtype(x):
    if x.dtype.metadata and x.dtype.metadata.get("xyloq") == "bf16":
        return "bf16"
    return _TYPES[x.dtype]


def bfloat16(values):
    bits = np.asarray(values, dtype="<f4").view("<u4")
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    # Preserve infinities and NaN classifications for the caller's finite check.
    special = (bits & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    return np.asarray(np.where(special, bits, rounded), dtype="<u4").view(BF16)


def array(values, d):
    return bfloat16(values) if d == "bf16" else np.asarray(values, dtype=DT[d])


def from_bytes(raw, d, shape):
    if d == "bf16":
        bits = np.frombuffer(raw, "<u2").astype("<u4") << 16
        return bits.view(BF16).reshape(shape)
    return np.frombuffer(raw, DT[d]).reshape(shape)


def to_bytes(value):
    d = dtype(value)
    if d == "bf16":
        return (value.view("<u4") >> 16).astype("<u2").tobytes()
    return value.astype(DT[d], copy=False).tobytes()
