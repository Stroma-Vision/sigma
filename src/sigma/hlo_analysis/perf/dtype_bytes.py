"""Map HLO dtype strings to byte sizes."""

from __future__ import annotations

import warnings

from sigma.hlo_grammar import HloShape

DTYPE_BYTES: dict[str, int] = {
    "f16": 2,
    "f32": 4,
    "f64": 8,
    "bf16": 2,
    "s8": 1,
    "s16": 2,
    "s32": 4,
    "s64": 8,
    "u8": 1,
    "u16": 2,
    "u32": 4,
    "u64": 8,
    "c64": 8,
    "c128": 16,
    "pred": 1,
    "token": 0,
    "tuple": 0,
}

# Exotic dtypes grouped by byte size.  The warning message is generated
# from the dtype prefix (e.g. "f8e5m2" → "f8→1 byte").
_EXOTIC_DTYPES: dict[str, int] = {
    "f8e5m2": 1,
    "f8e4m3": 1,
    "f8e4m3fn": 1,
    "f8e4m3fnuz": 1,
    "f8e4m3b11fnuz": 1,
    "f8e5m2fnuz": 1,
    "f4e2m1fn": 1,
    "f8e3m4": 1,
    "s4": 1,
    "u4": 1,
}


def bytes_per_element(dtype: str) -> int:
    """Return the number of bytes for one element of the given dtype.

    Common dtypes return exact sizes. Exotic dtypes (f8 variants, etc.)
    are normalized to the closest common size and emit a warning.
    Returns 0 for token and tuple types.
    """
    if dtype in DTYPE_BYTES:
        return DTYPE_BYTES[dtype]

    byte_size = _EXOTIC_DTYPES.get(dtype)
    if byte_size is not None:
        # Derive a short label from the dtype prefix (e.g. "f8e5m2" → "f8")
        prefix = dtype.split("e", maxsplit=1)[0]
        warnings.warn(f"Exotic dtype '{dtype}' normalized to {prefix}→{byte_size} byte for byte counting", stacklevel=2)
        return byte_size

    warnings.warn(f"Unknown dtype '{dtype}', defaulting to 0 bytes", stacklevel=2)
    return 0


def shape_bytes(shape: HloShape) -> int:
    """Total bytes for a shape. Tuples and tokens return 0."""
    if shape.is_tuple or shape.is_token:
        return 0
    return shape.num_elements * bytes_per_element(shape.dtype)
