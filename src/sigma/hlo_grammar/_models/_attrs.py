"""Structured attribute enum types for HLO instructions.

Copyright (c) 2024 Stroma Vision Inc.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from sigma.hlo_grammar._models._compat import KebabCaseStrEnum, StrEnum, UppercaseStrEnum, auto

_log = logging.getLogger(__name__)

__all__: list[str] = [
    "AliasKind",
    "CompareDirection",
    "CompareType",
    "ConvDimNumbers",
    "FftType",
    "FusionKind",
    "InputOutputAlias",
    "ManualSharding",
    "MaximalSharding",
    "OperandAlias",
    "PadDim",
    "PaddingConfig",
    "ReplicatedSharding",
    "RngAlgorithm",
    "RngDistribution",
    "ShapeIndex",
    "Sharding",
    "TiledSharding",
    "Transpose",
    "UnknownSharding",
    "WindowConfig",
    "WindowDim",
    "parse_conv_dim_numbers",
    "parse_input_output_alias",
    "parse_operand_aliasing",
    "parse_padding_config",
    "parse_sharding",
    "parse_window_config",
]


class CompareDirection(UppercaseStrEnum):
    """Direction for element-wise comparison operations."""

    __slots__: tuple[()] = ()

    LT = auto()
    LE = auto()
    GT = auto()
    GE = auto()
    EQ = auto()
    NE = auto()


class CompareType(UppercaseStrEnum):
    """Comparison semantics type (signed, unsigned, float, totalorder)."""

    __slots__: tuple[()] = ()

    SIGNED = auto()
    UNSIGNED = auto()
    FLOAT = auto()
    TOTALORDER = auto()


class FftType(UppercaseStrEnum):
    """Type of FFT operation."""

    __slots__: tuple[()] = ()

    FFT = auto()
    IFFT = auto()
    RFFT = auto()
    IRFFT = auto()


class Transpose(UppercaseStrEnum):
    """Transpose mode for dot operands."""

    __slots__: tuple[()] = ()

    NO_TRANSPOSE = auto()
    TRANSPOSE = auto()
    ADJOINT = auto()


class FusionKind(StrEnum):
    """Fusion kind for fused computations."""

    __slots__: tuple[()] = ()

    K_LOOP = "kLoop"
    K_INPUT = "kInput"
    K_OUTPUT = "kOutput"
    K_CUSTOM = "kCustom"


class RngDistribution(KebabCaseStrEnum):
    """Random number distribution type."""

    __slots__: tuple[()] = ()

    RNG_UNIFORM = auto()
    RNG_NORMAL = auto()


class RngAlgorithm(KebabCaseStrEnum):
    """Random number generator algorithm."""

    __slots__: tuple[()] = ()

    DEFAULT = auto()
    THREE_FRY = auto()
    PHILOX = auto()


# ---------------------------------------------------------------------------
# PaddingConfig
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PadDim:
    """Padding for a single spatial dimension: low, high, interior."""

    low: int
    high: int
    interior: int


@dataclass(frozen=True, slots=True)
class PaddingConfig:
    """Parsed padding configuration for pad / conv operations."""

    dims: tuple[PadDim, ...]

    @property
    def low(self) -> tuple[int, ...]:
        return tuple(d.low for d in self.dims)

    @property
    def high(self) -> tuple[int, ...]:
        return tuple(d.high for d in self.dims)

    @property
    def interior(self) -> tuple[int, ...]:
        return tuple(d.interior for d in self.dims)


def parse_padding_config(s: str) -> PaddingConfig:
    """Parse ``low_high_interior`` per dim, ``x``-separated.

    E.g. ``"1_1_0x2_2_1"`` -> ``PaddingConfig(dims=(PadDim(1,1,0), PadDim(2,2,1)))``.
    Two-field form ``"0_1"`` defaults interior to 0.
    """
    dims: list[PadDim] = []
    for part in s.split("x"):
        fields = part.split("_")
        if len(fields) == 3:  # noqa: PLR2004
            dims.append(PadDim(int(fields[0]), int(fields[1]), int(fields[2])))
        elif len(fields) == 2:  # noqa: PLR2004
            dims.append(PadDim(int(fields[0]), int(fields[1]), 0))
        else:
            msg = f"expected 2 or 3 underscore-separated fields, got {len(fields)}: {part!r}"
            raise ValueError(msg)
    return PaddingConfig(dims=tuple(dims))


# ---------------------------------------------------------------------------
# ConvDimNumbers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConvDimNumbers:
    """Parsed convolution dimension numbers (``b01f_01io->b01f`` format)."""

    input_batch: int
    input_feature: int
    input_spatial: tuple[int, ...]
    kernel_input_feature: int
    kernel_output_feature: int
    kernel_spatial: tuple[int, ...]
    output_batch: int
    output_feature: int
    output_spatial: tuple[int, ...]


def _parse_dim_spec(spec: str, special_chars: dict[str, str]) -> tuple[dict[str, int], tuple[int, ...]]:
    """Parse a dimension spec like ``b01f`` into named positions and spatial indices.

    *special_chars* maps single characters to role names (e.g. ``{'b': 'batch', 'f': 'feature'}``).
    Digit characters are treated as spatial dimensions.
    Returns ``(named_positions, spatial_positions)``.
    """
    named: dict[str, int] = {}
    spatial: list[int] = []
    for idx, ch in enumerate(spec):
        if ch in special_chars:
            named[special_chars[ch]] = idx
        elif ch.isdigit():
            spatial.append(idx)
        else:
            msg = f"unexpected character {ch!r} in dimension spec {spec!r}"
            raise ValueError(msg)
    return named, tuple(spatial)


def parse_conv_dim_numbers(s: str) -> ConvDimNumbers:
    """Parse ``b01f_01io->b01f`` into :class:`ConvDimNumbers`.

    Characters: ``b`` = batch, ``f`` = feature, ``i`` = input_feature,
    ``o`` = output_feature, digits = spatial.
    Format: ``input_kernel->output``.
    """
    # Split into "input_kernel" and "output"
    if "->" not in s:
        msg = f"expected '->' in conv dim numbers: {s!r}"
        raise ValueError(msg)
    lhs, output_spec = s.split("->", maxsplit=1)

    # Split lhs into input and kernel on the underscore that separates them.
    # The input spec uses 'b' and 'f'; the kernel spec uses 'i' and 'o'.
    # We find the split by looking for the underscore where the left side
    # contains 'b' or 'f' and the right side contains 'i' or 'o'.
    parts = lhs.split("_")
    if len(parts) != 2:  # noqa: PLR2004
        msg = f"expected exactly one '_' separating input and kernel specs in {lhs!r}"
        raise ValueError(msg)
    input_spec, kernel_spec = parts

    inp_named, inp_spatial = _parse_dim_spec(input_spec, {"b": "batch", "f": "feature"})
    ker_named, ker_spatial = _parse_dim_spec(kernel_spec, {"i": "input_feature", "o": "output_feature"})
    out_named, out_spatial = _parse_dim_spec(output_spec, {"b": "batch", "f": "feature"})

    try:
        return ConvDimNumbers(
            input_batch=inp_named["batch"],
            input_feature=inp_named["feature"],
            input_spatial=inp_spatial,
            kernel_input_feature=ker_named["input_feature"],
            kernel_output_feature=ker_named["output_feature"],
            kernel_spatial=ker_spatial,
            output_batch=out_named["batch"],
            output_feature=out_named["feature"],
            output_spatial=out_spatial,
        )
    except KeyError as e:
        msg = f"missing required dimension character {e} in conv dim numbers: {s!r}"
        raise ValueError(msg) from e


# ---------------------------------------------------------------------------
# WindowConfig
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WindowDim:
    """Window configuration for a single spatial dimension."""

    size: int
    stride: int = 1
    pad_low: int = 0
    pad_high: int = 0
    lhs_dilate: int = 1
    rhs_dilate: int = 1
    window_reversal: bool = False


@dataclass(frozen=True, slots=True)
class WindowConfig:
    """Parsed window configuration for reduce-window / conv operations."""

    dims: tuple[WindowDim, ...]

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(d.size for d in self.dims)

    @property
    def strides(self) -> tuple[int, ...]:
        return tuple(d.stride for d in self.dims)

    @property
    def pads_low(self) -> tuple[int, ...]:
        return tuple(d.pad_low for d in self.dims)

    @property
    def pads_high(self) -> tuple[int, ...]:
        return tuple(d.pad_high for d in self.dims)


def _split_ints(fields: dict[str, str], key: str, ndims: int, default: int) -> list[int]:
    if key not in fields:
        return [default] * ndims
    return [int(p) for p in fields[key].split("x")]


def _split_pads(fields: dict[str, str], key: str, ndims: int) -> tuple[list[int], list[int]]:
    if key not in fields:
        return [0] * ndims, [0] * ndims
    lows: list[int] = []
    highs: list[int] = []
    for part in fields[key].split("x"):
        lo, _, hi = part.partition("_")
        lows.append(int(lo))
        highs.append(int(hi))
    return lows, highs


def _split_bools(fields: dict[str, str], key: str, ndims: int, *, default: bool) -> list[bool]:
    if key not in fields:
        return [default] * ndims
    return [p.lower() == "true" for p in fields[key].split("x")]


def parse_window_config(s: str) -> WindowConfig:
    """Parse ``size=3x3 stride=2x2 pad=0_1x0_1`` into WindowConfig.

    Each sub-field is ``key=NxN`` (x-separated per spatial dim).
    Pad fields are ``low_high`` per dim.
    Missing fields default to identity values.
    """
    fields: dict[str, str] = {}
    for token in s.split():
        key, _, value = token.partition("=")
        fields[key] = value

    if "size" not in fields:
        msg = f"window config must contain 'size' field: {s!r}"
        raise ValueError(msg)

    sizes = [int(p) for p in fields["size"].split("x")]
    ndims = len(sizes)
    strides = _split_ints(fields, "stride", ndims, 1)
    pad_lows, pad_highs = _split_pads(fields, "pad", ndims)
    lhs_dilates = _split_ints(fields, "lhs_dilate", ndims, 1)
    rhs_dilates = _split_ints(fields, "rhs_dilate", ndims, 1)
    reversals = _split_bools(fields, "window_reversal", ndims, default=False)

    dims = tuple(
        WindowDim(
            size=sizes[i],
            stride=strides[i],
            pad_low=pad_lows[i],
            pad_high=pad_highs[i],
            lhs_dilate=lhs_dilates[i],
            rhs_dilate=rhs_dilates[i],
            window_reversal=reversals[i],
        )
        for i in range(ndims)
    )
    return WindowConfig(dims=dims)


# ---------------------------------------------------------------------------
# Sharding
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Sharding:
    """Base class for sharding specifications."""


@dataclass(frozen=True, slots=True)
class ReplicatedSharding(Sharding):
    """Fully replicated across all devices."""


@dataclass(frozen=True, slots=True)
class ManualSharding(Sharding):
    """Manually partitioned."""


@dataclass(frozen=True, slots=True)
class UnknownSharding(Sharding):
    """Unspecified sharding."""


@dataclass(frozen=True, slots=True)
class MaximalSharding(Sharding):
    """Pinned to a single device."""

    device: int


@dataclass(frozen=True, slots=True)
class TiledSharding(Sharding):
    """Tiled across a device mesh."""

    tile_dims: tuple[int, ...]
    devices: tuple[int, ...] | None = None
    permutation: tuple[int, ...] | None = None
    last_tile_dim_replicate: bool = False


_TILE_DIMS_RE = re.compile(r"devices=\[([\d,]+)\]")
_DEVICE_LIST_RE = re.compile(r"devices=\[[\d,]+\](?:T\([\d,]+\))?([\d,]+)")
_PERMUTATION_RE = re.compile(r"T\(([\d,]+)\)")
_DEVICE_RE = re.compile(r"device=(\d+)")


def parse_sharding(s: str) -> Sharding:
    """Parse a sharding spec like ``{replicated}`` or ``{devices=[2,4]T(1,0)}``."""
    inner = s.strip().strip("{}\"'")
    if inner == "replicated":
        return ReplicatedSharding()
    if inner == "manual":
        return ManualSharding()
    if inner == "unknown":
        return UnknownSharding()
    # maximal
    m = _DEVICE_RE.search(inner)
    if inner.startswith("maximal") and m:
        return MaximalSharding(device=int(m.group(1)))
    if m := _TILE_DIMS_RE.search(inner):
        tile_dims = tuple(int(x) for x in m.group(1).split(","))
        perm_m = _PERMUTATION_RE.search(inner)
        permutation = tuple(int(x) for x in perm_m.group(1).split(",")) if perm_m else None
        dev_m = _DEVICE_LIST_RE.search(inner)
        devices = tuple(int(x) for x in dev_m.group(1).split(",")) if dev_m else None
        last_tile = "last_tile_dim_replicate" in inner
        return TiledSharding(
            tile_dims=tile_dims, devices=devices, permutation=permutation, last_tile_dim_replicate=last_tile
        )
    return UnknownSharding()


# ---------------------------------------------------------------------------
# Aliasing types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ShapeIndex:
    """Multi-level shape index (e.g. ``{0, 1}`` or ``{}`` for root).

    An empty ``indices`` tuple represents the root of the shape tree (``{}``
    in HLO text).  This type is only constructed by alias parsers from text
    that always contains explicit braces, so ``ShapeIndex(())`` always means
    "root" — not "unspecified".
    """

    indices: tuple[int, ...]

    @property
    def is_root(self) -> bool:
        """Return True if this index points at the root of the shape tree."""
        return not self.indices


# Known alias kinds — unknown values are preserved as-is with a warning.
type AliasKind = str

_KNOWN_ALIAS_KINDS: frozenset[str] = frozenset({"may-alias", "must-alias"})


@dataclass(frozen=True, slots=True)
class InputOutputAlias:
    """A single input-output alias entry from module-level ``input_output_alias``."""

    output_index: ShapeIndex
    param_number: int
    param_index: ShapeIndex
    kind: AliasKind


@dataclass(frozen=True, slots=True)
class OperandAlias:
    """A single output-to-operand alias entry from instruction-level ``output_to_operand_aliasing``."""

    output_index: ShapeIndex
    operand_number: int
    operand_index: ShapeIndex


def _parse_shape_index(s: str) -> ShapeIndex:
    """Parse a shape index like ``{0, 1}`` or ``{}``."""
    s = s.strip().removeprefix("{").removesuffix("}")
    if not s.strip():
        return ShapeIndex(indices=())
    return ShapeIndex(indices=tuple(int(x.strip()) for x in s.split(",")))


# Matches one alias entry: ``{index}: (number, {index}[, kind])``
_ALIAS_ENTRY_RE = re.compile(
    r"(\{[^}]*\})"  # output/param shape index
    r"\s*:\s*"
    r"\("
    r"\s*(\d+)"  # param/operand number
    r"\s*,\s*"
    r"(\{[^}]*\})"  # param/operand shape index
    r"(?:\s*,\s*(\S+?))?"  # optional kind (may-alias, must-alias)
    r"\s*\)"
)


def _parse_alias_kind(raw: str | None) -> AliasKind:
    """Parse an alias kind string, defaulting to ``"may-alias"``."""
    if raw is None:
        return "may-alias"
    if raw not in _KNOWN_ALIAS_KINDS:
        _log.warning("unknown alias kind %r, preserving as-is", raw)
    return raw


def parse_input_output_alias(s: str) -> tuple[InputOutputAlias, ...]:
    """Parse the inner text of ``input_output_alias={...}``."""
    return tuple(
        InputOutputAlias(
            output_index=_parse_shape_index(m.group(1)),
            param_number=int(m.group(2)),
            param_index=_parse_shape_index(m.group(3)),
            kind=_parse_alias_kind(m.group(4)),
        )
        for m in _ALIAS_ENTRY_RE.finditer(s)
    )


def parse_operand_aliasing(s: str) -> tuple[OperandAlias, ...]:
    """Parse the inner text of ``output_to_operand_aliasing={...}``."""
    return tuple(
        OperandAlias(
            output_index=_parse_shape_index(m.group(1)),
            operand_number=int(m.group(2)),
            operand_index=_parse_shape_index(m.group(3)),
        )
        for m in _ALIAS_ENTRY_RE.finditer(s)
    )
