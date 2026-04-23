"""Typed field parsing shared by HLO and MLIR tree converters."""

from __future__ import annotations

import dataclasses
import enum
import re
import types
import typing
from typing import NotRequired, TypedDict, get_args, get_origin

from sigma.hlo_grammar._models._attrs import (
    CompareDirection,
    CompareType,
    ConvDimNumbers,
    FftType,
    FusionKind,
    OperandAlias,
    PaddingConfig,
    RngAlgorithm,
    RngDistribution,
    Sharding,
    Transpose,
    WindowConfig,
    parse_conv_dim_numbers,
    parse_padding_config,
    parse_sharding,
    parse_window_config,
)
from sigma.hlo_grammar._models._base import _INT_TUPLE_RE, HloInstr, HloShape
from sigma.hlo_grammar._models._instruction_types import opcode_to_instr
from sigma.hlo_grammar._models._opcode import Opcode

# Base fields of HloInstr -- used to identify typed-subclass extras.
_BASE_FIELD_NAMES = frozenset(f.name for f in dataclasses.fields(HloInstr))

# All possible parsed field value types.
type FieldValue = (
    int
    | bool
    | float
    | str
    | tuple[int, ...]
    | CompareDirection
    | CompareType
    | FftType
    | FusionKind
    | RngDistribution
    | RngAlgorithm
    | Transpose
    | PaddingConfig
    | ConvDimNumbers
    | WindowConfig
)

# Annotation as seen at runtime from dataclasses.fields (Python 3.14+).
type Annotation = type | types.GenericAlias | types.UnionType


class _Sentinel(enum.Enum):
    """Typed sentinel for parse failures — enum members enable mypy narrowing via ``is`` checks."""

    MISSING = enum.auto()


_SENTINEL = _Sentinel.MISSING

type _ParseResult = FieldValue | _Sentinel


def _parse_int_tuple(val_str: str) -> tuple[int, ...]:
    """Parse a tuple[int, ...] field."""
    return tuple(int(x) for x in _INT_TUPLE_RE.findall(val_str))


def _parse_int_val(val_str: str) -> int | _Sentinel:
    try:
        return int(val_str)
    except ValueError:
        return _SENTINEL


def _parse_bool_val(val_str: str) -> bool:
    return val_str.lower() == "true"


def _parse_float_val(val_str: str) -> float | _Sentinel:
    try:
        return float(val_str)
    except ValueError:
        return _SENTINEL


def _parse_str_val(val_str: str) -> str:
    return val_str.removeprefix('"').removesuffix('"').lstrip("%")


_SIMPLE_TYPE_PARSERS: dict[type, typing.Callable[[str], _ParseResult]] = {
    int: _parse_int_val,
    bool: _parse_bool_val,
    float: _parse_float_val,
    str: _parse_str_val,
}

_COMPLEX_TYPE_PARSERS: dict[type, typing.Callable[[str], FieldValue]] = {
    CompareDirection: CompareDirection,
    CompareType: CompareType,
    FftType: FftType,
    FusionKind: FusionKind,
    RngDistribution: RngDistribution,
    RngAlgorithm: RngAlgorithm,
    Transpose: Transpose,
    PaddingConfig: parse_padding_config,
    ConvDimNumbers: parse_conv_dim_numbers,
    WindowConfig: parse_window_config,
}

# ---------------------------------------------------------------------------
# MLIR value normalization
# ---------------------------------------------------------------------------

_DENSE_ARRAY_RE = re.compile(r"dense<\[?(.*?)\]?>")
_TYPED_ARRAY_RE = re.compile(r"array<\w+:\s*(.*?)>")
_TYPED_INT_RE = re.compile(r"(-?\d+)\s*:\s*\w+")
_STABLEHLO_ENUM_RE = re.compile(r"#stablehlo<\w+\s+(\w+)>")


def _normalize_mlir_value(val_str: str) -> str:
    """Normalize MLIR attr value syntax to simple strings for field parsing."""
    val_str = val_str.strip()

    if m := _DENSE_ARRAY_RE.match(val_str):
        return m.group(1) or ""

    if m := _TYPED_ARRAY_RE.match(val_str):
        return m.group(1)

    if m := _STABLEHLO_ENUM_RE.match(val_str):
        return m.group(1)

    if m := _TYPED_INT_RE.fullmatch(val_str):
        return m.group(1)

    return val_str


# ---------------------------------------------------------------------------
# Attr name mappings (HLO + MLIR)
# ---------------------------------------------------------------------------

_ATTR_NAME_MAP: dict[str, dict[str, str]] = {
    "dot": {
        "lhs_contracting": "lhs_contracting_dims",
        "rhs_contracting": "rhs_contracting_dims",
        "lhs_batching": "lhs_batch_dims",
        "rhs_batching": "rhs_batch_dims",
    },
    "compare": {
        "comparison_direction": "direction",
        "compare_type": "compare_type",
    },
    "convolution": {
        "dim_labels": "dim_numbers",
    },
}


def _normalize_attr_names(opcode: str, attrs: dict[str, str]) -> dict[str, str]:
    """Rename attr keys to field names where they differ."""
    if name_map := _ATTR_NAME_MAP.get(opcode):
        return {name_map.get(k, k): v for k, v in attrs.items()}
    return attrs


def _parse_field_value(ann: Annotation, val_str: str) -> _ParseResult:
    """Parse a raw attribute string according to its runtime type annotation."""
    val_str = _normalize_mlir_value(val_str)
    origin = get_origin(ann)

    # Union types (e.g. tuple[int, ...] | None, int | None) — unwrap to first non-None arm
    if origin is types.UnionType or origin is typing.Union:  # pyright: ignore[reportDeprecated]
        args = get_args(ann)
        if non_none := [a for a in args if a is not type(None)]:
            return _parse_field_value(non_none[0], val_str)
        return _SENTINEL

    # tuple[int, ...]
    if origin is tuple:
        return _parse_int_tuple(val_str)

    # Simple scalar types, then complex types (enums, structured)
    if isinstance(ann, type):
        parser = _SIMPLE_TYPE_PARSERS.get(ann) or _COMPLEX_TYPE_PARSERS.get(ann)
        if parser is not None:
            try:
                return parser(val_str)
            except (ValueError, KeyError, IndexError):
                pass

    return _SENTINEL


def parse_fields(cls: type[HloInstr], raw_attrs: dict[str, str]) -> dict[str, FieldValue]:
    """Parse the extra (non-base) fields for a typed instruction subclass."""
    extra: dict[str, FieldValue] = {}
    for f in dataclasses.fields(cls):
        if f.name in _BASE_FIELD_NAMES:
            continue
        val_str = raw_attrs.get(f.name)
        if val_str is None:
            continue
        ann: Annotation = f.type  # type: ignore[assignment]  # f.type is resolved at runtime on 3.14+
        parsed = _parse_field_value(ann, val_str)
        if parsed is not _SENTINEL:
            extra[f.name] = parsed
    return extra


def pop_sharding(raw_attrs: dict[str, str]) -> Sharding | None:
    """Pop and parse a ``sharding`` key from raw attrs, returning None if absent."""
    sharding_raw = raw_attrs.pop("sharding", None)
    return None if sharding_raw is None else parse_sharding(sharding_raw)


class InstructionKwargs(TypedDict):
    """Raw kwargs from the parse tree — opcode is still an unresolved string."""

    name: str
    opcode: str
    shape: HloShape
    is_root: bool
    operand_names: tuple[str, ...]
    attrs: dict[str, str]
    sharding: NotRequired[Sharding | None]
    control_predecessors: NotRequired[tuple[str, ...]]
    output_to_operand_aliasing: NotRequired[tuple[OperandAlias, ...]]
    source_file: NotRequired[str | None]
    source_line: NotRequired[int | None]


# StableHLO ops that have different names than their HLO equivalents.
_MLIR_OPCODE_ALIASES: dict[str, str] = {
    "dot_general": "dot",
    "broadcast_in_dim": "broadcast",
    "case": "conditional",
    "top_k": "topk",
    "optimization_barrier": "opt-barrier",
}


def _resolve_opcode(raw: str) -> Opcode | None:
    """Resolve a raw opcode string to an Opcode enum member, or None."""
    normalized = _MLIR_OPCODE_ALIASES.get(raw, raw.replace("_", "-"))
    try:
        return Opcode(normalized)
    except ValueError:
        return None


class _ResolvedKwargs(TypedDict):
    """Kwargs with a validated Opcode — ready for HloInstr construction."""

    name: str
    opcode: Opcode
    shape: HloShape
    is_root: bool
    operand_names: tuple[str, ...]
    attrs: dict[str, str]
    sharding: NotRequired[Sharding | None]
    control_predecessors: NotRequired[tuple[str, ...]]
    output_to_operand_aliasing: NotRequired[tuple[OperandAlias, ...]]
    source_file: NotRequired[str | None]
    source_line: NotRequired[int | None]


def _resolve_kwargs(kwargs: InstructionKwargs, opcode: Opcode, attrs: dict[str, str]) -> _ResolvedKwargs:
    """Build resolved kwargs from raw kwargs, substituting opcode and attrs."""
    resolved = _ResolvedKwargs(
        name=kwargs["name"],
        opcode=opcode,
        shape=kwargs["shape"],
        is_root=kwargs["is_root"],
        operand_names=kwargs["operand_names"],
        attrs=attrs,
    )
    if "sharding" in kwargs:
        resolved["sharding"] = kwargs["sharding"]
    if "control_predecessors" in kwargs:
        resolved["control_predecessors"] = kwargs["control_predecessors"]
    if "output_to_operand_aliasing" in kwargs:
        resolved["output_to_operand_aliasing"] = kwargs["output_to_operand_aliasing"]
    if "source_file" in kwargs:
        resolved["source_file"] = kwargs["source_file"]
    if "source_line" in kwargs:
        resolved["source_line"] = kwargs["source_line"]
    return resolved


def build_instruction(kwargs: InstructionKwargs) -> HloInstr:
    """Build an HloInstr, using a typed subclass when the opcode matches."""
    opcode = _resolve_opcode(kwargs["opcode"])
    if opcode is None:
        return HloInstr(**kwargs)  # type: ignore[arg-type]  # unknown opcode stays as raw str
    attrs = _normalize_attr_names(str(opcode), kwargs["attrs"])
    base = _resolve_kwargs(kwargs, opcode, attrs)
    cls = opcode_to_instr(opcode)
    if cls is not HloInstr:
        extra = parse_fields(cls, attrs)
        return cls(**base, **extra)  # type: ignore[arg-type]  # dynamic subclass dispatch
    return HloInstr(**base)
