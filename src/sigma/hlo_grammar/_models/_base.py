"""Core data model for parsed HLO and MLIR modules."""

from __future__ import annotations

import math
import re
import types
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Literal, Self

from sigma.hlo_grammar._models._opcode import Opcode

if TYPE_CHECKING:
    from collections.abc import Iterator

    from sigma.hlo_grammar._models._attrs import InputOutputAlias, OperandAlias, Sharding


def _freeze_mapping(obj: object, field: str) -> None:
    """Wrap a dict field in MappingProxyType on a frozen dataclass instance."""
    val = getattr(obj, field)
    if not isinstance(val, types.MappingProxyType):
        object.__setattr__(obj, field, types.MappingProxyType(val))  # noqa: PLC2801  # bypass frozen dataclass guard


type Dim = int | Literal["?"]

# dtype is an XLA primitive type name (e.g. "f32", "bf16", "s32", "pred") or
# one of these synthetic values used for non-tensor shapes.
type DType = str


@dataclass(frozen=True, slots=True)
class HloShape:
    """Structured representation of an HLO shape."""

    dtype: DType
    dims: tuple[Dim, ...]
    layout: tuple[int, ...] | None = None
    memory_space: int | None = None
    elements: tuple[Self, ...] | None = None

    @property
    def is_tuple(self) -> bool:
        """Return True if this shape is a tuple."""
        return self.elements is not None

    @property
    def is_token(self) -> bool:
        """Return True if this shape is a token."""
        return self.dtype == "token" and not self.dims

    @property
    def is_scalar(self) -> bool:
        """Return True if this shape is a scalar."""
        return not self.dims and not self.is_tuple and not self.is_token

    @property
    def rank(self) -> int:
        """Return the number of dimensions."""
        return len(self.dims)

    @property
    def num_elements(self) -> int:
        """Return the total number of elements (dynamic dims count as 1)."""
        return math.prod(d for d in self.dims if isinstance(d, int))

    def __str__(self) -> str:
        """Human-readable shape string.

        Returns
        -------
        str
            ``"(inner, ...)"`` for tuple shapes, ``"token"`` for token shapes,
            ``"<dtype>[scalar]"`` for scalars, or ``"<dtype>[d1xd2x...]"`` for
            ranked tensors.
        """
        if self.is_tuple:
            inner = ", ".join(str(e) for e in (self.elements or ()))
            return f"({inner})"
        if self.is_token:
            return "token"
        dims = "x".join(str(d) for d in self.dims) if self.dims else "scalar"
        return f"{self.dtype}[{dims}]"


type _CompRefKey = Literal["to_apply", "calls", "condition", "body", "select", "scatter"]

_COMP_REF_KEYS: frozenset[_CompRefKey] = frozenset({
    "to_apply",
    "calls",
    "condition",
    "body",
    "select",
    "scatter",
})

_INT_TUPLE_RE = re.compile(r"-?\d+")


@dataclass(frozen=True, slots=True)
class HloInstr:
    """A single HLO instruction."""

    name: str
    opcode: Opcode
    shape: HloShape
    is_root: bool
    operand_names: tuple[str, ...]
    attrs: Mapping[str, str]
    sharding: Sharding | None = None
    control_predecessors: tuple[str, ...] = ()
    output_to_operand_aliasing: tuple[OperandAlias, ...] = ()
    source_file: str | None = None
    source_line: int | None = None

    def __post_init__(self) -> None:
        _freeze_mapping(self, "attrs")

    def get_int(self, key: str) -> int | None:
        """Get an integer attribute value by key."""
        v = self.attrs.get(key)
        if v is None:
            return None
        try:
            return int(v)
        except ValueError:
            return None

    def get_bool(self, key: str) -> bool | None:
        """Get a boolean attribute value by key."""
        v = self.attrs.get(key)
        return None if v is None else v.lower() == "true"

    def get_string(self, key: str) -> str | None:
        """Get a string attribute value by key, stripping surrounding quotes."""
        v = self.attrs.get(key)
        return None if v is None else v.removeprefix('"').removesuffix('"')

    def get_int_tuple(self, key: str) -> tuple[int, ...] | None:
        """Get a tuple of integers from a bracketed attribute value."""
        v = self.attrs.get(key)
        return None if v is None else tuple(int(m) for m in _INT_TUPLE_RE.findall(v))

    def get_computation_ref(self, key: str) -> str | None:
        """Get a computation reference, stripping the leading '%'."""
        v = self.attrs.get(key)
        return None if v is None else v.lstrip("%")

    @property
    def computation_refs(self) -> dict[str, str]:
        """Return all known computation-reference attributes."""
        return {k: ref for k in _COMP_REF_KEYS if (ref := self.get_computation_ref(k)) is not None}


@dataclass(frozen=True)
class HloComp:
    """A computation block (ENTRY or helper)."""

    name: str
    is_entry: bool
    parameters: tuple[HloInstr, ...]
    root: HloInstr | None
    instructions: tuple[HloInstr, ...]

    @cached_property
    def instruction_map(self) -> dict[str, HloInstr]:
        """Return a mapping from instruction name to instruction."""
        return {inst.name: inst for inst in self.instructions}


@dataclass(frozen=True)
class HloMod:
    """A parsed HLO or MLIR module."""

    name: str
    computations: tuple[HloComp, ...]
    attrs: Mapping[str, str]
    is_scheduled: bool = False
    input_output_alias: tuple[InputOutputAlias, ...] = ()

    def __post_init__(self) -> None:
        _freeze_mapping(self, "attrs")

    @cached_property
    def entry_computation(self) -> HloComp | None:
        """Return the entry computation, or None."""
        return next((c for c in self.computations if c.is_entry), None)

    @cached_property
    def computation_map(self) -> dict[str, HloComp]:
        """Return a mapping from computation name to computation."""
        return {comp.name: comp for comp in self.computations}

    def resolve_computation(self, name: str) -> HloComp | None:
        """Resolve a computation name to its :class:`HloComp`, or ``None``."""
        return self.computation_map.get(name)

    @property
    def instruction_count(self) -> int:
        """Return the total number of instructions across all computations."""
        return sum(len(c.instructions) for c in self.computations)

    @property
    def all_instructions(self) -> Iterator[HloInstr]:
        """Yield every instruction from every computation."""
        for comp in self.computations:
            yield from comp.instructions
