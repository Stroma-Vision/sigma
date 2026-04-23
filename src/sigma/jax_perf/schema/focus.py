"""Focus command result models."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Required, TypedDict, cast

__all__ = [
    "FocusContext",
    "FocusContextDict",
    "FocusFact",
    "FocusFactDict",
    "FocusInstr",
    "FocusInstrDict",
    "FocusInstrSummary",
    "FocusInstrSummaryDict",
    "FocusNeighbor",
    "FocusNeighborDict",
    "FocusRepetition",
    "FocusRepetitionDict",
    "FocusResult",
    "FocusResultData",
    "FocusSuggestion",
    "FocusSuggestionDict",
    "RepetitionExplanation",
    "RepetitionExplanationDict",
    "RepetitionInstanceDict",
    "ShapeDict",
]


class ShapeDict(TypedDict, total=False):
    """Shape of the dict produced by ``_shape_to_dict()`` in ``focus.py``."""

    dtype: str  # always present
    dims: list[int | str]  # always present; str for dynamic dims ("?")
    layout: list[int]
    memory_space: int


class FocusNeighborDict(TypedDict, total=False):
    """Shape of the dict produced by ``FocusNeighbor.to_dict()``."""

    depth: int  # always present
    name: str  # always present
    opcode: str  # always present
    shape: ShapeDict  # always present
    flops: int  # always present
    read_bytes: int  # always present
    written_bytes: int  # always present
    source_line: int
    source_file: str
    feeds_into: str
    consumed_by: str
    kind: str
    inner_op_count: int
    inner_flops: int
    computation: str
    fusion_operand_note: str
    est_ms: float
    arithmetic_intensity: float
    overlap_hint: str


class RepetitionInstanceDict(TypedDict):
    """Shape of each entry in ``FocusRepetition.instances``.

    ``source_line`` and ``source_file`` are always emitted (possibly as
    ``None``) so consumers that index directly do not break.
    """

    name: str
    computation_type: str
    source_line: int | None
    source_file: str | None


class FocusRepetitionDict(TypedDict, total=False):
    """Shape of the dict produced by ``FocusRepetition.to_dict()``."""

    opcode: str  # always present
    shape_dims: list[int]  # always present
    count: int  # always present
    instances: list[RepetitionInstanceDict]  # always present


class FocusInstrDict(TypedDict, total=False):
    """Shape of ``FocusInstr.to_dict()`` output.

    Required keys are always present; optional keys are emitted only when
    the corresponding field is not ``None`` / falsy.
    """

    name: Required[str]
    opcode: Required[str]
    shape: Required[ShapeDict]
    operand_names: Required[list[str]]
    flops: Required[int]
    read_bytes: Required[int]
    written_bytes: Required[int]
    bound: str
    arithmetic_intensity: float
    attrs: dict[str, Any]
    source_line: int
    source_file: str


@dataclass(frozen=True, slots=True)
class FocusInstr:
    """Single HLO instruction in a focus result."""

    name: str
    opcode: str
    shape: ShapeDict
    operand_names: tuple[str, ...]
    flops: int
    bound: str | None = None
    arithmetic_intensity: float | None = None
    read_bytes: int = 0
    written_bytes: int = 0
    attrs: dict[str, Any] = field(default_factory=dict)
    source_line: int | None = None
    source_file: str | None = None

    def to_dict(self) -> FocusInstrDict:
        """Serialize to a JSON-compatible dict."""
        d: FocusInstrDict = {
            "name": self.name,
            "opcode": self.opcode,
            "shape": self.shape,
            "operand_names": list(self.operand_names),
            "flops": self.flops,
            "read_bytes": self.read_bytes,
            "written_bytes": self.written_bytes,
        }
        if self.bound is not None:
            d["bound"] = self.bound
        if self.arithmetic_intensity is not None:
            d["arithmetic_intensity"] = self.arithmetic_intensity
        if self.attrs:
            d["attrs"] = self.attrs
        if self.source_line is not None:
            d["source_line"] = self.source_line
        if self.source_file is not None:
            d["source_file"] = self.source_file
        return d


@dataclass(frozen=True, slots=True)
class FocusNeighbor:
    """Upstream or downstream neighbor in a focus walk."""

    depth: int
    name: str
    opcode: str
    shape: ShapeDict
    source_line: int | None = None
    source_file: str | None = None
    feeds_into: str | None = None
    consumed_by: str | None = None
    # Extra fields for fusions
    kind: str | None = None
    inner_op_count: int | None = None
    inner_flops: int | None = None
    flops: int = 0
    read_bytes: int = 0
    written_bytes: int = 0
    computation: str | None = None
    fusion_operand_note: str | None = None
    est_ms: float | None = None
    arithmetic_intensity: float | None = None
    overlap_hint: str | None = None

    def to_dict(self) -> FocusNeighborDict:
        """Serialize to a JSON-compatible dict."""
        d: FocusNeighborDict = {
            "depth": self.depth,
            "name": self.name,
            "opcode": self.opcode,
            "shape": self.shape,
            "flops": self.flops,
            "read_bytes": self.read_bytes,
            "written_bytes": self.written_bytes,
        }
        if self.source_line is not None:
            d["source_line"] = self.source_line
        if self.source_file is not None:
            d["source_file"] = self.source_file
        if self.feeds_into is not None:
            d["feeds_into"] = self.feeds_into
        if self.consumed_by is not None:
            d["consumed_by"] = self.consumed_by
        if self.kind is not None:
            d["kind"] = self.kind
        if self.inner_op_count is not None:
            d["inner_op_count"] = self.inner_op_count
        if self.inner_flops is not None:
            d["inner_flops"] = self.inner_flops
        if self.computation is not None:
            d["computation"] = self.computation
        if self.fusion_operand_note is not None:
            d["fusion_operand_note"] = self.fusion_operand_note
        if self.est_ms is not None:
            d["est_ms"] = self.est_ms
        if self.arithmetic_intensity is not None:
            d["arithmetic_intensity"] = self.arithmetic_intensity
        if self.overlap_hint is not None:
            d["overlap_hint"] = self.overlap_hint
        return d


class FocusContextDict(TypedDict, total=False):
    """Shape of ``FocusContext.to_dict()`` output.

    Required keys are always present (possibly ``None``); optional keys are
    only emitted when the corresponding field is not ``None``.
    """

    computation: Required[str]
    is_entry: Required[bool]
    inside_loop: Required[bool | None]
    inside_fusion: Required[bool | None]
    loop_trip_count: Required[int | None]
    called_by: str
    caller_opcode: str
    caller_fusion_kind: str
    inner_op_count: int


@dataclass(frozen=True, slots=True)
class FocusContext:
    """Structural context for the focus target."""

    computation: str
    is_entry: bool
    inside_loop: bool | None = None
    inside_fusion: bool | None = None
    loop_trip_count: int | None = None
    called_by: str | None = None
    caller_opcode: str | None = None
    caller_fusion_kind: str | None = None
    inner_op_count: int | None = None

    def to_dict(self) -> FocusContextDict:
        """Serialize to a JSON-compatible dict."""
        d: FocusContextDict = {
            "computation": self.computation,
            "is_entry": self.is_entry,
            "inside_loop": self.inside_loop,
            "inside_fusion": self.inside_fusion,
            "loop_trip_count": self.loop_trip_count,
        }
        if self.called_by is not None:
            d["called_by"] = self.called_by
        if self.caller_opcode is not None:
            d["caller_opcode"] = self.caller_opcode
        if self.caller_fusion_kind is not None:
            d["caller_fusion_kind"] = self.caller_fusion_kind
        if self.inner_op_count is not None:
            d["inner_op_count"] = self.inner_op_count
        return d


@dataclass(frozen=True, slots=True)
class FocusRepetition:
    """Repetition group: instructions with same opcode + shape."""

    opcode: str
    shape_dims: tuple[int, ...]
    count: int
    instances: tuple[RepetitionInstanceDict, ...]

    def to_dict(self) -> FocusRepetitionDict:
        """Serialize to a JSON-compatible dict."""
        return cast(FocusRepetitionDict, dataclasses.asdict(self))


class RepetitionExplanationDict(TypedDict, total=False):
    """Shape of ``RepetitionExplanation.to_dict()`` output.

    ``pattern``, ``count``, and ``likely_cause`` are always emitted.
    Optional keys are emitted only when the corresponding field is not
    ``None`` / empty.
    """

    pattern: Required[str]
    count: Required[int]
    likely_cause: Required[str]
    source_origin: str
    enclosing_function: str
    explanation: str


@dataclass(frozen=True, slots=True)
class RepetitionExplanation:
    """Structured explanation linking a repetition group to Python source."""

    pattern: str  # e.g. "dot f32[128,128]"
    count: int
    source_origin: str | None = None  # e.g. "model.py:36"
    enclosing_function: str | None = None
    likely_cause: str = "unknown"  # "loop_unroll", "repeated_layer", "unknown"
    explanation: str = ""

    def to_dict(self) -> RepetitionExplanationDict:
        """Serialize to a JSON-compatible dict."""
        d: RepetitionExplanationDict = {
            "pattern": self.pattern,
            "count": self.count,
            "likely_cause": self.likely_cause,
        }
        if self.source_origin is not None:
            d["source_origin"] = self.source_origin
        if self.enclosing_function is not None:
            d["enclosing_function"] = self.enclosing_function
        if self.explanation:
            d["explanation"] = self.explanation
        return d


class FocusFactDict(TypedDict, total=False):
    """Shape of ``FocusFact.to_dict()`` output.

    ``kind`` and ``note`` are always present. Optional keys are emitted
    only when the corresponding field is not ``None``.
    """

    kind: Required[str]
    note: Required[str]
    instruction: str
    value: str


@dataclass(frozen=True, slots=True)
class FocusFact:
    """A mechanical observation about the HLO subgraph."""

    kind: str
    note: str
    instruction: str | None = None
    value: str | None = None

    def to_dict(self) -> FocusFactDict:
        """Serialize to a JSON-compatible dict."""
        d: FocusFactDict = {"kind": self.kind, "note": self.note}
        if self.instruction is not None:
            d["instruction"] = self.instruction
        if self.value is not None:
            d["value"] = self.value
        return d


class FocusInstrSummaryDict(TypedDict):
    """Shape of ``dataclasses.asdict(FocusInstrSummary)`` output.

    All fields are always emitted; the ``shapes`` tuple is serialised to
    ``list[str]`` by ``dataclasses.asdict``.
    """

    opcode: str
    count: int
    total_flops: int
    shapes: list[str]


@dataclass(frozen=True, slots=True)
class FocusInstrSummary:
    """Grouped instruction summary for a focus result (Issue 2)."""

    opcode: str
    count: int
    total_flops: int
    shapes: tuple[str, ...] = ()

    def to_dict(self) -> FocusInstrSummaryDict:
        """Serialize to a JSON-compatible dict."""
        return cast(FocusInstrSummaryDict, dataclasses.asdict(self))


class FocusSuggestionDict(TypedDict):
    """Shape of ``FocusSuggestion.to_dict()`` output."""

    priority: int
    pattern: str
    message: str


@dataclass(frozen=True, slots=True)
class FocusSuggestion:
    """A single optimization suggestion."""

    priority: int
    pattern: str
    message: str

    def to_dict(self) -> FocusSuggestionDict:
        """Serialize to a JSON-compatible dict."""
        return {
            "priority": self.priority,
            "pattern": self.pattern,
            "message": self.message,
        }


class FocusResultData(TypedDict, total=False):
    """Shape of ``FocusResult.to_dict()`` output.

    Required keys are always present. Optional keys are emitted only when
    the corresponding field is not ``None`` / empty.
    """

    fixture_name: Required[str]
    target_file: Required[str]
    target_line: Required[int]
    source_text: Required[str]
    total_flops: Required[int]
    total_flops_formatted: Required[str]
    flops_pct: Required[float]
    total_read_bytes: Required[int]
    total_written_bytes: Required[int]
    instructions: Required[list[FocusInstrDict]]
    upstream: Required[list[FocusNeighborDict]]
    downstream: Required[list[FocusNeighborDict]]
    repetition: Required[list[FocusRepetitionDict]]
    facts: Required[list[FocusFactDict]]
    aggregate_bound: str
    aggregate_ai: float
    context: FocusContextDict
    hw_name: str
    instruction_summary: list[FocusInstrSummaryDict]
    suggestions: list[FocusSuggestionDict]
    repetition_explanations: list[RepetitionExplanationDict]


@dataclass(frozen=True, slots=True)
class FocusResult:
    """Result of ``jax-perf focus``."""

    fixture_name: str
    target_file: str
    target_line: int
    source_text: str
    total_flops: int
    total_flops_formatted: str
    flops_pct: float
    aggregate_bound: str | None = None
    aggregate_ai: float | None = None
    total_read_bytes: int = 0
    total_written_bytes: int = 0
    instructions: tuple[FocusInstr, ...] = ()
    upstream: tuple[FocusNeighbor, ...] = ()
    downstream: tuple[FocusNeighbor, ...] = ()
    context: FocusContext | None = None
    repetition: tuple[FocusRepetition, ...] = ()
    facts: tuple[FocusFact, ...] = ()
    hw_name: str | None = None
    instruction_summary: tuple[FocusInstrSummary, ...] = ()
    suggestions: tuple[FocusSuggestion, ...] = ()
    repetition_explanations: tuple[RepetitionExplanation, ...] = ()

    def to_dict(self) -> FocusResultData:
        """Serialize to a JSON-compatible dict."""
        d: FocusResultData = {
            "fixture_name": self.fixture_name,
            "target_file": self.target_file,
            "target_line": self.target_line,
            "source_text": self.source_text,
            "total_flops": self.total_flops,
            "total_flops_formatted": self.total_flops_formatted,
            "flops_pct": self.flops_pct,
            "total_read_bytes": self.total_read_bytes,
            "total_written_bytes": self.total_written_bytes,
            "instructions": [i.to_dict() for i in self.instructions],
            "upstream": [u.to_dict() for u in self.upstream],
            "downstream": [nb.to_dict() for nb in self.downstream],
            "repetition": [r.to_dict() for r in self.repetition],
            "facts": [f.to_dict() for f in self.facts],
        }
        if self.aggregate_bound is not None:
            d["aggregate_bound"] = self.aggregate_bound
        if self.aggregate_ai is not None:
            d["aggregate_ai"] = self.aggregate_ai
        if self.context is not None:
            d["context"] = self.context.to_dict()
        if self.hw_name is not None:
            d["hw_name"] = self.hw_name
        if self.instruction_summary:
            d["instruction_summary"] = [s.to_dict() for s in self.instruction_summary]
        if self.suggestions:
            d["suggestions"] = [s.to_dict() for s in self.suggestions]
        if self.repetition_explanations:
            d["repetition_explanations"] = [re.to_dict() for re in self.repetition_explanations]
        return d
