"""Data models for HLO cost attribution.

Types produced by :mod:`sigma.hlo_analysis.perf.cost` that map HLO-level
costs (FLOPs, memory bytes, fusion groupings) back to source lines.
Optional profiler-overlay fields (wall_time_ms, cpu_percent, memory_mb)
and roofline fields allow the same type to express HLO-only or merged views.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sigma.hlo_analysis._types import SourceLocation
from sigma.hlo_analysis.perf._numeric import check_finite, safe_div
from sigma.hlo_analysis.perf.roofline import LineRooflineBound
from sigma.hlo_grammar import HloShape, Opcode
from sigma.hlo_grammar._taxonomy import InstrCategory


@dataclass(frozen=True, slots=True)
class OpCost:
    """Cost of a single HLO operation mapped to a source line."""

    op_name: str
    opcode: Opcode  # e.g. Opcode.DOT, Opcode.REDUCE, Opcode.ADD
    flops: int
    operand_shapes: tuple[HloShape, ...]  # operand shapes; stringify only at display/JSON boundaries
    result_shape: str
    source: SourceLocation | None  # None when instruction has no source-location metadata
    dtype: str | None = None  # None when the instruction shape lacks an element type (token, tuple, etc.)
    category: InstrCategory | None = None  # None when the opcode does not map to any recognized InstrCategory
    read_bytes: int = 0  # naive read bytes
    written_bytes: int = 0  # naive written bytes
    effective_read_bytes: int | None = None  # None when no fusion discount applies
    effective_written_bytes: int | None = None  # None when no fusion discount applies
    fusion_name: str | None = None  # None when the instruction is not inside a fusion computation


@dataclass(frozen=True, slots=True)
class FusionGroup:
    """Summary of ops from a single fusion contributing to a source line."""

    name: str
    kind: str
    compute_flops: int
    elementwise_flops: int
    movement_ops: int
    compute_ops: int = 0
    elementwise_ops: int = 0


#: Diagnostic signal classifying each source line's performance characteristics.
type DiagnosticSignal = Literal["python_overhead", "efficient", "transfer_stall", "compute_hotspot"] | None


@dataclass(frozen=True, slots=True)
class LineCost:
    """Unified per-line view combining HLO cost attribution with optional profiler overlay.

    Identification fields (file, line, source_text) are always populated.
    HLO cost fields are populated by :func:`~sigma.hlo_analysis.perf.cost.attribute_cost`.
    Profiler overlay fields (wall_time_ms, cpu_percent, memory_mb) and roofline
    fields are populated by :func:`~sigma.hlo_analysis.perf.cost.overlay_profiler`
    or :func:`~sigma.hlo_analysis.perf.cost.merge_unified`.
    """

    file: str
    line: int
    source_text: str = ""
    # HLO cost
    total_flops: int = 0
    flops_pct: float = 0.0  # percentage of total module FLOPs
    # unique opcodes contributing; empty tuple when line has no HLO ops (profiler-only)
    op_types: tuple[Opcode, ...] = ()
    ops: tuple[OpCost, ...] = ()  # individual op details
    shape_summary: str | None = None  # None when no op has resolved operand shapes
    dtypes: tuple[str, ...] = ()  # unique dtypes across ops on this line
    compute_flops: int = 0  # FLOPs from compute ops (linalg, reduction, elementwise, normalization)
    movement_ops: int = 0  # count of data movement ops (transpose, broadcast, gather, etc.)
    read_bytes: int = 0  # total naive read bytes across ops on this line
    written_bytes: int = 0  # total naive written bytes
    effective_read_bytes: int | None = None  # None when no fusion discount applies
    effective_written_bytes: int | None = None  # None when no fusion discount applies
    fusion_groups: tuple[FusionGroup, ...] = ()  # per-fusion breakdown for ops on this line
    # Profiler overlay
    wall_time_ms: float | None = None  # None when no profiler overlay has been applied to this line
    cpu_percent: float | None = None  # None when no profiler overlay has been applied to this line
    memory_mb: float | None = None  # None when no profiler overlay has been applied to this line
    # Roofline
    roofline: LineRooflineBound | None = None  # None when no hardware spec was provided
    arithmetic_intensity: float | None = None  # None when no hardware spec was provided, or total bytes is zero
    utilization_pct: float | None = None  # None when no hardware spec was provided
    # Diagnostic classification
    diagnostic: DiagnosticSignal = None

    def __post_init__(self) -> None:
        """Validate that ratio fields are finite at construction."""
        check_finite(self.flops_pct, field="flops_pct")
        if self.arithmetic_intensity is not None:
            check_finite(self.arithmetic_intensity, field="arithmetic_intensity")
        if self.utilization_pct is not None:
            check_finite(self.utilization_pct, field="utilization_pct")


@dataclass(frozen=True, slots=True)
class FunctionCostProfile:
    """Cost profile for a single JIT-compiled function."""

    function_name: str
    total_flops: int
    measured_time_ms: float | None  # None when no measured wall-clock time is available
    line_costs: tuple[LineCost, ...]  # sorted by flops descending
    source_mapped_pct: float  # % of non-structural ops with source locations
    flops_mapped_pct: float = 100.0  # % of total FLOPs with source locations
    unmapped_op_count: int = 0  # instructions not mapped to any source line
    unmapped_read_bytes: int = 0  # read bytes from unmapped instructions
    unmapped_written_bytes: int = 0  # written bytes from unmapped instructions

    def __post_init__(self) -> None:
        """Validate that ratio fields are finite at construction."""
        check_finite(self.source_mapped_pct, field="source_mapped_pct")
        check_finite(self.flops_mapped_pct, field="flops_mapped_pct")

    def top_lines(self, n: int = 10) -> tuple[LineCost, ...]:
        """Return the top *n* most expensive lines."""
        return self.line_costs[:n]

    @property
    def flops_per_ms(self) -> float | None:
        """Throughput estimate (FLOPs / ms), or None if no timing."""
        if self.measured_time_ms is None or self.measured_time_ms <= 0:
            return None
        return safe_div(float(self.total_flops), self.measured_time_ms, on_zero=None)
