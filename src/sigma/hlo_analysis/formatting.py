"""Human-readable output formatting for hlo-analysis results."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sigma.hlo_analysis.perf._numeric import pct
from sigma.hlo_analysis.perf.profiler import profile_module, top_opcodes_by_flops

if TYPE_CHECKING:
    from sigma.hlo_analysis._types import ExtractionResult
    from sigma.hlo_analysis.perf._types import ModuleProfile
    from sigma.hlo_analysis.perf.cost.models import FunctionCostProfile, LineCost, OpCost


# ---------------------------------------------------------------------------
# FLOP formatting
# ---------------------------------------------------------------------------

_FLOP_UNITS: tuple[tuple[float, str], ...] = (
    (1e15, "PFLOP"),
    (1e12, "TFLOP"),
    (1e9, "GFLOP"),
    (1e6, "MFLOP"),
    (1e3, "KFLOP"),
)


def format_flops(flops: int) -> str:
    """Format a FLOP count into a human-readable string.

    Examples::

        >>> format_flops(1_200_000_000)
        '1.2 GFLOP'
        >>> format_flops(500)
        '500 FLOP'
        >>> format_flops(0)
        '0 FLOP'
    """
    if flops == 0:
        return "0 FLOP"
    for threshold, unit in _FLOP_UNITS:
        if flops >= threshold:
            value = flops / threshold
            # Use integer display when there is no fractional part
            if flops % int(threshold) == 0:
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
    return f"{flops} FLOP"


# ---------------------------------------------------------------------------
# Line annotation
# ---------------------------------------------------------------------------

#: Minimum CPU % to include in annotation output.
CPU_PCT_DISPLAY_THRESHOLD: float = 0.5


def format_line_annotation(view: LineCost) -> str:
    """Format a :class:`LineCost` as an inline annotation comment.

    Parameters
    ----------
    view : LineCost
        The per-line cost view to format.

    Returns
    -------
    str
        Annotation string of the form ``# <<< COST: ...``.
    """
    parts: list[str] = []

    if view.total_flops > 0:
        parts.append(f"{format_flops(view.total_flops)} ({view.flops_pct:.0f}%)")

    if view.cpu_percent is not None and view.cpu_percent > CPU_PCT_DISPLAY_THRESHOLD:
        parts.append(f"CPU: {view.cpu_percent:.1f}%")

    if view.op_types:
        parts.append(" | ".join(view.op_types[:2]))

    if view.shape_summary:
        parts.append(view.shape_summary)

    return f"# <<< COST: {' | '.join(parts)}"


# ---------------------------------------------------------------------------
# Shape summary
# ---------------------------------------------------------------------------


def format_shape_summary(ops: tuple[OpCost, ...], max_ops: int = 1) -> str | None:
    """Build a compact shape string from the most expensive op(s).

    Example output: ``"f32[64x128]@f32[128x256]->f32[64x256]"``

    Parameters
    ----------
        ops: Tuple of :class:`OpCost` instances.
        max_ops: Number of ops to include.

    Returns
    -------
        Shape summary string or ``None`` if no shapes available.
    """
    if not ops:
        return None

    # For the common case (max_ops=1) avoid sorting the full tuple.
    candidates = (
        [max(ops, key=lambda o: o.flops)]
        if max_ops == 1
        else sorted(ops, key=lambda o: o.flops, reverse=True)[:max_ops]
    )
    for op in candidates:
        if op.operand_shapes:
            inputs = "@".join(str(s) for s in op.operand_shapes[:2])
            return f"{inputs}->{op.result_shape}"
    return None


# ---------------------------------------------------------------------------
# Line cost table
# ---------------------------------------------------------------------------

_LINE_SEP = "-" * 72


def format_line_costs(profile: FunctionCostProfile, top_n: int = 20) -> str:
    """Format an annotated source view of per-line costs.

    Parameters
    ----------
        profile: The function cost profile.
        top_n: Maximum number of lines to show.

    Returns
    -------
        Formatted multi-line string.
    """
    lines: list[str] = [
        f"  {profile.function_name}",
        f"  {_LINE_SEP}",
    ]

    for lc in profile.top_lines(top_n):
        flops_s = format_flops(lc.total_flops)
        ops_s = ", ".join(lc.op_types[:3])
        shape_s = f"  {lc.shape_summary}" if lc.shape_summary else ""
        src = lc.source_text[:60].rstrip() if lc.source_text else ""
        dtype_s = ",".join(lc.dtypes) if lc.dtypes else ""
        split_parts: list[str] = []
        if lc.compute_flops > 0:
            split_parts.append(f"compute:{format_flops(lc.compute_flops)}")
        if lc.movement_ops > 0:
            split_parts.append(f"move:{lc.movement_ops} ops")
        split_s = " ".join(split_parts)
        lines.append(
            f"  {lc.line:>5} | {src:<60}"
            f"  {flops_s:>12}  {lc.flops_pct:>5.1f}%"
            f"  {dtype_s:<8}"
            f"  {ops_s}{shape_s}" + (f"  [{split_s}]" if split_s else "")
        )

    lines.extend((
        f"  {_LINE_SEP}",
        (
            f"  Total: {format_flops(profile.total_flops)}"
            f"    Source-mapped: {profile.source_mapped_pct:.0f}% of ops"
            f" ({profile.flops_mapped_pct:.0f}% of FLOPs)"
        ),
    ))
    if profile.measured_time_ms is not None:
        lines.append(f"  Time: {profile.measured_time_ms:.2f} ms")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# HLO summary
# ---------------------------------------------------------------------------

_SUMMARY_SEP = "-" * 40


def format_hlo_summary(extraction: ExtractionResult, profile: ModuleProfile | None = None) -> str:
    """Format a summary view of an extracted HLO module.

    Shows op count, total FLOPs, and op type breakdown.

    Parameters
    ----------
        extraction: The extraction result.
        profile: Pre-computed :class:`ModuleProfile`.  When ``None``, the
            module is profiled here as a fallback.

    Returns
    -------
        Formatted multi-line string.
    """
    pair = extraction.best_module_and_text()
    module = pair[0] if pair is not None else None
    stage = "compiled HLO" if extraction.post_opt_module else "StableHLO"

    lines: list[str] = [
        f"  {extraction.function_name} ({stage})",
        f"  {_SUMMARY_SEP}",
    ]

    if module is None:
        lines.append("  No module available.")
        return "\n".join(lines)

    if profile is None:
        profile = profile_module(module)

    aggregates = top_opcodes_by_flops(profile)
    fusion_count = next((a.count for a in aggregates if a.opcode == "fusion"), 0)

    lines.extend((
        f"  Total ops: {module.instruction_count}    FLOPs: {format_flops(profile.total_flops)}    Fusions: {fusion_count}",
        "",
        "  Op breakdown:",
    ))

    for agg in aggregates[:15]:
        flops_pct = pct(agg.total_flops, profile.total_flops)
        lines.append(f"    {agg.opcode:<20} {agg.count:>4}    {format_flops(agg.total_flops):>12}  ({flops_pct:.1f}%)")

    return "\n".join(lines)
