"""Profiler-overlay merging for HLO cost attribution.

Combines Python profiler hotspot data with HLO-level cost profiles to
produce a unified per-line view with wall-time, CPU%, and diagnostic
classification.
"""

from __future__ import annotations

import dataclasses
from typing import Required, TypedDict

from sigma.hlo_analysis.perf._numeric import pct
from sigma.hlo_analysis.perf.cost.models import DiagnosticSignal, FunctionCostProfile, LineCost
from sigma.pyscope.models import Hotspot

# ---------------------------------------------------------------------------
# ProfilerHotspot TypedDict — function-parameter shape for overlay_profiler
# ---------------------------------------------------------------------------


class ProfilerHotspot(TypedDict, total=False):
    """Expected shape of profiler hotspot dicts passed to :func:`overlay_profiler`."""

    line: Required[int]
    cpu_pct: float
    memory_mb: float


# ---------------------------------------------------------------------------
# Thresholds for diagnostic classification
# ---------------------------------------------------------------------------

_HIGH_TIME_MS = 0.5
_LOW_FLOPS = 1000
_LOW_CPU_PCT = 30.0
_HIGH_CPU_PCT = 50.0
_HIGH_FLOPS_PCT = 5.0  # percentage of total module FLOPs


def _classify_diagnostic(
    wall_time_ms: float | None,
    cpu_percent: float | None,
    flops: int,
    total_flops: int,
    read_bytes: int,
    write_bytes: int,
) -> DiagnosticSignal:
    """Classify a source line's performance characteristics."""
    if wall_time_ms is None:
        # No profiler timing -- can't classify
        return None

    has_high_time = wall_time_ms >= _HIGH_TIME_MS
    has_flops = flops > _LOW_FLOPS
    flops_pct = pct(flops, total_flops)
    has_significant_flops = flops_pct >= _HIGH_FLOPS_PCT
    has_high_cpu = cpu_percent is not None and cpu_percent >= _HIGH_CPU_PCT
    has_low_cpu = cpu_percent is not None and cpu_percent < _LOW_CPU_PCT

    if has_high_time and not has_flops:
        # High wall time but no/low FLOPs
        if has_low_cpu and (read_bytes > 0 or write_bytes > 0):
            return "transfer_stall"
        return "python_overhead"

    if has_significant_flops and has_high_time:
        return "compute_hotspot"

    if has_flops and has_high_time and has_high_cpu:
        return "efficient"

    return None


def _build_unified_line(
    line_num: int,
    cost: LineCost | None,
    prof: Hotspot | None,
    total_flops: int,
) -> LineCost:
    """Build a single :class:`LineCost` from in-memory cost and profiler data."""
    wall_time_ms: float | None = prof.time_ms if prof is not None and prof.time_ms > 0 else None
    cpu_pct: float | None = prof.cpu_percent if prof is not None else None

    baseline = cost if cost is not None else LineCost(file="", line=line_num)
    flops = baseline.total_flops
    read_bytes = baseline.read_bytes
    written_bytes = baseline.written_bytes

    return dataclasses.replace(
        baseline,
        line=line_num,
        wall_time_ms=wall_time_ms,
        cpu_percent=cpu_pct,
        diagnostic=_classify_diagnostic(
            wall_time_ms,
            cpu_pct,
            flops,
            total_flops,
            read_bytes,
            written_bytes,
        ),
    )


def overlay_profiler(
    profile: FunctionCostProfile,
    hotspots: list[ProfilerHotspot] | None = None,
    file_filter: str | None = None,
) -> dict[int, LineCost]:
    """Overlay profiler data onto HLO cost attribution.

    Converts a :class:`FunctionCostProfile` to a per-line :class:`LineCost`
    dict, optionally merging profiler hotspot data (cpu_pct, memory_mb).

    Args:
        profile: The function cost profile.
        hotspots: Optional list of profiler hotspot dicts with at least ``"line"``.
        file_filter: Optional substring to filter file paths.

    Returns
    -------
        Mapping from line number to :class:`LineCost` with profiler fields
        populated where hotspot data is available.
    """
    result: dict[int, LineCost] = {
        lc.line: lc for lc in profile.line_costs if not file_filter or file_filter in lc.file
    }

    if not hotspots:
        return result

    for hs in hotspots:
        hs_line = hs["line"]
        if hs_line <= 0:
            continue

        hs_cpu: float | None = hs.get("cpu_pct")
        hs_mem: float | None = hs.get("memory_mb")

        existing = result.get(hs_line)
        if existing is not None:
            result[hs_line] = dataclasses.replace(existing, cpu_percent=hs_cpu, memory_mb=hs_mem)
        else:
            result[hs_line] = LineCost(
                file="",
                line=hs_line,
                op_types=(),
                cpu_percent=hs_cpu,
                memory_mb=hs_mem,
            )

    return result


def merge_unified(
    hotspots: list[Hotspot],
    profile: FunctionCostProfile,
) -> list[LineCost]:
    """Merge Python profiler hotspots with HLO cost attribution into a unified view.

    Takes in-memory types directly — no serialization round-trip required.
    The TypedDict boundary is confined to :mod:`sigma.jax_perf.cache`.

    Args:
        hotspots: Typed :class:`~sigma.pyscope.models.Hotspot` instances from
            the Python profiler.
        profile: The :class:`FunctionCostProfile` produced by
            :func:`~sigma.hlo_analysis.perf.cost.attribute_cost` (or
            reconstructed from the cache by
            :func:`~sigma.jax_perf.cache.PerfCache.load_cost_profile`).

    Returns
    -------
        Sorted list of :class:`LineCost` (highest wall time first, lines
        without timing at the end).
    """
    # Build a lookup from the cost profile: line -> LineCost
    cost_by_line: dict[int, LineCost] = {lc.line: lc for lc in profile.line_costs if lc.line > 0}
    total_flops = profile.total_flops

    # Build a lookup from profiler hotspots: line -> Hotspot
    prof_by_line: dict[int, Hotspot] = {hs.line: hs for hs in hotspots if hs.line > 0}

    # Union of all lines from both sources
    results: list[LineCost] = [
        _build_unified_line(
            ln,
            cost_by_line.get(ln),
            prof_by_line.get(ln),
            total_flops,
        )
        for ln in set(cost_by_line) | set(prof_by_line)
    ]

    # Sort by wall time descending (lines without timing at the end)
    results.sort(key=lambda u: (u.wall_time_ms is not None, u.wall_time_ms or 0), reverse=True)
    return results
