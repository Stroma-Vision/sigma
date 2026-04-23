"""Human-readable formatting helpers for ``jax-perf profile`` output.

These helpers accept the strongly-typed ``ProfileResultData`` dict
produced by ``ProfileResult.to_dict()`` and use required-key access
against the ``HotspotGroupDict`` / ``FilterStatsDict`` schemas rather
than defensive ``.get`` fallbacks.
"""

from __future__ import annotations

from typing import Literal

from sigma.jax_perf.schema import ProfileResultData
from sigma.pyscope.types import FilterStatsDict, HotspotGroupDict

__all__ = ["format_grouped_section"]

_FilterCounterKey = Literal[
    "filtered_wrapper",
    "filtered_setup_method",
    "filtered_memory_only",
    "filtered_module_level",
    "filtered_no_file_line",
]

# Ordered ``(stats key, display label)`` pairs rendered by ``_format_filter_stats_summary``.
# A single table drives the summary so every counter uses the same iteration rule
# and ordering is declarative (not hidden in the function body).
_FILTER_COUNTERS: tuple[tuple[_FilterCounterKey, str], ...] = (
    ("filtered_wrapper", "wrappers"),
    ("filtered_setup_method", "setup methods"),
    ("filtered_memory_only", "memory-only"),
    ("filtered_module_level", "module-level"),
    ("filtered_no_file_line", "no-file-or-line"),
)


def _format_grouped_hotspot(group: HotspotGroupDict) -> list[str]:
    """Render a single hotspot group as a list of human-readable lines."""
    func = group["function"]
    lines: list[str] = ["", f"  {func['qualified_name']}"]

    cls = group["class_context"]
    if cls is not None:
        bases = cls["base_classes"]
        bases_str = f"({', '.join(bases)})" if bases else ""
        lines.append(f"    class: {cls['name']}{bases_str}")

    if callers := group["callers"]:
        names = ", ".join(c["qualified_name"] for c in callers)
        lines.append(f"    callers: {names}")
    if callees := group["callees"]:
        names = ", ".join(c["qualified_name"] for c in callees)
        lines.append(f"    callees: {names}")

    lines.append(f"    total: {group['total_cpu_percent']:.1f}% CPU, {group['total_memory_mb']:.1f} MB")

    if rendered := group["annotated_source_rendered"]:
        indented = "\n".join(f"    {line}" for line in rendered.splitlines())
        lines.extend(("", indented))
    return lines


def _format_filter_stats_summary(stats: FilterStatsDict) -> str | None:
    """Return a one-line filter summary, or ``None`` if every counter is zero."""
    parts = [f"{n} {label}" for key, label in _FILTER_COUNTERS if (n := stats[key])]
    return f"  Filtered: {', '.join(parts)}" if parts else None


def format_grouped_section(data: ProfileResultData) -> list[str]:
    """Render the grouped-hotspots section, footer, and filter summary."""
    out: list[str] = []
    if groups := data.get("hotspot_groups") or ():
        out.extend(("", "  Grouped hotspots:"))
        for group in groups:
            out.extend(_format_grouped_hotspot(group))

    if ungrouped := data.get("ungrouped_hotspots") or ():
        locations = ", ".join(f"{u.get('file', '?')}:{u.get('line', '?')}" for u in ungrouped)
        out.extend(("", f"  Ungrouped: {locations}"))

    filter_stats = data.get("filter_stats")
    if filter_stats is not None:
        summary_line = _format_filter_stats_summary(filter_stats)
        if summary_line is not None:
            out.extend(("", summary_line))
    return out
