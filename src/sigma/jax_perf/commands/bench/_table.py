"""Bench table builders shared by ``bench`` and ``compare`` commands."""

from __future__ import annotations

import time
from typing import Any

from sigma.jax_perf.cache import PerfCache
from sigma.jax_perf.display import print_table

_TABLE_COLUMNS = ["label", "fixture", "mean_std", "git", "age"]
_TABLE_HEADERS = ["Label", "Fixture", "Mean +/- Std", "Git Commit", "Age"]
_TABLE_ALIGN: dict[str, str] = {"mean_std": ">", "age": ">"}

_AGE_MULTIPLIERS = {"m": 60, "h": 3600, "d": 86400, "w": 604800}


def _format_age(seconds: float) -> str:
    """Format an age in seconds as a human-readable string."""
    if seconds < _AGE_MULTIPLIERS["h"]:
        return f"{int(seconds / _AGE_MULTIPLIERS['m'])}m ago"
    if seconds < _AGE_MULTIPLIERS["d"]:
        return f"{int(seconds / _AGE_MULTIPLIERS['h'])}h ago"
    return f"{int(seconds / _AGE_MULTIPLIERS['d'])}d ago"


def build_bench_table_rows(cache: PerfCache) -> list[dict[str, Any]]:
    """Build table rows from all saved benchmarks, sorted by recency.

    Each row has keys: ``label``, ``fixture``, ``mean_std``, ``git``, ``age``,
    ``timestamp`` (unix float, for sorting / JSON consumers),
    ``scoped_label`` (``fixture_stem/label`` for programmatic access).
    """
    scoped_labels = cache.list_benchmarks()
    rows: list[dict[str, Any]] = []
    now = time.time()
    for scoped_label in scoped_labels:
        raw = cache.load_bench(scoped_label)
        if raw is None:
            continue
        data: dict[str, Any] = dict(raw)
        stats = data.get("stats", {})
        git = data.get("git", {})
        ts: float = data.get("timestamp", 0)

        commit_str = git.get("commit", "???")[:8]
        if git.get("dirty"):
            commit_str += " (dirty)"

        mean = stats.get("mean_ms", 0)
        std = stats.get("std_ms", 0)

        # Extract bare label and fixture from scoped label
        if "/" in scoped_label:
            fixture_stem, bare_label = scoped_label.split("/", 1)
        else:
            fixture_stem = "?"
            bare_label = scoped_label

        rows.append({
            "label": bare_label,
            "fixture": fixture_stem,
            "mean_std": f"{mean:.2f} +/- {std:.2f} ms",
            "git": commit_str,
            "age": _format_age(now - ts),
            "timestamp": ts,
            "scoped_label": scoped_label,
        })

    rows.sort(key=lambda r: r["timestamp"], reverse=True)
    return rows


def format_bench_table(rows: list[dict[str, Any]]) -> str:
    """Format benchmark rows as a human-readable table."""
    if not rows:
        return "(no saved benchmarks)"
    display_rows = [{k: v for k, v in r.items() if k not in {"timestamp", "scoped_label"}} for r in rows]
    return print_table(
        display_rows,
        columns=_TABLE_COLUMNS,
        headers=_TABLE_HEADERS,
        align=_TABLE_ALIGN,
    )
