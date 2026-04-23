"""``jax-perf compare`` -- Compare two benchmark runs."""

from __future__ import annotations

import logging
import statistics
from typing import Any, NoReturn, cast

import typer

from sigma.hlo_analysis.perf import CostLineDict
from sigma.jax_perf.cache import PerfCache, hash_file_content
from sigma.jax_perf.commands.bench._table import build_bench_table_rows, format_bench_table
from sigma.jax_perf.commands.bench.bench import run_bench
from sigma.jax_perf.display import (
    enable_json_mode,
    format_bytes,
    format_flops_short,
    output,
)
from sigma.jax_perf.schema import (
    BenchStats,
    CompareResult,
    CostDiff,
    CostsResultData,
    LineCostChange,
    MultiCompareResult,
    RooflineShift,
)

_format_bytes_short = format_bytes
_format_flops_short = format_flops_short

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Significance threshold for per-line FLOP changes (absolute FLOP minimum
# and relative percentage).  Lines below both thresholds are filtered out.
# ---------------------------------------------------------------------------
_MIN_FLOP_CHANGE_ABS = 1000
_MIN_FLOP_CHANGE_PCT = 5.0
_CV_WARN_THRESHOLD = 10.0  # percent


# ---------------------------------------------------------------------------
# Cost diff computation
# ---------------------------------------------------------------------------


def _pct_change(before: float, after: float) -> float:
    """Compute percentage change from *before* to *after*.

    Returns 0.0 when both are zero.  Returns +/-inf when *before* is zero
    but *after* is not (new/removed entirely).
    """
    if before == 0:
        return 0.0 if after == 0 else float("inf") if after > 0 else float("-inf")
    return ((after - before) / before) * 100.0


def _extract_line_map(
    costs_data: CostsResultData,
) -> dict[tuple[str, int], CostLineDict]:
    """Build ``(file, line) -> line_entry`` map from cached costs data."""
    result: dict[tuple[str, int], CostLineDict] = {}
    for file_group in costs_data["files"]:
        fname = file_group["file"]
        for line_entry in file_group["lines"]:
            key = (fname, line_entry["line"])
            result[key] = line_entry
    return result


def _collect_line_changes(
    before_lines: dict[tuple[str, int], CostLineDict],
    after_lines: dict[tuple[str, int], CostLineDict],
) -> tuple[list[LineCostChange], list[RooflineShift]]:
    """Walk all source-line keys and collect significant changes and roofline shifts."""
    all_keys = sorted(set(before_lines) | set(after_lines))
    line_changes: list[LineCostChange] = []
    roofline_shifts: list[RooflineShift] = []

    for key in all_keys:
        file, line = key
        b_entry: CostLineDict | None = before_lines.get(key)
        a_entry: CostLineDict | None = after_lines.get(key)

        b_flops = b_entry["flops_raw"] if b_entry is not None else 0
        a_flops = a_entry["flops_raw"] if a_entry is not None else 0

        if b_flops == a_flops == 0:
            continue

        pct = _pct_change(b_flops, a_flops)
        abs_change = abs(a_flops - b_flops)

        # Filter noise: only report significant changes
        if abs_change >= _MIN_FLOP_CHANGE_ABS or abs(pct) >= _MIN_FLOP_CHANGE_PCT:
            source_text = (a_entry["source_text"] if a_entry is not None else "") or (
                b_entry["source_text"] if b_entry is not None else ""
            )
            line_changes.append(
                LineCostChange(
                    file=file,
                    line=line,
                    before_flops=b_flops,
                    after_flops=a_flops,
                    change_pct=round(pct, 1),
                    source_text=source_text.rstrip(),
                )
            )

        # Roofline shift detection
        b_bound = b_entry["bound"] if b_entry is not None else None
        a_bound = a_entry["bound"] if a_entry is not None else None
        if b_bound and a_bound and b_bound != a_bound:
            roofline_shifts.append(RooflineShift(file=file, line=line, before_bound=b_bound, after_bound=a_bound))

    # Sort line changes by absolute change descending
    line_changes.sort(key=lambda lc: abs(lc.after_flops - lc.before_flops), reverse=True)
    return line_changes, roofline_shifts


def compute_cost_diff(
    before_costs: CostsResultData,
    after_costs: CostsResultData,
) -> CostDiff:
    """Compute a structured diff between two cached cost profiles."""
    before_summary = before_costs["summary"]
    after_summary = after_costs["summary"]

    before_flops = before_summary["total_flops_raw"]
    after_flops = after_summary["total_flops_raw"]

    before_bytes = before_summary["total_read_bytes"] + before_summary["total_written_bytes"]
    after_bytes = after_summary["total_read_bytes"] + after_summary["total_written_bytes"]

    line_changes, roofline_shifts = _collect_line_changes(
        _extract_line_map(before_costs),
        _extract_line_map(after_costs),
    )

    return CostDiff(
        before_total_flops=before_flops,
        after_total_flops=after_flops,
        flops_change_pct=round(_pct_change(before_flops, after_flops), 1),
        before_total_bytes=before_bytes,
        after_total_bytes=after_bytes,
        bytes_change_pct=round(_pct_change(before_bytes, after_bytes), 1),
        line_changes=tuple(line_changes),
        roofline_shifts=tuple(roofline_shifts),
    )


def _try_load_cost_diff(
    cache: PerfCache,
    before_label: str,
    after_label: str,
) -> CostDiff | None:
    """Attempt to load cached costs for both labels and compute a diff.

    Returns ``None`` if either side is missing.
    """
    before_costs = cache.load_costs(before_label)
    after_costs = cache.load_costs(after_label)
    if before_costs is None or after_costs is None:
        return None
    return compute_cost_diff(before_costs, after_costs)


# ---------------------------------------------------------------------------
# Human output formatting
# ---------------------------------------------------------------------------


def _format_pct(pct: float) -> str:
    """Format a percentage change with sign."""
    import math  # noqa: PLC0415

    if math.isinf(pct) and pct > 0:
        return "+new"
    if math.isinf(pct) and pct < 0:
        return "-removed"
    if abs(pct) < 0.05:  # noqa: PLR2004
        return "="
    sign = "+" if pct > 0 else ""
    return f"{sign}{pct:.0f}%"


def _format_line_change(lc: dict[str, Any]) -> str:
    """Format a single line cost change entry."""
    loc = f"{lc.get('file', '?')}:{lc.get('line', 0)}"
    b = _format_flops_short(lc.get("before_flops", 0))
    a = _format_flops_short(lc.get("after_flops", 0))
    pct = _format_pct(lc.get("change_pct", 0))
    src = lc.get("source_text", "")
    src_part = f"  {src}" if src else ""
    return f"      {loc:<30} {b:>10} -> {a:<10} ({pct}){src_part}"


def _format_cost_diff_human(cd: dict[str, Any]) -> str:
    """Format cost diff section for human output."""
    bf = cd.get("before_total_flops", 0)
    af = cd.get("after_total_flops", 0)
    bb = cd.get("before_total_bytes", 0)
    ab = cd.get("after_total_bytes", 0)

    lines: list[str] = [
        "",
        "  Cost Profile Changes:",
        f"    FLOPs:  {_format_flops_short(bf)} -> {_format_flops_short(af)} ({_format_pct(cd.get('flops_change_pct', 0))})",
        f"    Memory: {_format_bytes_short(bb)} -> {_format_bytes_short(ab)} ({_format_pct(cd.get('bytes_change_pct', 0))})",
    ]

    if lcs := cd.get("line_changes", []):
        lines.extend(("", "    Significant line changes:"))
        lines.extend(_format_line_change(lc) for lc in lcs[:10])

    if rss := cd.get("roofline_shifts", []):
        lines.extend(("", "    Roofline shifts:"))
        for rs in rss:
            f = rs.get("file", "?")
            ln = rs.get("line", 0)
            bb_str = rs.get("before_bound", "?").upper()
            ab_str = rs.get("after_bound", "?").upper()
            lines.append(f"      {f}:{ln:<20} {bb_str} -> {ab_str}")

    return "\n".join(lines)


def _format_compare_human(data: dict[str, Any]) -> str:
    """Human-readable comparison output."""
    before_label = data.get("before_label", "before")
    after_label = data.get("after_label", "after")

    lines: list[str] = [
        f"  {data.get('fixture_name', '?')}: {before_label} vs {after_label}",
        "  " + "-" * 50,
    ]
    before = data.get("before_stats", {})
    after = data.get("after_stats", {})

    lines.extend((
        f"  Before:     {before.get('mean_ms', 0):>8.2f} +/- {before.get('std_ms', 0):.2f} ms",
        f"  After:      {after.get('mean_ms', 0):>8.2f} +/- {after.get('std_ms', 0):.2f} ms",
    ))

    speedup = data.get("speedup")
    if speedup is not None:
        sig = data.get("significant", False)
        p_val = data.get("p_value")
        sig_str = f"significant (p < {p_val:.3f})" if sig and p_val else ("significant" if sig else "not significant")
        mark = "+" if sig else "?"
        lines.append(f"  Speedup:    {speedup:.2f}x  {mark} {sig_str}")

    lines.extend(f"  Warning: {w}" for w in data.get("warnings", []))

    # Cost diff section
    cd = data.get("cost_diff")
    if cd is not None:
        lines.append(_format_cost_diff_human(cd))

    return "\n".join(lines)


def _check_verify_token(
    cache: PerfCache,
    before_data: dict[str, Any],
    after_data: dict[str, Any],
    before_label: str,
    after_label: str,
    before_device: str,
    after_device: str,
    warnings: list[str],
) -> None:
    """Check for verify token and append warning if missing."""
    fixture_name: str = before_data.get("fixture_name", after_data.get("fixture_name", ""))
    if not fixture_name:
        return

    from pathlib import Path  # noqa: PLC0415

    bf = before_data.get("fixture_file", "")
    af = after_data.get("fixture_file", "")
    before_hash = hash_file_content(Path(bf) if bf else None, before_label)
    after_hash = hash_file_content(Path(af) if af else None, after_label)

    device = before_device or after_device or "unknown"
    has_verify = cache.check_verify_token(before_hash, after_hash, device) is not None
    if not has_verify:
        warnings.append(
            "No verify pass token found for this comparison. "
            "Run 'jax-perf verify' to confirm correctness before trusting speedup."
        )


def _stats_from_dict(d: dict[str, Any], times: list[float]) -> BenchStats:
    """Construct BenchStats from a JSON dict, computing missing fields from raw times."""
    mean = d.get("mean_ms", statistics.mean(times) if times else 0.0)
    std = d.get("std_ms", statistics.stdev(times) if len(times) > 1 else 0.0)
    return BenchStats(
        mean_ms=float(mean),
        std_ms=float(std),
        min_ms=float(d.get("min_ms", min(times, default=0.0))),
        max_ms=float(d.get("max_ms", max(times, default=0.0))),
        jit_ms=d.get("jit_ms"),
    )


def _compute_significance(
    before_times: list[float],
    after_times: list[float],
    before_stats: BenchStats,
    after_stats: BenchStats,
    before_mean: float,
    after_mean: float,
) -> tuple[float | None, bool]:
    """Compute statistical significance, returning (p_value, significant)."""
    if len(before_times) < 2 or len(after_times) < 2:  # noqa: PLR2004
        return None, False
    try:
        from scipy.stats import mannwhitneyu  # noqa: PLC0415

        _stat, p_value = mannwhitneyu(before_times, after_times, alternative="two-sided")
        return float(p_value), bool(p_value < 0.05)  # noqa: PLR2004
    except ImportError:
        # Fallback: heuristic based on non-overlapping confidence intervals
        before_std = before_stats.std_ms
        after_std = after_stats.std_ms
        combined_std = (before_std + after_std) / 2
        if combined_std > 0:
            z_approx = abs(before_mean - after_mean) / combined_std
            return None, z_approx > 2.0  # noqa: PLR2004
        return None, False


def _collect_warnings(
    before_data: dict[str, Any],
    after_data: dict[str, Any],
    allow_device_mismatch: bool,
) -> tuple[list[str], str, str]:
    """Collect comparison warnings. Returns (warnings, before_device, after_device)."""
    warnings: list[str] = []

    before_git: dict[str, Any] = before_data.get("git", {})
    after_git: dict[str, Any] = after_data.get("git", {})
    if before_git and after_git:
        if before_git.get("commit") != after_git.get("commit"):
            warnings.append(
                f"Different git commits: {before_git.get('commit', '?')[:8]} vs {after_git.get('commit', '?')[:8]}"
            )
        if before_git.get("dirty") or after_git.get("dirty"):
            warnings.append("One or both benchmarks were from a dirty working tree")

    before_device: str = before_data.get("device", "")
    after_device: str = after_data.get("device", "")
    if before_device and after_device and before_device != after_device and not allow_device_mismatch:
        warnings.append(f"Device mismatch: {before_device} vs {after_device}. Use --allow-device-mismatch to suppress.")

    return warnings, before_device, after_device


def _try_live_cost_diff(
    cache: PerfCache,
    before_fixture: str,
    after_fixture: str,
) -> CostDiff | None:
    """For live comparison, try to run costs on both fixtures and diff.

    Looks for cached costs saved by a prior ``jax-perf costs`` run.
    Falls back to ``None`` if either side lacks cached costs.
    """
    from pathlib import Path  # noqa: PLC0415

    before_name = Path(before_fixture).stem
    after_name = Path(after_fixture).stem
    return _try_load_cost_diff(cache, before_name, after_name)


def _compare_one_fixture(  # noqa: PLR0914
    cache: PerfCache,
    fixture_stem: str,
    label1: str,
    label2: str,
    allow_device_mismatch: bool,
) -> CompareResult | str:
    """Compare two labels within a single fixture scope.

    Returns a ``CompareResult`` on success or an error message string on failure.
    """
    resolved1 = cache.resolve_bench_label(label1, fixture=fixture_stem)
    if resolved1 is None:
        return f"{fixture_stem}: no benchmark matching '{label1}'"

    resolved2 = cache.resolve_bench_label(label2, fixture=fixture_stem)
    if resolved2 is None:
        return f"{fixture_stem}: no benchmark matching '{label2}'"

    raw1 = cache.load_bench(resolved1)
    raw2 = cache.load_bench(resolved2)
    if raw1 is None or raw2 is None:
        return f"{fixture_stem}: failed to load cached benchmark data (stale schema?)"
    before_data: dict[str, Any] = dict(raw1)
    after_data: dict[str, Any] = dict(raw2)

    before_times: list[float] = before_data.get("times_ms", [])
    after_times: list[float] = after_data.get("times_ms", [])
    before_stats = _stats_from_dict(before_data.get("stats", {}), before_times)
    after_stats = _stats_from_dict(after_data.get("stats", {}), after_times)

    before_mean = before_stats.mean_ms
    after_mean = after_stats.mean_ms
    speedup: float | None = before_mean / after_mean if after_mean > 0 else None

    p_value, significant = _compute_significance(
        before_times,
        after_times,
        before_stats,
        after_stats,
        before_mean,
        after_mean,
    )

    warnings_list, _before_device, _after_device = _collect_warnings(
        before_data,
        after_data,
        allow_device_mismatch,
    )

    cost_diff = _try_load_cost_diff(cache, resolved1, resolved2)

    return CompareResult(
        fixture_name=before_data.get("fixture_name", after_data.get("fixture_name", fixture_stem)),
        before_label=resolved1,
        after_label=resolved2,
        before_stats=before_stats,
        after_stats=after_stats,
        speedup=speedup,
        significant=significant,
        p_value=p_value,
        warnings=tuple(warnings_list),
        cost_diff=cost_diff,
    )


_P_VALUE_DISPLAY_THRESHOLD = 0.001


def _format_p_value(pv: float | None) -> str:
    """Format a p-value for display."""
    if pv is None:
        return "n/a"
    return f"<{_P_VALUE_DISPLAY_THRESHOLD}" if pv < _P_VALUE_DISPLAY_THRESHOLD else f"{pv:.3f}"


def _format_multi_compare_human(data: dict[str, Any]) -> str:
    """Human-readable cross-fixture comparison table."""
    before_label = data.get("before_label", "before")
    after_label = data.get("after_label", "after")

    headers = ("Fixture", f"{before_label} (ms)", f"{after_label} (ms)", "Speedup", "p-value")

    # Build row data
    rows: list[tuple[str, str, str, str, str]] = []
    for comp in data.get("comparisons", []):
        b_stats = comp.get("before_stats", {})
        a_stats = comp.get("after_stats", {})
        sp = comp.get("speedup")
        rows.append((
            comp.get("fixture_name", "?"),
            f"{b_stats.get('mean_ms', 0):.3f}",
            f"{a_stats.get('mean_ms', 0):.3f}",
            f"{sp:.2f}x" if sp is not None else "n/a",
            _format_p_value(comp.get("p_value")),
        ))

    # Compute column widths
    all_rows = [headers, *rows]
    widths = [max(len(r[i]) for r in all_rows) for i in range(5)]

    lines: list[str] = []
    sep = " | "

    # Header + separator
    lines.extend((
        sep.join(f"{headers[i]:<{widths[i]}}" for i in range(5)),
        sep.join("-" * widths[i] for i in range(5)),
    ))

    # Data rows
    lines.extend(sep.join(f"{row[i]:<{widths[i]}}" for i in range(5)) for row in rows)

    # Geometric mean speedup
    geo = data.get("geo_mean_speedup")
    if geo is not None:
        lines.extend(("", f"  Geometric mean speedup: {geo:.2f}x"))

    # Errors
    lines.extend(f"  Error: {err}" for err in data.get("errors", []))

    # Per-fixture warnings (condensed)
    for comp in data.get("comparisons", []):
        lines.extend(f"  Warning ({comp.get('fixture_name', '?')}): {w}" for w in comp.get("warnings", []))

    return "\n".join(lines)


def _die_label_not_found(cache: PerfCache, prefix: str) -> NoReturn:
    """Print a rich benchmark table and exit when a label prefix has no match."""
    typer.echo(f"Error: No benchmark matching '{prefix}' found.", err=True)
    typer.echo("", err=True)
    rows = build_bench_table_rows(cache)
    typer.echo(format_bench_table(rows), err=True)
    raise typer.Exit(1)


def compare(  # noqa: PLR0912, PLR0914, PLR0915
    label1: str | None = typer.Argument(None, help="First benchmark label"),
    label2: str | None = typer.Argument(None, help="Second benchmark label"),
    before: str | None = typer.Option(None, "--before", help="Before fixture file"),
    after: str | None = typer.Option(None, "--after", help="After fixture file"),
    fixtures: str | None = typer.Option(
        None, "--fixtures", help="Comma-separated fixture stems for cross-fixture comparison"
    ),
    latest: bool = typer.Option(False, "--latest", help="Compare the two most recent benchmarks"),
    runs: int | None = typer.Option(
        None, "--runs", help="Fixed number of timed runs for live benchmarks (default: adaptive)"
    ),
    allow_device_mismatch: bool = typer.Option(
        False, "--allow-device-mismatch", help="Suppress device mismatch warning"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Compare two benchmark runs with statistical significance testing."""
    if json_output:
        enable_json_mode()
    cache = PerfCache()

    # -----------------------------------------------------------------
    # Cross-fixture comparison mode
    # -----------------------------------------------------------------
    if fixtures is not None:
        if not label1 or not label2:
            typer.echo("Error: --fixtures requires two positional label arguments.", err=True)
            raise typer.Exit(1)
        fixture_stems = [s.strip() for s in fixtures.split(",") if s.strip()]
        if not fixture_stems:
            typer.echo("Error: --fixtures must contain at least one fixture stem.", err=True)
            raise typer.Exit(1)

        comparisons: list[CompareResult] = []
        errors: list[str] = []
        for stem in fixture_stems:
            result = _compare_one_fixture(cache, stem, label1, label2, allow_device_mismatch)
            if isinstance(result, str):
                errors.append(result)
            else:
                comparisons.append(result)

        import math  # noqa: PLC0415

        speedups = [c.speedup for c in comparisons if c.speedup is not None and c.speedup > 0]
        geo_mean: float | None = None
        if speedups:
            geo_mean = round(math.exp(sum(math.log(s) for s in speedups) / len(speedups)), 2)

        multi = MultiCompareResult(
            before_label=label1,
            after_label=label2,
            comparisons=tuple(comparisons),
            geo_mean_speedup=geo_mean,
            errors=tuple(errors),
        )
        output(multi.to_dict(), json_output, _format_multi_compare_human, command="compare")
        return

    cost_diff: CostDiff | None = None

    if latest and not label1 and not label2:
        recent = cache.latest_benchmarks(2)
        if len(recent) < 2:  # noqa: PLR2004
            typer.echo("Error: Need at least 2 saved benchmarks for --latest.", err=True)
            raise typer.Exit(1)
        label1, label2 = recent[1], recent[0]  # older first (before), newer second (after)

    if label1 and label2:
        resolved1 = cache.resolve_bench_label(label1)
        if resolved1 is None:
            _die_label_not_found(cache, label1)

        # Use the fixture from label1 as context for resolving label2,
        # so "compare baseline optimized" resolves both within the same fixture.
        fixture_ctx = resolved1.split("/", 1)[0] if "/" in resolved1 else None
        resolved2 = cache.resolve_bench_label(label2, fixture=fixture_ctx)
        if resolved2 is None:
            # Fall back to global search if fixture-scoped search failed
            resolved2 = cache.resolve_bench_label(label2)
        if resolved2 is None:
            _die_label_not_found(cache, label2)

        raw_before = cache.load_bench(resolved1)
        raw_after = cache.load_bench(resolved2)
        if raw_before is None or raw_after is None:
            typer.echo("Error: Failed to load cached benchmark data (stale schema?).", err=True)
            raise typer.Exit(1)
        before_data: dict[str, Any] = dict(raw_before)
        after_data: dict[str, Any] = dict(raw_after)
        before_label = resolved1
        after_label = resolved2

        # Try to load cached cost data for both labels
        cost_diff = _try_load_cost_diff(cache, resolved1, resolved2)
    elif before and after:
        effective_runs = runs if runs is not None else 0
        try:
            before_data = cast(dict[str, Any], dict(run_bench(before, runs=effective_runs).to_dict()))
            after_data = cast(dict[str, Any], dict(run_bench(after, runs=effective_runs).to_dict()))
        except RuntimeError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc

        from pathlib import Path  # noqa: PLC0415

        before_label = Path(before).stem
        after_label = Path(after).stem

        # For live comparison, try to load cached costs
        cost_diff = _try_live_cost_diff(cache, before, after)
    else:
        typer.echo("Error: Provide two benchmark labels, or --before and --after fixture paths.", err=True)
        raise typer.Exit(1)

    # All branches above either assign before_data/after_data or raise.
    assert before_data is not None
    assert after_data is not None

    # Extract timing data
    before_times: list[float] = before_data.get("times_ms", [])
    after_times: list[float] = after_data.get("times_ms", [])
    before_stats = _stats_from_dict(before_data.get("stats", {}), before_times)
    after_stats = _stats_from_dict(after_data.get("stats", {}), after_times)

    before_mean = before_stats.mean_ms
    after_mean = after_stats.mean_ms

    # Speedup
    speedup: float | None = before_mean / after_mean if after_mean > 0 else None

    # Statistical significance
    p_value, significant = _compute_significance(
        before_times,
        after_times,
        before_stats,
        after_stats,
        before_mean,
        after_mean,
    )

    # Warnings
    warnings, before_device, after_device = _collect_warnings(before_data, after_data, allow_device_mismatch)

    # CV warnings
    for label_name, stats in ((before_label, before_stats), (after_label, after_stats)):
        cv = (stats.std_ms / stats.mean_ms * 100) if stats.mean_ms > 0 else 0.0
        if cv > _CV_WARN_THRESHOLD:
            warnings.append(
                f"high variance in '{label_name}' (CV={cv:.1f}%) — consider re-running with more iterations"
            )

    # Check for verify token
    _check_verify_token(
        cache,
        before_data,
        after_data,
        before_label,
        after_label,
        before_device,
        after_device,
        warnings,
    )

    compare_result = CompareResult(
        fixture_name=before_data.get("fixture_name", after_data.get("fixture_name", "?")),
        before_label=before_label,
        after_label=after_label,
        before_stats=before_stats,
        after_stats=after_stats,
        speedup=speedup,
        significant=significant,
        p_value=p_value,
        warnings=tuple(warnings),
        cost_diff=cost_diff,
    )

    output(compare_result.to_dict(), json_output, _format_compare_human, command="compare")
