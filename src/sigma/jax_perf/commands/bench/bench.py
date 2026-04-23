"""``jax-perf bench`` -- Run a microbenchmark with JIT warmup."""

from __future__ import annotations

import dataclasses
import fnmatch
import re
import statistics
import time
from datetime import UTC, datetime
from typing import Any

import typer

from sigma.jax_perf.cache import PerfCache, load_fixture
from sigma.jax_perf.commands.bench._table import _AGE_MULTIPLIERS, build_bench_table_rows, format_bench_table
from sigma.jax_perf.display import enable_json_mode, output
from sigma.jax_perf.schema import BenchResult, BenchStats
from sigma.jax_perf.utils import block_until_ready

_ADAPTIVE_BATCH_SIZE = 10
_ADAPTIVE_MAX_RUNS = 200
_ADAPTIVE_CV_TARGET = 0.05  # 5%

_AGE_PATTERN = re.compile(r"^(\d+)\s*(m|h|d|w)$")


def _parse_age(spec: str) -> float:
    """Parse a human age string like ``7d``, ``24h``, ``2w`` into seconds."""
    m = _AGE_PATTERN.match(spec.strip().lower())
    if not m:
        msg = f"Invalid age format '{spec}'. Use e.g. 7d, 24h, 2w, 30m."
        raise typer.BadParameter(msg)
    return int(m.group(1)) * _AGE_MULTIPLIERS[m.group(2)]


def _format_bench_human(data: dict[str, Any]) -> str:
    """Human-readable benchmark output."""
    name = data.get("fixture_name", "?")
    n_runs = data.get("n_runs", "?")
    warmup = data.get("warmup", "?")
    lines: list[str] = [
        f"  {name}  ({n_runs} runs, {warmup} warmup)",
        "  " + "-" * 40,
    ]
    stats = data.get("stats", {})
    lines.extend((
        f"  Mean:    {stats.get('mean_ms', 0):>8.2f} ms",
        f"  Std:     {stats.get('std_ms', 0):>8.2f} ms",
        f"  CV:      {stats.get('cv_pct', 0):>7.1f} %",
        f"  Min:     {stats.get('min_ms', 0):>8.2f} ms",
        f"  Max:     {stats.get('max_ms', 0):>8.2f} ms",
    ))
    jit_ms = stats.get("jit_ms")
    if jit_ms is not None:
        lines.append(f"  JIT:     {jit_ms:>8.2f} ms  (first call)")

    if saved := data.get("saved_to"):
        lines.extend(("", f"  Saved: {saved}"))

    return "\n".join(lines)


def run_bench(fixture_path: str, warmup: int = 3, runs: int = 10) -> BenchResult:
    """Run a benchmark and return a typed result without saving or printing.

    This is the reusable core used by both ``bench()`` and ``compare --before/--after``.
    """
    fx = load_fixture(fixture_path)

    try:
        import jax  # noqa: PLC0415
    except ImportError as exc:
        msg = "JAX is not installed. Install with: pip install jax[cpu]"
        raise RuntimeError(msg) from exc

    jit_kw: dict[str, Any] = {}
    if fx.static_argnums is not None:
        jit_kw["static_argnums"] = fx.static_argnums
    jitted = jax.jit(fx.fn, **jit_kw)

    # First call = JIT compilation
    jit_start = time.perf_counter()
    result = jitted(*fx.args, **fx.kwargs)
    block_until_ready(result)
    jit_ms = (time.perf_counter() - jit_start) * 1000

    # Warmup runs (beyond first)
    for _ in range(warmup - 1):
        result = jitted(*fx.args, **fx.kwargs)
        block_until_ready(result)

    # Timed runs
    times_ms: list[float] = []
    if runs > 0:
        for _ in range(runs):
            start = time.perf_counter()
            result = jitted(*fx.args, **fx.kwargs)
            block_until_ready(result)
            times_ms.append((time.perf_counter() - start) * 1000)
    else:
        # Adaptive mode: run in batches until CV < target or max reached
        while len(times_ms) < _ADAPTIVE_MAX_RUNS:
            for _ in range(_ADAPTIVE_BATCH_SIZE):
                start = time.perf_counter()
                result = jitted(*fx.args, **fx.kwargs)
                block_until_ready(result)
                times_ms.append((time.perf_counter() - start) * 1000)
            if len(times_ms) >= 2 * _ADAPTIVE_BATCH_SIZE:
                mean = statistics.mean(times_ms)
                if mean > 0 and statistics.stdev(times_ms) / mean < _ADAPTIVE_CV_TARGET:
                    break

    mean_ms = statistics.mean(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0

    return BenchResult(
        fixture_name=fx.name,
        fixture_file=str(fx.path) if fx.path else fixture_path,
        n_runs=len(times_ms),
        warmup=warmup,
        times_ms=tuple(times_ms),
        stats=BenchStats(mean_ms=mean_ms, std_ms=std_ms, min_ms=min(times_ms), max_ms=max(times_ms), jit_ms=jit_ms),
        git=PerfCache.git_stamp(),
    )


def _matches_clean_filter(
    cache: PerfCache, scoped_label: str, label_pattern: str | None, age_threshold: float | None, now: float
) -> bool:
    """Return ``True`` if *scoped_label* matches the clean filters.

    The *label_pattern* is matched against both the bare label and the
    scoped ``fixture/label`` form so patterns like ``exp_*`` match bare
    labels while ``fpi_large/*`` matches within a fixture.
    """
    bare = scoped_label.split("/", 1)[1] if "/" in scoped_label else scoped_label
    if label_pattern and not fnmatch.fnmatch(bare, label_pattern) and not fnmatch.fnmatch(scoped_label, label_pattern):
        return False
    if age_threshold is not None:
        raw = cache.load_bench(scoped_label)
        if raw is None:
            return False
        data: dict[str, Any] = dict(raw)
        if (now - data.get("timestamp", 0)) < age_threshold:
            return False
    return True


def _handle_clean(
    label_pattern: str | None,
    older_than: str | None,
    force: bool,
    json_output: bool,
) -> None:
    """Filter and delete saved benchmarks."""
    if not label_pattern and not older_than:
        typer.echo("Error: --clean requires --label <pattern> and/or --older-than <age>.", err=True)
        raise typer.Exit(1)

    cache = PerfCache()
    age_threshold = _parse_age(older_than) if older_than else None
    now = time.time()
    to_delete = [
        lbl for lbl in cache.list_benchmarks() if _matches_clean_filter(cache, lbl, label_pattern, age_threshold, now)
    ]

    if not to_delete:
        result: dict[str, Any] = {"deleted": [], "count": 0, "message": "No benchmarks matched."}
        output(result, json_output, lambda d: d["message"])
        return

    if not force and not json_output:
        typer.echo(f"Will delete {len(to_delete)} benchmark(s):")
        for lbl in to_delete:
            typer.echo(f"  {lbl}")
        if not typer.confirm("Continue?"):
            raise typer.Abort

    deleted = [lbl for lbl in to_delete if cache.delete_bench(lbl)]
    result = {"deleted": deleted, "count": len(deleted)}
    output(result, json_output, lambda d: f"Deleted {d['count']} benchmark(s).")


def bench(
    fixture: str | None = typer.Argument(None, help="Path to fixture file"),
    warmup: int = typer.Option(3, "--warmup", help="Number of warmup runs"),
    runs: int | None = typer.Option(
        None, "--runs", help="Fixed number of timed runs (default: adaptive until CV < 5%%)"
    ),
    label: str | None = typer.Option(None, "--label", help="Label for saving (or glob pattern with --clean)"),
    save: bool = typer.Option(False, "--save", help="Save results to .jax-perf/"),
    list_benches: bool = typer.Option(False, "--list", help="List all saved benchmarks"),
    clean: bool = typer.Option(False, "--clean", help="Remove saved benchmarks"),
    older_than: str | None = typer.Option(None, "--older-than", help="Age threshold for --clean (e.g. 7d, 24h, 2w)"),
    force: bool = typer.Option(False, "--force", help="Skip confirmation for --clean"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Run a microbenchmark with JIT warmup.

    By default uses adaptive run count (batches of 10 until CV < 5%, max 200).
    Use --runs N to override with a fixed number of runs.
    """
    if json_output:
        enable_json_mode()

    if list_benches:
        if clean:
            typer.echo("Error: --list and --clean are mutually exclusive.", err=True)
            raise typer.Exit(1)

        cache = PerfCache()
        rows = build_bench_table_rows(cache)
        output({"benchmarks": rows}, json_output, lambda d: format_bench_table(d["benchmarks"]))
        return

    # --- CLEAN flow ---
    if clean:
        _handle_clean(label, older_than, force, json_output)
        return

    # --- Normal bench flow ---
    if not fixture:
        typer.echo("Error: FIXTURE argument is required (unless using --list or --clean).", err=True)
        raise typer.Exit(1)

    effective_runs = runs if runs is not None else 0
    try:
        bench_result = run_bench(fixture, warmup=warmup, runs=effective_runs)
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from None

    if save or label:
        cache = PerfCache()
        if label:
            bench_label = label
        else:
            ts = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
            bench_label = f"{bench_result.fixture_name}_{ts}"
        data = bench_result.to_dict()
        saved_path = cache.save_bench(bench_label, data)
        bench_result = dataclasses.replace(bench_result, label=bench_label, saved_to=str(saved_path))

    output(bench_result.to_dict(), json_output, _format_bench_human, command="bench")
