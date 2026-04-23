"""``jax-perf profile`` -- Run profiler and report hotspots."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from sigma.jax_perf.cache import Fixture, PerfCache, load_fixture
from sigma.jax_perf.display import enable_json_mode, format_bytes, format_grouped_section, output, print_table
from sigma.jax_perf.schema import (
    ProfileResult,
    ProfileResultData,
    ProfileSummary,
    UnifiedLine,
    UnifiedLineDict,
)
from sigma.jax_perf.utils import block_until_ready
from sigma.pyscope.models import Hotspot
from sigma.pyscope.types import HotspotDict

# LibCST-dependent pyscope imports are kept lazy inside the functions that need
# them; importing ``sigma.pyscope`` at module load does not trigger LibCST
# thanks to its lazy facade.

if TYPE_CHECKING:
    from sigma.pyscope import FilterStats, HotspotGroup


@dataclass(frozen=True, slots=True)
class _ProfileGrouping:
    """Output of ``_group_profile_hotspots``.

    Bundles the grouper's rich domain objects together with two
    auxiliary maps keyed by source-file path / group key that
    ``ProfileResult.to_dict()`` needs to serialize groups without
    pulling ``FileAnalyzer`` (LibCST) into every schema consumer.
    """

    groups: tuple[HotspotGroup, ...]
    ungrouped: tuple[Hotspot, ...]
    filter_stats: FilterStats | None
    file_imports: dict[str, tuple[str, ...]]
    rendered_by_key: dict[str, str]


def _group_profile_hotspots(hotspot_dicts: tuple[HotspotDict, ...]) -> _ProfileGrouping:
    """Group profile hotspots and render annotated source for each group.

    Returns an empty ``_ProfileGrouping`` when the input is empty.
    """
    if not hotspot_dicts:
        return _ProfileGrouping(
            groups=(),
            ungrouped=(),
            filter_stats=None,
            file_imports={},
            rendered_by_key={},
        )

    from sigma.pyscope import (  # noqa: PLC0415
        AnnotatedSource,
        FileAnalyzer,
        HotspotGrouper,
        get_annotated_source,
    )

    hotspot_instances = [Hotspot.from_dict(hs) for hs in hotspot_dicts]
    analyzer = FileAnalyzer()
    grouper = HotspotGrouper(analyzer)
    result = grouper.group_hotspots(
        hotspot_instances,
        filter_setup_methods=True,
        filter_memory_only=False,
    )

    file_imports: dict[str, tuple[str, ...]] = {}
    rendered_by_key: dict[str, str] = {}
    for group in result.groups:
        file_path = group.hotspots[0].file if group.hotspots else ""
        if file_path and file_path not in file_imports:
            analysis = analyzer.analyze_file(file_path)
            file_imports[file_path] = analysis.imports if analysis is not None else ()
        imports = file_imports.get(file_path, ())
        annotated = AnnotatedSource.from_group(group, imports)
        rendered_by_key[f"{file_path}:{group.function.qualified_name}"] = get_annotated_source(annotated)

    return _ProfileGrouping(
        groups=result.groups,
        ungrouped=result.ungrouped,
        filter_stats=result.filter_stats,
        file_imports=file_imports,
        rendered_by_key=rendered_by_key,
    )


def _format_unified_table(unified: Sequence[UnifiedLineDict]) -> str:
    """Format the unified Python + HLO table for human output."""
    if not unified:
        return ""

    has_estimated = any(u.get("estimated") for u in unified)
    time_header = "~Time(ms)" if has_estimated else "Time(ms)"

    rows: list[dict[str, str]] = []
    for u in unified:
        flops_str = u.get("flops_formatted", "0 FLOP")
        rb = format_bytes(u.get("read_bytes", 0))
        wb = format_bytes(u.get("write_bytes", 0))
        roofline = (u.get("roofline") or "").upper()
        roofline_str = roofline
        diag = u.get("diagnostic") or ""

        time_ms = u.get("time_ms")
        is_estimated = u.get("estimated", False)
        if time_ms is None:
            time_str = ""
        elif is_estimated:
            time_str = f"~{time_ms:.2f} ms"
        else:
            time_str = f"{time_ms:.2f} ms"
        cpu = u.get("cpu_percent")
        cpu_str = f"{cpu:.0f}%" if cpu is not None else ""

        rows.append({
            "line": str(u.get("line", "?")),
            "time_ms": time_str,
            "cpu_pct": cpu_str,
            "flops": flops_str,
            "r_bytes": f"R:{rb}",
            "w_bytes": f"W:{wb}",
            "roofline": roofline_str,
            "signal": diag,
        })

    return print_table(
        rows,
        ["line", "time_ms", "cpu_pct", "flops", "r_bytes", "w_bytes", "roofline", "signal"],
        headers=["Line", time_header, "CPU%", "FLOPs", "R:bytes", "W:bytes", "Roofline", "Signal"],
        align={"line": ">", "time_ms": ">", "cpu_pct": ">", "flops": ">"},
    )


def _format_profile_human(data: ProfileResultData) -> str:
    """Human-readable profile output."""
    name = data.get("fixture_name", "?")
    mode = data.get("mode", "?")
    lines: list[str] = [f"  {name}  (mode: {mode})", "  " + "-" * 50]
    if unified := data.get("unified"):
        has_estimated = any(u.get("estimated") for u in unified)
        header = "  Unified Python + HLO view:"
        if has_estimated:
            header += "  (~ = estimated from bench timing)"
        lines.extend(("", header, "", _format_unified_table(unified)))
        if summary := data.get("summary", {}):
            lines.append("")
            if total := summary.get("total_time_ms", 0):
                lines.append(f"  Total time: {total:.2f} ms")
        lines.extend(format_grouped_section(data))
        return "\n".join(lines)

    # Fallback: profile-only hotspot table
    hotspots = data.get("hotspots", [])
    if not hotspots:
        lines.append("  (no hotspots)")
        lines.extend(format_grouped_section(data))
        return "\n".join(lines)

    rows: list[dict[str, str]] = []
    for hs in hotspots:
        flags = " ".join(f"[{f}]" for f in hs.get("flags", []))
        cpu_pct = hs.get("cpu_percent", hs.get("time_pct", 0))
        rows.append({
            "location": f"{hs.get('file', '?')}:{hs.get('line', '?')}",
            "function": hs.get("function", "?"),
            "time_pct": f"{cpu_pct:.1f}%",
            "time_ms": f"{hs.get('time_ms', 0):.2f} ms",
            "flags": flags,
        })

    lines.append(
        print_table(
            rows,
            ["location", "function", "time_pct", "time_ms", "flags"],
            headers=["Location", "Function", "Time%", "Time", "Flags"],
            align={"time_pct": ">", "time_ms": ">"},
        )
    )

    if summary := data.get("summary", {}):
        lines.append("")
        total = summary.get("total_time_ms", 0)
        lines.append(f"  Total time: {total:.2f} ms")

    lines.extend(format_grouped_section(data))

    return "\n".join(lines)


def _profile_jax_trace(fx: Fixture, *, top: int, sync: bool) -> ProfileResult:
    """Profile via direct JAX execution with timing."""
    try:
        import jax  # noqa: PLC0415
    except ImportError:
        typer.echo("Error: JAX is not installed. Install with: pip install jax[cpu]", err=True)
        raise typer.Exit(1) from None

    jit_kw: dict[str, Any] = {}
    if fx.static_argnums is not None:
        jit_kw["static_argnums"] = fx.static_argnums
    jitted = jax.jit(fx.fn, **jit_kw)

    # Warmup (JIT compile)
    warmup_start = time.perf_counter()
    result = jitted(*fx.args, **fx.kwargs)
    block_until_ready(result)
    jit_time_ms = (time.perf_counter() - warmup_start) * 1000

    # Timed runs
    n_runs = 10
    times_ms: list[float] = []
    for _ in range(n_runs):
        if sync:
            jax.effects_barrier()
        start = time.perf_counter()
        result = jitted(*fx.args, **fx.kwargs)
        block_until_ready(result)
        times_ms.append((time.perf_counter() - start) * 1000)

    mean_ms = sum(times_ms) / len(times_ms)
    total_ms = sum(times_ms)

    fixture_file = str(fx.path) if fx.path else "<unknown>"
    hotspots: list[Hotspot] = [
        Hotspot(
            file=fixture_file,
            line=1,
            function=fx.name,
            cpu_percent=100.0,
            time_ms=mean_ms,
        )
    ]

    return ProfileResult(
        fixture_name=fx.name,
        mode="jax-trace",
        hotspots=tuple(h.to_dict() for h in hotspots[:top]),
        summary=ProfileSummary(
            total_time_ms=total_ms,
            mean_ms=mean_ms,
            jit_time_ms=jit_time_ms,
            n_runs=n_runs,
        ),
    )


_MIN_SCALENE_VERSION = "1.5.0"


def _check_scalene_version() -> None:
    """Verify Scalene is installed and meets the minimum version requirement."""
    import importlib.metadata  # noqa: PLC0415
    import importlib.util as _iu  # noqa: PLC0415

    if _iu.find_spec("scalene") is None:
        typer.echo(
            "Error: Scalene is not installed.\nInstall with: pip install scalene",
            err=True,
        )
        raise typer.Exit(1)

    try:
        version = importlib.metadata.version("scalene")
    except importlib.metadata.PackageNotFoundError:
        typer.echo(
            "Error: Scalene is installed but its version could not be determined.",
            err=True,
        )
        raise typer.Exit(1) from None

    # Simple tuple comparison — avoids a hard dependency on ``packaging``.
    def _version_tuple(v: str) -> tuple[int, ...]:
        return tuple(int(x) for x in v.split(".")[:3])

    try:
        if _version_tuple(version) < _version_tuple(_MIN_SCALENE_VERSION):
            typer.echo(
                f"Scalene {version} found, but {_MIN_SCALENE_VERSION}+ is required "
                f"for JSON output. Install with: pip install 'scalene>={_MIN_SCALENE_VERSION}'",
                err=True,
            )
            raise typer.Exit(1) from None
    except ValueError:
        # Unparsable version string — warn and continue.
        typer.echo(f"Warning: Could not parse Scalene version {version!r}; proceeding anyway.", err=True)


def _parse_scalene_json(json_path: str, fx_name: str) -> tuple[list[Hotspot], float, dict[str, Any]]:
    """Parse Scalene JSON output into hotspots, total CPU %, and raw data."""
    hotspots: list[Hotspot] = []
    total_cpu = 0.0
    raw: dict[str, Any] = {}

    json_file = Path(json_path)
    if not json_file.exists() or json_file.stat().st_size == 0:
        return hotspots, total_cpu, raw

    try:
        raw = json.loads(json_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        typer.echo("Warning: Failed to parse Scalene JSON output", err=True)
        return hotspots, total_cpu, raw

    for filename, file_info in raw.get("files", {}).items():
        for line_data in file_info.get("lines", []):
            cpu_python = line_data.get("n_cpu_percent_python", 0.0)
            cpu_native = line_data.get("n_cpu_percent_c", 0.0)
            peak_mb = line_data.get("n_peak_mb", 0.0)
            total_pct = cpu_python + cpu_native
            total_cpu += total_pct

            if cpu_python > 1.0 or cpu_native > 1.0 or peak_mb > 1.0:
                hotspots.append(
                    Hotspot(
                        file=filename,
                        line=line_data.get("lineno", 0),
                        function=fx_name,
                        cpu_percent=total_pct,
                        cpu_python_pct=cpu_python,
                        cpu_native_pct=cpu_native,
                        memory_mb=peak_mb,
                    )
                )

    hotspots.sort(key=lambda h: h.cpu_percent, reverse=True)
    return hotspots, total_cpu, raw


def _profile_scalene(fx: Fixture, *, top: int, gpu: bool) -> ProfileResult:
    """Profile via Scalene subprocess invocation."""
    _check_scalene_version()

    # Build a temporary runner script that loads and executes the fixture
    fixture_dir = str(fx.path.parent.resolve()) if fx.path else "."
    fixture_stem = fx.path.stem if fx.path else "fixture"
    runner_code = (
        f"import sys; sys.path.insert(0, {fixture_dir!r})\n"
        f"from {fixture_stem} import fixture\n"
        "_result = fixture()\n"
        "fn, args = _result[0], _result[1]\n"
        "kwargs = _result[2] if len(_result) > 2 else {}\n"
        "for _ in range(3): fn(*args, **kwargs)\n"
    )

    # Write runner script and JSON output to temp files
    fd_script, script_path = tempfile.mkstemp(suffix=".py", prefix="jaxperf_scalene_")
    os.close(fd_script)
    fd_json, json_path = tempfile.mkstemp(suffix=".json", prefix="jaxperf_scalene_")
    os.close(fd_json)

    try:
        _ = Path(script_path).write_text(runner_code, encoding="utf-8")

        # Build Scalene command. Scalene 2.x uses the ``run`` subcommand and
        # by default profiles only files under the runner script's directory.
        # ``--program-path`` directs Scalene to attribute samples to the
        # fixture's directory so imported helper modules show up as hotspots.
        scalene_cmd = [
            sys.executable,
            "-m",
            "scalene",
            "run",
            "--program-path",
            fixture_dir,
            "--json",
            "--outfile",
            json_path,
            "---",
            script_path,
        ]

        # Set up environment
        env = os.environ.copy()
        if not gpu:
            # Disable JIT for accurate line-level CPU attribution
            env["JAX_DISABLE_JIT"] = "1"

        result = subprocess.run(
            scalene_cmd,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

        if result.returncode != 0 and not Path(json_path).exists():
            typer.echo(f"Error: Scalene failed (exit {result.returncode})", err=True)
            if result.stderr:
                typer.echo(result.stderr[:500], err=True)
            raise typer.Exit(1)

        hotspots, total_cpu, raw = _parse_scalene_json(json_path, fx.name)

        return ProfileResult(
            fixture_name=fx.name,
            mode="scalene",
            hotspots=tuple(h.to_dict() for h in hotspots[:top]),
            summary=ProfileSummary(
                total_cpu_pct=total_cpu,
                peak_memory_mb=raw.get("max_footprint_mb", 0.0),
            ),
        )

    finally:
        # Clean up temp files
        for p in (script_path, json_path):
            with contextlib.suppress(OSError):
                Path(p).unlink(missing_ok=True)


def _has_useful_timing(unified_costs: list) -> bool:
    """Return True if any unified line has non-zero wall time from the profiler."""
    return any(u.wall_time_ms is not None and u.wall_time_ms > 0 for u in unified_costs)


def _apply_proportional_time(
    unified_lines: tuple[UnifiedLine, ...],
    bench_mean_ms: float,
) -> tuple[UnifiedLine, ...]:
    """Distribute *bench_mean_ms* across lines proportionally to their FLOP share.

    Lines that already have profiler-measured ``time_ms`` are left unchanged.
    Lines with zero FLOPs receive no estimated time.  Lines whose time is
    filled in by this function are marked ``estimated=True``.
    """
    import dataclasses as _dc  # noqa: PLC0415

    total_flops = sum(u.flops for u in unified_lines)
    if total_flops <= 0 or bench_mean_ms <= 0:
        return unified_lines

    result: list[UnifiedLine] = []
    for u in unified_lines:
        if u.time_ms is not None and u.time_ms > 0:
            # Profiler already measured this line -- keep it.
            result.append(u)
        elif u.flops > 0:
            est_ms = (u.flops / total_flops) * bench_mean_ms
            result.append(_dc.replace(u, time_ms=round(est_ms, 4), estimated=True))
        else:
            result.append(u)
    return tuple(result)


def _try_merge_with_costs(
    profile_result: ProfileResult,
    cache: PerfCache,
    fx: Fixture,
) -> ProfileResult:
    """Attempt to merge profile hotspots with cached cost data.

    Returns a new ``ProfileResult`` with the ``unified`` field populated
    if cached costs exist, otherwise returns the original unchanged.

    When the profiler produced no per-line timing but a cached bench result
    exists, falls back to proportional time allocation:
    ``estimated_time_ms = (line_flops / total_flops) * bench_mean_ms``.
    """
    cost_profile = cache.load_cost_profile(fx.name, fixture_path=fx.path, import_paths=fx.import_paths)
    if cost_profile is None:
        return profile_result

    from sigma.hlo_analysis import format_flops  # noqa: PLC0415
    from sigma.hlo_analysis.perf import merge_unified  # noqa: PLC0415

    hotspots = [Hotspot.from_dict(hs) for hs in profile_result.hotspots]
    unified_costs = merge_unified(hotspots, cost_profile)

    # Build line -> file lookup: prefer HLO cost attribution, then profiler data.
    line_to_file: dict[int, str] = {lc.line: lc.file for lc in cost_profile.line_costs if lc.line > 0}
    for hs in hotspots:
        if hs.line > 0 and hs.line not in line_to_file:
            line_to_file[hs.line] = hs.file

    unified_lines = tuple(
        UnifiedLine(
            line=u.line,
            source_text=u.source_text,
            file=u.file or line_to_file.get(u.line, ""),
            time_ms=u.wall_time_ms,
            cpu_percent=u.cpu_percent,
            flops=u.total_flops,
            flops_formatted=format_flops(u.total_flops),
            read_bytes=u.read_bytes,
            write_bytes=u.written_bytes,
            roofline=u.roofline,
            arithmetic_intensity=u.arithmetic_intensity,
            utilization_pct=u.utilization_pct,
            diagnostic=u.diagnostic,
        )
        for u in unified_costs
    )

    # Fallback: when profiler timing is empty, use bench mean for estimates.
    if not _has_useful_timing(unified_costs):
        bench_raw = cache.load_bench(fx.name)
        if bench_raw is not None:
            bench_data: dict[str, Any] = dict(bench_raw)
            bench_mean_ms = bench_data.get("mean_ms")
            if bench_mean_ms is None:
                # Try nested stats dict (BenchResult.to_dict format)
                bench_mean_ms = bench_data.get("stats", {}).get("mean_ms")
            if bench_mean_ms is not None and bench_mean_ms > 0:
                unified_lines = _apply_proportional_time(unified_lines, bench_mean_ms)

    import dataclasses as _dc  # noqa: PLC0415

    return _dc.replace(profile_result, unified=unified_lines)


def _emit_sparse_timing_hint(
    profile_result: ProfileResult,
    mode: str,
    cache: PerfCache,
    fx: Fixture,
) -> None:
    """Emit a hint when unified view has sparse timing data in jax-trace mode."""
    if mode != "jax-trace":
        return
    if not profile_result.unified:
        return

    timed_lines = sum(u.time_ms is not None and u.time_ms > 0 for u in profile_result.unified)
    if timed_lines > 1:
        return

    typer.echo(
        "\n  Note: Per-line timing requires --mode scalene. Only function-level timing is available in jax-trace mode.",
        err=True,
    )

    # Check for cached bench result to hint at running bench for estimates
    bench_data = cache.load_bench(fx.name)
    if bench_data is None:
        typer.echo(
            f"  Tip: Run `jax-perf bench {fx.name} --save` to enable estimated per-line timing "
            "based on FLOP proportions.",
            err=True,
        )


def profile(
    fixture: str = typer.Argument(..., help="Path to fixture file"),
    mode: str = typer.Option("jax-trace", help="Profiling mode: scalene or jax-trace"),
    top: int = typer.Option(20, "--top", help="Number of hotspots to show"),
    gpu: bool = typer.Option(False, "--gpu", help="Enable GPU profiling"),
    sync: bool = typer.Option(False, "--sync", help="Synchronize before profiling"),
    no_merge: bool = typer.Option(False, "--no-merge", help="Skip merging with cached HLO cost data"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Run Scalene or JAX trace, report hotspots."""
    if json_output:
        enable_json_mode()
    fx = load_fixture(fixture)

    if mode == "scalene":
        profile_result = _profile_scalene(fx, top=top, gpu=gpu)
    elif mode == "jax-trace":
        profile_result = _profile_jax_trace(fx, top=top, sync=sync)
    else:
        typer.echo(f"Unknown profiling mode: {mode}", err=True)
        raise typer.Exit(1)

    cache = PerfCache()

    # Try to merge with cached HLO cost data for a unified view
    has_costs = False
    if not no_merge:
        merged = _try_merge_with_costs(profile_result, cache, fx)
        if merged.unified:
            profile_result = merged
            has_costs = True

    if not has_costs and not no_merge:
        profile_result = dataclasses.replace(
            profile_result,
            unified_note=f"Run 'jax-perf costs {fixture}' first for a unified Python + HLO view",
        )

    from types import MappingProxyType  # noqa: PLC0415 (local to freeze the maps)

    grouping = _group_profile_hotspots(profile_result.hotspots)
    if grouping.groups or grouping.ungrouped or grouping.filter_stats is not None:
        profile_result = dataclasses.replace(
            profile_result,
            hotspot_groups=grouping.groups,
            ungrouped_hotspots=grouping.ungrouped,
            filter_stats=grouping.filter_stats,
            file_imports=MappingProxyType(grouping.file_imports),
            hotspot_rendered_source=MappingProxyType(grouping.rendered_by_key),
        )

    data = profile_result.to_dict()

    _ = cache.save_profile(fx.name, data, fixture_path=fx.path, import_paths=fx.import_paths)

    output(data, json_output, _format_profile_human, command="profile")

    # Hint when costs data is missing
    if not has_costs and not no_merge and not json_output:
        typer.echo(
            f"\n  Tip: run `jax-perf costs {fixture}` first for a unified Python + HLO view",
            err=True,
        )

    # Hint when timing data is sparse in unified view (jax-trace mode)
    if has_costs and not json_output:
        _emit_sparse_timing_hint(profile_result, mode, cache, fx)
