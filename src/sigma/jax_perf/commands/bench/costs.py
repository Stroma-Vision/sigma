"""``jax-perf costs`` -- Map HLO FLOPs back to source lines."""

from __future__ import annotations

import json as _json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sigma.hlo_analysis import ExtractionResult
    from sigma.hlo_analysis.perf import FunctionCostProfile, HardwareSpec, InstructionProfile, OpCost, RooflinePoint
    from sigma.hlo_grammar import HloMod

import typer

from sigma.hlo_analysis.perf import CostFileGroupDict, CostLineDict
from sigma.jax_perf.cache import PerfCache, load_fixture
from sigma.jax_perf.commands.bench.bench import run_bench
from sigma.jax_perf.display import (
    enable_json_mode,
    format_bytes,
    format_flops_short,
    format_pct_change,
    output,
)
from sigma.jax_perf.schema import (
    BenchResult,
    CostsResult,
    CostsResultData,
    CostsSummary,
    FunctionUtilization,
    OptimizationDiff,
    OptimizationDiffData,
)
from sigma.jax_perf.utils import aggregate_bound, get_extraction, resolve_hw

_format_flops_short = format_flops_short
_pct_change = format_pct_change


def _format_split_str(lc: CostLineDict) -> str:
    """Build compute/movement split annotation with human-readable units."""
    parts: list[str] = []
    compute = lc.get("compute_flops", 0)
    move = lc.get("movement_ops", 0)
    if compute > 0:
        parts.append(f"compute:{_format_flops_short(compute)}")
    if move > 0:
        parts.append(f"move:{move} ops")
    return f" ({', '.join(parts)})" if parts else ""


def _format_mem_str(lc: CostLineDict) -> str:
    """Format memory columns, showing effective bytes with discount arrow when available."""
    rb = lc.get("read_bytes", 0)
    wb = lc.get("written_bytes", 0)
    tb = rb + wb
    eff_rb = lc.get("effective_read_bytes")
    eff_wb = lc.get("effective_written_bytes")

    if eff_rb is not None and eff_wb is not None and (eff_rb != rb or eff_wb != wb):
        eff_tb = eff_rb + eff_wb
        return f"R:{format_bytes(rb)}->{format_bytes(eff_rb)} W:{format_bytes(wb)}->{format_bytes(eff_wb)} T:{format_bytes(tb)}->{format_bytes(eff_tb)}"
    return f"R:{format_bytes(rb)} W:{format_bytes(wb)} T:{format_bytes(tb)}"


_FUSION_COLLAPSE_THRESHOLD = 4
_DEFAULT_SOURCE_WIDTH = 30
_SOURCE_TRUNCATE_AT = 27


_COMPUTE_HEAVY_THRESHOLD = 0.70
_MOVEMENT_HEAVY_THRESHOLD = 0.70


def _classify_fusion(fg: dict[str, object]) -> str:
    """Classify a fusion by the ratio of compute to movement ops.

    Compute ops include linear algebra, reduction, normalization, and
    elementwise ops.  Movement ops are data-movement instructions.

    - >= 70% compute ops  -> ``"compute-heavy"``
    - >= 70% movement ops -> ``"movement-heavy"``
    - otherwise           -> ``"mixed"``
    - no classified ops   -> ``"trivial"``
    """
    compute_ops = fg.get("compute_ops", 0)
    elementwise_ops = fg.get("elementwise_ops", 0)
    movement_ops = fg.get("movement_ops", 0)
    compute_count = (compute_ops if isinstance(compute_ops, int) else 0) + (
        elementwise_ops if isinstance(elementwise_ops, int) else 0
    )
    movement_count = movement_ops if isinstance(movement_ops, int) else 0
    total = compute_count + movement_count
    if total == 0:
        return "trivial"
    compute_ratio = compute_count / total
    if compute_ratio >= _COMPUTE_HEAVY_THRESHOLD:
        return "compute-heavy"
    movement_ratio = movement_count / total
    if movement_ratio >= _MOVEMENT_HEAVY_THRESHOLD:
        return "movement-heavy"
    return "mixed"


def _format_fusion_groups_compact(lc: CostLineDict) -> str:
    """Build a one-line fusion summary for default (non-verbose) output.

    When 4+ fusions: ``"12 fusions (8 movement-heavy, 4 compute-heavy) -- 101M compute, 34 move ops"``
    When <=3 fusions: show individual names.
    """
    fgroups = lc.get("fusion_groups", [])
    if not fgroups:
        return ""

    if len(fgroups) <= _FUSION_COLLAPSE_THRESHOLD - 1:
        # Show individual names
        return ", ".join(str(fg.get("name", "?")) for fg in fgroups)

    # Collapse to summary
    counts: dict[str, int] = defaultdict(int)
    total_compute = 0
    total_move = 0
    for fg in fgroups:
        cls = _classify_fusion(fg)
        counts[cls] += 1
        compute_flops = fg.get("compute_flops", 0)
        elementwise_flops = fg.get("elementwise_flops", 0)
        movement_ops = fg.get("movement_ops", 0)
        compute_val = (compute_flops if isinstance(compute_flops, int) else 0) + (
            elementwise_flops if isinstance(elementwise_flops, int) else 0
        )
        move_val = movement_ops if isinstance(movement_ops, int) else 0
        total_compute += compute_val
        total_move += move_val

    # Build quality breakdown -- show labels in a stable order
    quality_parts = [
        f"{counts[label]} {label}"
        for label in ("compute-heavy", "movement-heavy", "mixed", "trivial")
        if counts[label] > 0
    ]

    agg_parts: list[str] = []
    if total_compute > 0:
        agg_parts.append(f"{_format_flops_short(total_compute)} compute")
    if total_move > 0:
        agg_parts.append(f"{total_move} move ops")

    summary = f"{len(fgroups)} fusions ({', '.join(quality_parts)})"
    if agg_parts:
        summary += f" -- {', '.join(agg_parts)}"
    return summary


def _format_fusion_groups_verbose(lc: CostLineDict) -> str:
    """Build a detailed fusion grouping string (verbose mode)."""
    fgroups = lc.get("fusion_groups", [])
    if not fgroups:
        return ""
    parts: list[str] = []
    for fg in fgroups:
        name = str(fg.get("name", "?"))
        kind = str(fg.get("kind", "?"))
        inner_parts: list[str] = []
        compute_flops = fg.get("compute_flops", 0)
        elementwise_flops = fg.get("elementwise_flops", 0)
        movement_ops = fg.get("movement_ops", 0)
        compute_val = compute_flops if isinstance(compute_flops, int) else 0
        elementwise_val = elementwise_flops if isinstance(elementwise_flops, int) else 0
        movement_val = movement_ops if isinstance(movement_ops, int) else 0
        if compute_val > 0:
            inner_parts.append("compute")
        if elementwise_val > 0:
            inner_parts.append("ewise")
        if movement_val > 0:
            inner_parts.append(f"{movement_val}move")
        inner = "+".join(inner_parts) if inner_parts else "empty"
        parts.append(f"{name}[{kind}: {inner}]")
    # Count standalone (non-fusion) op types
    n_op_types = len(lc.get("op_types", []))
    standalone = n_op_types - len(fgroups)
    if standalone > 0 and fgroups:
        parts.append(f"{standalone} standalone ops")
    return " | ".join(parts)


def _format_est_ms_str(lc: CostLineDict, *, verbose: bool = False) -> str:
    """Format estimated wall-clock time annotation."""
    est_ms = lc.get("est_ms")
    if est_ms is None:
        return ""
    if not verbose:
        return f"  ~{est_ms:.2f}ms"
    util = lc.get("line_util_pct")
    suffix = "of peak BW" if lc.get("bound") == "memory" else "of peak"
    util_str = f" ({util:.1f}% {suffix})" if util is not None else ""
    return f"  ~{est_ms:.2f} ms{util_str}"


def _format_line_verbose(lc: CostLineDict, has_hw: bool) -> str:
    """Full verbose line entry (original style with all detail)."""
    source = lc.get("source_text", "").rstrip()
    flops = lc.get("flops", "0 FLOP")
    dtypes = ",".join(lc.get("dtypes", []))
    mem_str = _format_mem_str(lc)
    warn = lc.get("dtype_warning", "")
    op_types = _format_fusion_groups_verbose(lc) or ", ".join(lc.get("op_types", []))
    shape = lc.get("shape_summary", "") or ""
    est_str = _format_est_ms_str(lc, verbose=True)

    base = f"  {lc.get('line', '?'):>4} | {source:<40} {flops:>12} {lc.get('flops_pct', 0):>5.1f}%" + (
        f" [{dtypes}]" if dtypes else ""
    )
    tail = f"  {op_types} {shape}{_format_split_str(lc)}" + (f" {warn}" if warn else "")
    if has_hw:
        bound = (lc.get("bound") or "unknown").upper()
        ridge = lc.get("ridge_ratio")
        ridge_str = f"{ridge:.1f}x ridge" if ridge is not None else ""
        ai = lc.get("arithmetic_intensity")
        ai_str = f"AI={ai:.1f}" if ai is not None else "AI=N/A"
        return f"{base}  {bound:<12}  {ai_str:<8}  {ridge_str:<12}  {mem_str}{est_str}{tail}"
    return f"{base}  {mem_str}{est_str}{tail}"


def _format_line_entry(lc: CostLineDict, has_hw: bool, *, verbose: bool = False) -> str:
    """Format a single line cost entry for human output.

    Default view (strict <=120 cols):
        ``line | source (truncated) | FLOPs | % | dtype | bound | R: | W:``
    Verbose view (``--verbose``): adds fusion groups, per-fusion breakdown,
        shape, compute/movement split, dtype warnings, ridge ratio, AI.
    """
    if verbose:
        return _format_line_verbose(lc, has_hw)

    source = lc.get("source_text", "").rstrip()
    flops = lc.get("flops", "0 FLOP")
    dtypes = ",".join(lc.get("dtypes", []))
    mem_str = _format_mem_str(lc)

    # Default compact view: strict 120-column limit.
    # Columns: line(6) | source(38) FLOPs(12) %(6) [dtype] bound(10) R:xx W:xx
    src_trunc = f"{source[:_SOURCE_TRUNCATE_AT]}..." if len(source) > _DEFAULT_SOURCE_WIDTH else source
    base = (
        f"  {lc.get('line', '?'):>4} | {src_trunc:<{_DEFAULT_SOURCE_WIDTH}} {flops:>12} {lc.get('flops_pct', 0):>5.1f}%"
    )
    if dtypes:
        base += f" [{dtypes}]"
    if has_hw:
        bound = (lc.get("bound") or "unknown").upper()
        base += f"  {bound:<8}"
    base += f"  {mem_str}"
    base += _format_est_ms_str(lc)
    return base


def _format_optimization_summary(
    diff: OptimizationDiff, format_flops_fn: Callable[[int], str], format_bytes_fn: Callable[[int], str]
) -> str:
    """Format the optimization diff as a human-readable block."""
    lines: list[str] = [
        "",
        "  Optimization Summary:",
        f"    Pre-opt:  {diff.pre_op_count} ops, {format_flops_fn(diff.pre_total_flops)}, {format_bytes_fn(diff.pre_total_bytes)} total",
        f"    Post-opt: {diff.post_op_count} ops, {format_flops_fn(diff.post_total_flops)}, {format_bytes_fn(diff.post_total_bytes)} total",
        (
            f"    Change:   {_pct_change(diff.pre_op_count, diff.post_op_count)} ops, "
            f"{_pct_change(diff.pre_total_flops, diff.post_total_flops)} FLOPs, "
            f"{_pct_change(diff.pre_total_bytes, diff.post_total_bytes)} memory"
        ),
    ]
    if diff.fusion_count > 0:
        lines.append(f"    Fusions:  {diff.fusion_count} fusions absorbed {diff.fused_instruction_count} instructions")
    if diff.inserted_ops:
        lines.append(f"    Inserted: {', '.join(diff.inserted_ops)}")
    if diff.removed_ops:
        lines.append(f"    Removed:  {', '.join(diff.removed_ops)}")
    return "\n".join(lines)


def _format_optimization_block(raw_diff: OptimizationDiffData) -> str:
    """Deserialize an optimization diff dict and format it for human output."""
    from sigma.hlo_analysis import format_flops as _fmt_flops  # noqa: PLC0415

    diff = OptimizationDiff(
        pre_op_count=raw_diff["pre_op_count"],
        post_op_count=raw_diff["post_op_count"],
        pre_total_flops=raw_diff["pre_total_flops"],
        post_total_flops=raw_diff["post_total_flops"],
        pre_total_bytes=raw_diff["pre_total_bytes"],
        post_total_bytes=raw_diff["post_total_bytes"],
        fusion_count=raw_diff["fusion_count"],
        fused_instruction_count=raw_diff["fused_instruction_count"],
        inserted_ops=tuple(raw_diff.get("inserted_ops", ())),
        removed_ops=tuple(raw_diff.get("removed_ops", ())),
    )
    return _format_optimization_summary(diff, _fmt_flops, format_bytes)


def _fmt_file_groups(data: CostsResultData, *, verbose: bool = False) -> list[str]:
    """Format per-file line cost entries."""
    lines: list[str] = []
    has_hw = data.get("hw_name") is not None
    for file_group in data.get("files", []):
        fname = file_group.get("file", "?")
        lines.extend((f"  {fname}", "  " + "-" * 65))
        lines.extend(_format_line_entry(lc, has_hw, verbose=verbose) for lc in file_group.get("lines", []))
        lines.append("  " + "-" * 65)
    return lines


def _fmt_trip_counts(data: CostsResultData) -> list[str]:
    """Format trip counts summary."""
    trip = data.get("trip_counts")
    if not trip:
        return []
    entries = ", ".join(f"{k}={v}" for k, v in trip.items())
    return [f"  Trip counts applied: {entries}", ""]


def _fmt_summary_stats(data: CostsResultData) -> list[str]:
    """Format aggregate summary statistics."""
    summary = data.get("summary", {})
    total = summary.get("total_flops", "0 FLOP")
    mapped = summary.get("source_mapped_pct", 0)
    flops_mapped = summary.get("flops_mapped_pct", 100)
    total_rb = summary.get("total_read_bytes", 0)
    total_wb = summary.get("total_written_bytes", 0)
    eff_rb = summary.get("effective_total_read_bytes")
    eff_wb = summary.get("effective_total_written_bytes")
    mem_str = f"R:{format_bytes(total_rb)} W:{format_bytes(total_wb)}"
    if eff_rb is not None and eff_wb is not None and (eff_rb != total_rb or eff_wb != total_wb):
        mem_str += f" (R:{format_bytes(eff_rb)} W:{format_bytes(eff_wb)} effective after fusion discount)"
    lines: list[str] = [
        f"  Total: {total}    Source-mapped: {mapped:.0f}% of ops ({flops_mapped:.0f}% of FLOPs)    Memory: {mem_str}",
    ]
    unmapped_ops = summary.get("unmapped_op_count", 0)
    if unmapped_ops > 0:
        unmapped_rb = summary.get("unmapped_read_bytes", 0)
        unmapped_wb = summary.get("unmapped_written_bytes", 0)
        lines.append(f"  Unmapped: {unmapped_ops} ops, R:{format_bytes(unmapped_rb)} W:{format_bytes(unmapped_wb)}")
    return lines


def _fmt_hardware(data: CostsResultData) -> list[str]:
    """Format hardware info line."""
    return [f"  Hardware: {data['hw_name']}"] if data.get("hw_name") else []


def _fmt_utilization(data: CostsResultData) -> list[str]:
    """Format function utilization metrics."""
    fu = data.get("function_utilization")
    if not fu:
        if note := data.get("utilization_note"):
            return [f"  Tip: {note}"]
        return []
    achieved = fu["achieved_flops_per_sec"]
    peak = fu["peak_flops_per_sec"]
    achieved_str = f"{_format_flops_short(int(achieved))}/s"
    peak_str = f"{_format_flops_short(int(peak))}/s"
    return [
        (
            f"  Function utilization: {fu['utilization_pct']:.1f}% of {fu['hw_name']} peak"
            f" ({achieved_str} achieved vs {peak_str} peak)"
        ),
    ]


def _fmt_bench_timing(data: CostsResultData) -> list[str]:
    """Format inline bench timing and per-line est_ms summary."""
    bench_mean = data.get("bench_mean_ms")
    if bench_mean is None:
        return []

    lines: list[str] = []
    bench_std = data.get("bench_std_ms")
    if bench_std is not None:
        lines.append(f"  Wall-clock: {bench_mean:.2f} +/- {bench_std:.2f} ms")
    else:
        lines.append(f"  Wall-clock: {bench_mean:.2f} ms")

    # Sum per-line est_ms to show the total.
    est_ms_total = 0.0
    for fg in data.get("files", []):
        for lc in fg.get("lines", []):
            est_ms_total += lc.get("est_ms", 0.0)

    if est_ms_total > 0:
        lines.extend((
            f"  Sum of per-line est_ms: {est_ms_total:.2f} ms (wall-clock: {bench_mean:.2f} ms)",
            "  Note: per-line estimates are proportional; actual wall-clock may differ due to overlap and launch overhead",
        ))

    return lines


def _format_costs_human(data: CostsResultData, *, verbose: bool = False) -> str:
    """Human-readable cost attribution output."""
    lines: list[str] = []
    lines.extend(_fmt_file_groups(data, verbose=verbose))
    lines.extend(_fmt_trip_counts(data))
    lines.extend(_fmt_summary_stats(data))
    lines.extend(_fmt_hardware(data))
    lines.extend(_fmt_utilization(data))
    lines.extend(_fmt_bench_timing(data))
    if data.get("optimization_diff"):
        lines.append(_format_optimization_block(data["optimization_diff"]))
    if warnings := data.get("warnings"):
        lines.append("")
        lines.extend(f"  WARNING: {w}" for w in warnings)
    return "\n".join(lines)


def _build_roofline_maps(
    module: HloMod, hw_spec: HardwareSpec | None, parsed_trip_counts: dict[str, int] | None
) -> tuple[dict[str, InstructionProfile], dict[str, RooflinePoint]]:
    """Build instruction-name -> InstructionProfile and RooflinePoint maps.

    Returns
    -------
        ``(ip_map, roofline_map)`` where each maps instruction name to its data.
    """
    from sigma.hlo_analysis.perf import profile_module  # noqa: PLC0415

    module_profile = profile_module(module, trip_counts=parsed_trip_counts)
    ip_map: dict[str, InstructionProfile] = {ip.instruction.name: ip for ip in module_profile.instruction_profiles}

    roofline_map: dict[str, RooflinePoint] = {}
    if hw_spec is not None:
        from sigma.hlo_analysis.perf import classify_roofline  # noqa: PLC0415

        roofline_points = classify_roofline(module_profile, hw_spec)
        roofline_map = {rp.instruction_name: rp for rp in roofline_points}

    return ip_map, roofline_map


@dataclass(frozen=True, slots=True)
class _LineMemory:
    """Aggregated memory stats for a single source line."""

    read_bytes: int
    written_bytes: int
    effective_read_bytes: int | None
    effective_written_bytes: int | None
    bound: str | None
    arithmetic_intensity: float | None
    ridge_ratio: float | None


def _aggregate_line_memory(
    ops: tuple[OpCost, ...],
    ip_map: dict[str, InstructionProfile],
    roofline_map: dict[str, RooflinePoint],
    hw_spec: HardwareSpec | None,
) -> _LineMemory:
    """Aggregate memory, bound, AI, and ridge ratio for a single source line's ops.

    The *ridge_ratio* is ``AI / ridge_point`` where *ridge_point* is the
    hardware's crossover intensity (``peak_flops / peak_bandwidth``).
    A ratio > 1 means the operation is above the ridge (compute-regime);
    < 1 means below (memory-regime).  This is dimensionally correct and
    does not require per-line timing data.
    """
    read_bytes = 0
    written_bytes = 0
    eff_rb = 0
    eff_wb = 0
    has_effective = False
    bounds: list[str] = []
    total_flops = 0
    total_bytes = 0

    for op in ops:
        ip = ip_map.get(op.op_name)
        if ip is not None:
            read_bytes += ip.memory.read_bytes
            written_bytes += ip.memory.written_bytes
            active = ip.active_memory
            total_flops += ip.flops.flops
            total_bytes += active.total_bytes
            eff_rb += active.read_bytes
            eff_wb += active.written_bytes
            if ip.effective_memory is not None:
                has_effective = True

        rp = roofline_map.get(op.op_name)
        if rp is not None:
            bounds.append(rp.bound)

    ai: float | None = None
    if hw_spec is not None and total_bytes > 0:
        ai = total_flops / total_bytes

    bound: str | None = None
    if hw_spec is not None and bounds:
        bound = aggregate_bound(bounds)

    # Ridge ratio: AI / ridge_point -- how the operation's arithmetic
    # intensity compares to the hardware crossover point.
    ridge_ratio: float | None = None
    if ai is not None and hw_spec is not None:
        rp_val = hw_spec.ridge_point
        if rp_val > 0:
            ridge_ratio = ai / rp_val

    return _LineMemory(
        read_bytes=read_bytes,
        written_bytes=written_bytes,
        effective_read_bytes=eff_rb if has_effective else None,
        effective_written_bytes=eff_wb if has_effective else None,
        bound=bound,
        arithmetic_intensity=ai,
        ridge_ratio=ridge_ratio,
    )


# Hardware presets with tensor cores (where f32 is suboptimal vs bf16/f16).
_TENSOR_CORE_HW_NAMES = frozenset({
    "A100 SXM 80GB",
    "A100 PCIe 80GB",
    "H100 SXM 80GB",
    "H100 PCIe 80GB",
})


def _build_line_entries(
    cost_profile: FunctionCostProfile,
    ip_map: dict[str, InstructionProfile],
    roofline_map: dict[str, RooflinePoint],
    hw_spec: HardwareSpec | None,
    format_flops: Callable[[int], str],
    top: int,
    file_filter: str | None,
) -> tuple[dict[str, list[CostLineDict]], int, int, int | None, int | None]:
    """Build per-file line entry dicts and compute total memory bytes.

    Returns
    -------
        ``(files_map, total_read_bytes, total_written_bytes,
          effective_total_read_bytes, effective_total_written_bytes)``

    The effective totals are ``None`` when no fusion discount was applied.
    """
    files_map: dict[str, list[CostLineDict]] = defaultdict(list)
    total_rb = 0
    total_wb = 0
    eff_total_rb = 0
    eff_total_wb = 0
    any_effective = False
    has_tensor_cores = hw_spec is not None and hw_spec.name in _TENSOR_CORE_HW_NAMES

    for lc in cost_profile.line_costs[:top]:
        if file_filter and file_filter not in lc.file:
            continue

        lm = _aggregate_line_memory(lc.ops, ip_map, roofline_map, hw_spec)
        total_rb += lm.read_bytes
        total_wb += lm.written_bytes
        if lm.effective_read_bytes is not None and lm.effective_written_bytes is not None:
            any_effective = True
            eff_total_rb += lm.effective_read_bytes
            eff_total_wb += lm.effective_written_bytes
        else:
            eff_total_rb += lm.read_bytes
            eff_total_wb += lm.written_bytes

        # Check for f32 on tensor core hardware
        dtype_warning = ""
        if has_tensor_cores and "f32" in lc.dtypes and lc.compute_flops > 0:
            dtype_warning = "!! f32 on tensor-core HW -- consider bf16/f16"

        # Build fusion group dicts for JSON output
        fusion_group_dicts = [
            {
                "name": fg.name,
                "kind": fg.kind,
                "compute_flops": fg.compute_flops,
                "elementwise_flops": fg.elementwise_flops,
                "movement_ops": fg.movement_ops,
                "compute_ops": fg.compute_ops,
                "elementwise_ops": fg.elementwise_ops,
            }
            for fg in lc.fusion_groups
        ]

        entry: CostLineDict = {
            "line": lc.line,
            "source_text": lc.source_text,
            "flops": format_flops(lc.total_flops),
            "flops_raw": lc.total_flops,
            "flops_pct": lc.flops_pct,
            "op_types": list(lc.op_types),
            "shape_summary": lc.shape_summary,
            "read_bytes": lm.read_bytes,
            "written_bytes": lm.written_bytes,
            "total_bytes": lm.read_bytes + lm.written_bytes,
            "bound": lm.bound,
            "arithmetic_intensity": round(lm.arithmetic_intensity, 2) if lm.arithmetic_intensity is not None else None,
            "dtypes": list(lc.dtypes),
            "compute_flops": lc.compute_flops,
            "movement_ops": lc.movement_ops,
        }
        if fusion_group_dicts:
            entry["fusion_groups"] = fusion_group_dicts
        if lm.effective_read_bytes is not None and lm.effective_written_bytes is not None:
            entry["effective_read_bytes"] = lm.effective_read_bytes
            entry["effective_written_bytes"] = lm.effective_written_bytes
        if lm.ridge_ratio is not None:
            entry["ridge_ratio"] = round(lm.ridge_ratio, 2)
        if dtype_warning:
            entry["dtype_warning"] = dtype_warning

        files_map[lc.file].append(entry)

    return (
        files_map,
        total_rb,
        total_wb,
        eff_total_rb if any_effective else None,
        eff_total_wb if any_effective else None,
    )


def _enrich_line_times(
    files_map: dict[str, list[CostLineDict]],
    func_util: FunctionUtilization,
    hw_spec: HardwareSpec,
) -> None:
    """Stamp ``est_ms`` and ``line_util_pct`` onto each line entry in-place.

    Uses proportional allocation: ``est_ms = (line_flops / total_flops) * bench_mean_ms``
    for all lines so that ``sum(est_ms)`` equals ``bench_mean_ms``.

    ``line_util_pct`` is the per-line hardware utilization:

    - Compute-bound lines: equals function-level utilization (proportional
      allocation preserves the achieved-to-peak ratio).
    - Memory-bound lines: ``effective_bytes / (est_ms_seconds) / peak_bandwidth * 100``
      — bandwidth utilization, which is a more informative metric.
    """
    total_flops = func_util.total_flops
    bench_mean_ms = func_util.bench_mean_ms
    if total_flops <= 0 or bench_mean_ms <= 0:
        return

    for line_entries in files_map.values():
        for entry in line_entries:
            line_flops = entry.get("flops_raw", 0)
            if line_flops <= 0:
                continue

            est_ms = (line_flops / total_flops) * bench_mean_ms
            entry["est_ms"] = round(est_ms, 4)
            entry["est_ms_note"] = "proportional"

            bound = entry.get("bound")
            if bound == "memory" and est_ms > 0:
                # Bandwidth utilization: how much of peak BW this line uses.
                eff_rb = entry.get("effective_read_bytes", entry.get("read_bytes", 0))
                eff_wb = entry.get("effective_written_bytes", entry.get("written_bytes", 0))
                total_eff_bytes = eff_rb + eff_wb
                bw_util = total_eff_bytes / (est_ms * 1e-3) / hw_spec.peak_bandwidth * 100
                entry["line_util_pct"] = round(min(bw_util, 100.0), 1)
            else:
                # Compute utilization — same as function-level under proportional model.
                entry["line_util_pct"] = round(min(func_util.utilization_pct, 100.0), 1)


def _compute_optimization_diff(
    pre_module: HloMod,
    post_module: HloMod,
    parsed_trip_counts: dict[str, int] | None,
) -> OptimizationDiff:
    """Build an ``OptimizationDiff`` comparing pre-opt and post-opt modules."""
    from collections import Counter  # noqa: PLC0415

    from sigma.hlo_analysis.perf import profile_module  # noqa: PLC0415

    pre_profile = profile_module(pre_module, trip_counts=parsed_trip_counts)
    post_profile = profile_module(post_module, trip_counts=parsed_trip_counts)

    pre_op_count = pre_module.instruction_count
    post_op_count = post_module.instruction_count
    pre_total_flops = pre_profile.total_flops
    post_total_flops = post_profile.total_flops
    pre_total_bytes = pre_profile.total_read_bytes + pre_profile.total_written_bytes
    post_total_bytes = post_profile.total_read_bytes + post_profile.total_written_bytes

    # Count fusions and fused instructions in post-opt
    from sigma.hlo_grammar import FusionInstr  # noqa: PLC0415

    fusion_count = 0
    fused_instruction_count = 0
    for comp in post_module.computations:
        for instr in comp.instructions:
            if isinstance(instr, FusionInstr):
                fusion_count += 1
                # Count instructions inside the called fusion computation
                called = post_module.resolve_computation(instr.calls)
                if called is not None:
                    fused_instruction_count += len(called.instructions)

    # Compute inserted/removed opcodes
    pre_opcodes = Counter(str(instr.opcode) for instr in pre_module.all_instructions)
    post_opcodes = Counter(str(instr.opcode) for instr in post_module.all_instructions)

    inserted_ops: list[str] = [
        f"{count}x {opcode}" for opcode, count in sorted((post_opcodes - pre_opcodes).items(), key=lambda x: -x[1])
    ]
    removed_ops: list[str] = [
        f"{count}x {opcode}" for opcode, count in sorted((pre_opcodes - post_opcodes).items(), key=lambda x: -x[1])
    ]
    return OptimizationDiff(
        pre_op_count=pre_op_count,
        post_op_count=post_op_count,
        pre_total_flops=pre_total_flops,
        post_total_flops=post_total_flops,
        pre_total_bytes=pre_total_bytes,
        post_total_bytes=post_total_bytes,
        fusion_count=fusion_count,
        fused_instruction_count=fused_instruction_count,
        inserted_ops=tuple(inserted_ops),
        removed_ops=tuple(removed_ops),
    )


def _maybe_compute_opt_diff(
    extraction: ExtractionResult,
    parsed_trip_counts: dict[str, int] | None,
    json_output: bool,
) -> OptimizationDiff | None:
    """Compute optimization diff if both pre/post modules are available."""
    pre_mod = extraction.pre_opt_module
    post_mod = extraction.post_opt_module
    if pre_mod is not None and post_mod is not None:
        return _compute_optimization_diff(pre_mod, post_mod, parsed_trip_counts)
    if not json_output:
        typer.echo(
            "  (--show-optimization: pre-optimization module not available, skipping comparison)",
            err=True,
        )
    return None


def _build_utilization(
    bench_mean_ms: float,
    total_flops: int,
    hw_spec: HardwareSpec,
) -> FunctionUtilization | None:
    """Build a ``FunctionUtilization`` from measured bench timing.

    Returns ``None`` when inputs are invalid (non-positive).
    """
    if total_flops <= 0 or bench_mean_ms <= 0:
        return None

    achieved_flops_per_sec = total_flops / (bench_mean_ms * 1e-3)
    utilization_pct = min(achieved_flops_per_sec / hw_spec.peak_flops * 100, 100.0)

    return FunctionUtilization(
        utilization_pct=utilization_pct,
        achieved_flops_per_sec=achieved_flops_per_sec,
        peak_flops_per_sec=hw_spec.peak_flops,
        bench_mean_ms=bench_mean_ms,
        total_flops=total_flops,
        hw_name=hw_spec.name,
    )


def _try_compute_utilization(
    cache: PerfCache,
    fixture_name: str,
    total_flops: int,
    hw_spec: HardwareSpec | None,
    *,
    fixture_path: Path | None = None,
) -> FunctionUtilization | None:
    """Compute whole-function utilization if a cached bench result exists.

    Returns ``None`` when no bench data is available or hw_spec is not provided.
    """
    if hw_spec is None or total_flops <= 0:
        return None

    # Find the most recent bench result for this fixture by scanning labels.
    # Try multiple prefixes: the JAX function name (e.g., "scaled_dot_product_attention")
    # and the fixture file stem (e.g., "attention_kernel") since users often label
    # bench runs with the file name rather than the JAX function name.
    benchmarks = cache.list_benchmarks()
    prefixes = [fixture_name]
    if fixture_path is not None:
        prefixes.append(fixture_path.stem)
    matching: list[str] = [b for b in benchmarks if any(b.startswith(f"{p}_") for p in prefixes)]
    # Fallback: check if any bench result's fixture_name matches ours
    if not matching:
        for label in reversed(benchmarks):
            data = cache.load_bench(label)
            if data and data.get("fixture_name") == fixture_name:
                matching = [label]
                break
    if not matching:
        return None

    # Use the most recent (list is sorted, timestamps are lexicographic)
    latest_label = matching[-1]
    data = cache.load_bench(latest_label)
    if data is None:
        return None

    stats = data.get("stats", {})
    bench_mean_ms: float = stats.get("mean_ms", 0.0)

    return _build_utilization(bench_mean_ms, total_flops, hw_spec)


def _run_inline_bench(fixture_path: str, *, quiet: bool = False) -> BenchResult | None:
    """Run a lightweight bench inline, returning ``None`` on failure.

    Uses fewer warmup runs and a higher CV target than the full ``bench``
    command to keep wall-clock overhead low while still producing usable
    timing data.
    """
    if not quiet:
        typer.echo("Running lightweight bench...", err=True)
    try:
        return run_bench(fixture_path, warmup=2, runs=0)
    except Exception as exc:
        if not quiet:
            typer.echo(f"  Warning: inline bench failed ({exc}), skipping timing data.", err=True)
        return None


def _find_hottest_line(files_map: dict[str, list[CostLineDict]]) -> tuple[int, str] | None:
    """Return (line_number, file_name) for the line with the highest flops_pct."""
    best: tuple[float, int, str] | None = None
    for fname, entries in files_map.items():
        for entry in entries:
            pct = entry.get("flops_pct", 0)
            ln = entry.get("line", 0)
            if ln > 0 and (best is None or pct > best[0]):
                best = (pct, ln, fname)
    return None if best is None else (best[1], best[2])


def costs(  # noqa: PLR0912, PLR0914, PLR0915
    fixture: str = typer.Argument(..., help="Path to fixture file"),
    module_path: str | None = typer.Option(None, "--module", help="Path to cached .jax-perf/ HLO module"),
    file_filter: str | None = typer.Option(None, "--file-filter", help="Filter to specific source file"),
    top: int = typer.Option(20, "--top", help="Number of top lines to show"),
    trip_counts: str | None = typer.Option(
        None, "--trip-counts", help="JSON dict of loop trip counts, e.g. '{\"while.0\": 16}'"
    ),
    hw: str | None = typer.Option(
        None, "--hw", help="Hardware spec: preset name (A100_SXM, H100_SXM, ...) or path to JSON file"
    ),
    show_optimization: bool = typer.Option(
        False, "--show-optimization", help="Show pre-opt vs post-opt comparison summary"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show all detail hidden for readability (fusions, shapes, dtype warnings, AI)"
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Force fresh HLO extraction, bypassing cache"),
    no_bench: bool = typer.Option(
        False, "--no-bench", help="Skip inline bench timing (fall back to cached bench data if available)"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Map HLO FLOPs back to source lines."""
    if json_output:
        enable_json_mode()
    fx = load_fixture(fixture)
    cache = PerfCache()

    # Parse --trip-counts JSON
    parsed_trip_counts: dict[str, int] | None = None
    if trip_counts is not None:
        try:
            raw = _json.loads(trip_counts)
        except _json.JSONDecodeError as exc:
            typer.echo(f"Error: --trip-counts is not valid JSON: {exc}", err=True)
            raise typer.Exit(1) from exc
        if not isinstance(raw, dict) or not all(isinstance(k, str) and isinstance(v, int) for k, v in raw.items()):
            typer.echo("Error: --trip-counts must be a JSON object mapping string keys to integer values.", err=True)
            raise typer.Exit(1)
        parsed_trip_counts = raw

    hw_spec = resolve_hw(hw)
    extraction = get_extraction(fx, cache, fixture, require_cached=not no_cache, no_cache=no_cache, quiet=json_output)

    # Collect parse warnings.
    parse_warnings: list[str] = []
    if extraction.post_opt_parse_error:
        parse_warnings.append(extraction.post_opt_parse_error)
    if extraction.pre_opt_parse_error:
        parse_warnings.append(extraction.pre_opt_parse_error)

    from sigma.hlo_analysis import format_flops  # noqa: PLC0415
    from sigma.hlo_analysis.perf import attribute_cost_from_extraction  # noqa: PLC0415

    cost_profile = attribute_cost_from_extraction(extraction, trip_counts=parsed_trip_counts)

    # Build per-instruction memory and roofline lookups
    best = extraction.best_module_and_text()
    module = best[0] if best is not None else None
    ip_map: dict[str, InstructionProfile] = {}
    roofline_map: dict[str, RooflinePoint] = {}
    if module is not None:
        ip_map, roofline_map = _build_roofline_maps(module, hw_spec, parsed_trip_counts)

    # Build output data
    files_map, total_rb, total_wb, eff_total_rb, eff_total_wb = _build_line_entries(
        cost_profile,
        ip_map,
        roofline_map,
        hw_spec,
        format_flops,
        top,
        file_filter,
    )

    # Compute optimization diff when requested
    opt_diff = _maybe_compute_opt_diff(extraction, parsed_trip_counts, json_output) if show_optimization else None

    # --- Bench timing: inline bench (default) or cached fallback (--no-bench) ---
    bench_result: BenchResult | None = None
    bench_mean_ms: float | None = None
    bench_std_ms: float | None = None
    jit_ms: float | None = None

    if not no_bench:
        bench_result = _run_inline_bench(fixture, quiet=json_output)
        if bench_result is not None:
            bench_mean_ms = bench_result.stats.mean_ms
            bench_std_ms = bench_result.stats.std_ms
            jit_ms = bench_result.stats.jit_ms

    # Compute whole-function utilization -- prefer inline bench, fall back to cache.
    func_util: FunctionUtilization | None = None
    if hw_spec is not None and bench_mean_ms is not None:
        func_util = _build_utilization(bench_mean_ms, cost_profile.total_flops, hw_spec)
    if func_util is None:
        func_util = _try_compute_utilization(cache, fx.name, cost_profile.total_flops, hw_spec, fixture_path=fx.path)
        # If cached bench provided utilization, extract mean_ms from it for CostsResult.
        if func_util is not None and bench_mean_ms is None:
            bench_mean_ms = func_util.bench_mean_ms

    # Enrich per-line entries with estimated wall-clock time when bench data is available
    if func_util is not None and hw_spec is not None:
        _enrich_line_times(files_map, func_util, hw_spec)

    utilization_note: str | None = None
    if hw_spec is not None and func_util is None:
        if no_bench:
            utilization_note = f"Run 'jax-perf bench {fixture} --save' to enable function-level utilization reporting"
        else:
            utilization_note = "Inline bench ran but no --hw specified for utilization (or total FLOPs = 0)"

    costs_result = CostsResult(
        fixture_name=fx.name,
        files=tuple(CostFileGroupDict(file=f, lines=lns) for f, lns in files_map.items()),
        summary=CostsSummary(
            total_flops=format_flops(cost_profile.total_flops),
            total_flops_raw=cost_profile.total_flops,
            source_mapped_pct=cost_profile.source_mapped_pct,
            flops_mapped_pct=cost_profile.flops_mapped_pct,
            total_read_bytes=total_rb,
            total_written_bytes=total_wb,
            effective_total_read_bytes=eff_total_rb,
            effective_total_written_bytes=eff_total_wb,
            unmapped_op_count=cost_profile.unmapped_op_count,
            unmapped_read_bytes=cost_profile.unmapped_read_bytes,
            unmapped_written_bytes=cost_profile.unmapped_written_bytes,
        ),
        trip_counts=parsed_trip_counts or None,
        hw_name=hw_spec.name if hw_spec is not None else None,
        optimization_diff=opt_diff,
        function_utilization=func_util,
        utilization_note=utilization_note,
        bench_mean_ms=bench_mean_ms,
        bench_std_ms=bench_std_ms,
        jit_ms=jit_ms,
        warnings=tuple(parse_warnings),
    )

    # Cache the costs result for reuse by profile --merge
    _ = cache.save_costs(fx.name, costs_result.to_dict(), fixture_path=fx.path, import_paths=fx.import_paths)

    output(costs_result.to_dict(), json_output, lambda d: _format_costs_human(d, verbose=verbose), command="costs")

    # Discoverability tip: suggest focus for the hottest line
    if not json_output:
        hottest = _find_hottest_line(files_map)
        if hottest is not None:
            line_num, file_name = hottest
            typer.echo(
                f"\n  Tip: `jax-perf focus {fixture}:{line_num}` traces upstream/downstream dependencies for {file_name}:{line_num}",
                err=True,
            )
