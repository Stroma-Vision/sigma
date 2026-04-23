"""``jax-perf hlo`` -- Extract and summarize HLO for a function."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sigma.hlo_analysis import ExtractionResult
    from sigma.hlo_analysis.perf import InstructionProfile
    from sigma.hlo_grammar import FusionInstr, HloComp, HloMod

import typer

from sigma.jax_perf.cache import PerfCache, load_fixture
from sigma.jax_perf.display import enable_json_mode, output
from sigma.jax_perf.schema import (
    ExpensiveOpDict,
    FusionSummaryDict,
    HloResult,
    HloSummary,
    OpBreakdownDict,
    UnfusedChainDict,
)


def _format_breakdown(lines: list[str], data: dict[str, Any]) -> None:
    """Append op-breakdown and expensive-ops sections to *lines*."""
    if breakdown := data.get("op_breakdown", []):
        lines.extend(("", "  Op breakdown:"))
        for entry in breakdown:
            pct = entry.get("flops_pct", 0)
            pct_str = f"({pct:.1f}%)" if pct > 0 else ""
            lines.append(
                f"    {entry.get('opcode', '?'):<20} "
                f"{entry.get('count', 0):>4}    "
                f"{entry.get('flops', '0 FLOP'):>12}  {pct_str}"
            )

    if expensive := data.get("expensive_ops", []):
        lines.extend(("", "  Expensive ops:"))
        lines.extend(
            f"    {op.get('name', '?'):<20} "
            f"{op.get('shape', '?'):<16} "
            f"{op.get('flops', '0 FLOP'):>12}  {op.get('description', '')}"
            for op in expensive
        )


def _format_fusions(lines: list[str], data: dict[str, Any]) -> None:
    """Append fusion section to *lines*."""
    if fusions := data.get("fusions", []):
        lines.extend(("", "  Fusions:"))
        for fus in fusions:
            quality = fus.get("quality", "")
            quality_str = f"  [{quality}]" if quality else ""
            breakdown = fus.get("category_breakdown", {})
            breakdown_parts = [f"{k}:{v}" for k, v in breakdown.items()]
            breakdown_str = f"  ({', '.join(breakdown_parts)})" if breakdown_parts else ""
            lines.append(
                f"    {fus.get('name', '?'):<20} "
                f"kind={fus.get('kind', '?'):<10} "
                f"comp={fus.get('computation', '?'):<20} "
                f"ops={fus.get('op_count', 0)}{quality_str}{breakdown_str}"
            )

    if chains := data.get("unfused_elementwise_chains", []):
        lines.extend(("", "  Unfused elementwise chains:"))
        lines.extend(f"    {chain.get('note', '?')}" for chain in chains)


def _format_hlo_human(data: dict[str, Any]) -> str:
    """Human-readable HLO summary."""
    name = data.get("fixture_name", "?")
    stage = data.get("stage", "")
    stage_label = {"pre": " (pre-optimization StableHLO)", "post": " (post-optimization HLO)", "both": ""}
    lines: list[str] = [
        f"  {name}{stage_label.get(stage, '')} (compiled HLO)",
        "  " + "-" * 40,
    ]

    # For 'both' mode, show pre and post summaries side by side
    pre_summary = data.get("pre_summary")
    post_summary = data.get("post_summary")
    if stage == "both" and pre_summary and post_summary:
        lines.extend((
            (
                f"  Pre-opt:   {pre_summary.get('total_ops', 0)} ops    "
                f"{pre_summary.get('total_flops', '0 FLOP')}    "
                f"{pre_summary.get('n_fusions', 0)} fusions"
            ),
            (
                f"  Post-opt:  {post_summary.get('total_ops', 0)} ops    "
                f"{post_summary.get('total_flops', '0 FLOP')}    "
                f"{post_summary.get('n_fusions', 0)} fusions"
            ),
        ))
    else:
        summary = data.get("summary", {})
        lines.append(
            f"  Total ops: {summary.get('total_ops', 0)}    "
            f"FLOPs: {summary.get('total_flops', '0 FLOP')}    "
            f"Fusions: {summary.get('n_fusions', 0)}"
        )

    if stage_note := data.get("stage_note"):
        lines.extend(("", f"  Note: {stage_note}"))

    _format_breakdown(lines, data)
    _format_fusions(lines, data)

    if saved := data.get("saved_to"):
        lines.extend(("", f"  Module saved: {saved}"))

    if warnings := data.get("warnings"):
        lines.append("")
        lines.extend(f"  WARNING: {w}" for w in warnings)

    return "\n".join(lines)


def _get_flops(ip: InstructionProfile) -> int:
    """Extract FLOP count from an InstructionProfile."""
    return ip.flops.flops


# Threshold: if movement ops exceed this fraction of meaningful ops, the fusion
# is classified as "mixed" instead of "productive".
_MIXED_MOVEMENT_THRESHOLD = 0.5

# Minimum chain length to flag as an unfused elementwise opportunity.
_MIN_UNFUSED_CHAIN_LENGTH = 3

# Ratio thresholds for comparing pre/post optimization FLOPs.
# Differences within this range are considered unremarkable.
_FLOP_RATIO_LOW = 0.8
_FLOP_RATIO_HIGH = 1.2


def _count_fusion_categories(comp: HloComp) -> dict[str, int]:
    """Count instruction categories inside a fusion computation."""
    from sigma import hlo_grammar  # noqa: PLC0415

    counts: dict[str, int] = {"compute": 0, "elementwise": 0, "movement": 0, "other": 0}
    for inner in comp.instructions:
        if isinstance(
            inner, (hlo_grammar.LinearAlgebraInstr, hlo_grammar.ReductionInstr, hlo_grammar.NormalizationInstr)
        ):
            counts["compute"] += 1
        elif isinstance(
            inner,
            (
                hlo_grammar.ElementwiseUnaryInstr,
                hlo_grammar.ElementwiseBinaryInstr,
                hlo_grammar.ElementwiseTernaryInstr,
            ),
        ):
            counts["elementwise"] += 1
        elif isinstance(inner, hlo_grammar.DataMovementInstr):
            counts["movement"] += 1
        else:
            counts["other"] += 1
    return counts


def _quality_from_counts(counts: dict[str, int]) -> str:
    """Derive a quality signal from category counts."""
    has_compute = counts["compute"] > 0
    has_elementwise = counts["elementwise"] > 0
    has_movement = counts["movement"] > 0
    if has_compute:
        total_meaningful = counts["compute"] + counts["elementwise"] + counts["movement"]

        if has_movement and total_meaningful > 0 and counts["movement"] / total_meaningful > _MIXED_MOVEMENT_THRESHOLD:
            return "mixed"
        return "productive"
    if has_elementwise:
        return "productive"
    if has_movement:
        return "trivial"
    return "trivial"


def _classify_fusion(module: HloMod, instr: FusionInstr) -> tuple[str, dict[str, int]]:
    """Classify a fusion and return (quality, category_breakdown).

    Quality signals:
      - ``"productive"`` — contains compute ops (dot, conv, reduce, etc.) or elementwise ops
      - ``"trivial"`` — only data movement (copy, bitcast, transpose, broadcast)
      - ``"mixed"`` — compute ops plus significant data movement overhead
    """
    comp_name = instr.calls
    if not comp_name:
        return "trivial", {}
    comp = module.resolve_computation(comp_name)
    if comp is None:
        return "trivial", {}

    counts = _count_fusion_categories(comp)
    quality = _quality_from_counts(counts)
    return quality, {k: v for k, v in counts.items() if v > 0}


def _collect_fusions(module: HloMod) -> list[FusionSummaryDict]:
    """Return fusion detail dicts for all fusion instructions in *module*."""
    from sigma import hlo_grammar  # noqa: PLC0415

    fusions: list[FusionSummaryDict] = []
    for instr in module.all_instructions:
        if not isinstance(instr, hlo_grammar.FusionInstr):
            continue
        kind_str = str(instr.kind) if instr.kind is not None else "unknown"
        comp_name = instr.calls or None
        op_count = 0
        if comp_name:
            comp = module.resolve_computation(comp_name)
            if comp is not None:
                op_count = len(comp.instructions)

        quality, category_breakdown = _classify_fusion(module, instr)
        fusions.append({
            "name": instr.name,
            "kind": kind_str,
            "computation": comp_name or "?",
            "op_count": op_count,
            "quality": quality,
            "category_breakdown": category_breakdown,
        })
    return fusions


def _detect_unfused_elementwise_chains(module: HloMod) -> list[UnfusedChainDict]:
    """Detect chains of consecutive elementwise ops in the entry computation that are NOT in fusions."""
    from sigma import hlo_grammar  # noqa: PLC0415

    entry = module.entry_computation
    if entry is None:
        return []

    elementwise_types = (
        hlo_grammar.ElementwiseUnaryInstr,
        hlo_grammar.ElementwiseBinaryInstr,
        hlo_grammar.ElementwiseTernaryInstr,
    )

    def _flush_chain(chain: list[str], out: list[UnfusedChainDict]) -> None:
        if len(chain) >= _MIN_UNFUSED_CHAIN_LENGTH:
            out.append({
                "length": len(chain),
                "ops": list(chain),
                "note": f"{len(chain)} consecutive elementwise ops not fused (missed fusion opportunity)",
            })

    chains: list[UnfusedChainDict] = []
    current_chain: list[str] = []

    for instr in entry.instructions:
        if isinstance(instr, elementwise_types):
            current_chain.append(instr.name)
        else:
            _flush_chain(current_chain, chains)
            current_chain = []

    _flush_chain(current_chain, chains)
    return chains


def _analyze_module(
    module: HloMod,
    show_expensive: int,
    show_fusions: bool,
) -> tuple[
    HloSummary, list[OpBreakdownDict], list[ExpensiveOpDict], list[FusionSummaryDict] | None, list[UnfusedChainDict]
]:
    """Profile *module* and return (summary, op_breakdown, expensive, fusions, unfused_chains)."""
    from sigma.hlo_analysis import format_flops  # noqa: PLC0415
    from sigma.hlo_analysis.perf import aggregate_by_opcode, profile_module  # noqa: PLC0415

    mp = profile_module(module)
    total_flops = mp.total_flops

    # Op breakdown
    opcode_aggs = aggregate_by_opcode(mp)
    op_breakdown: list[OpBreakdownDict] = []
    for agg in sorted(opcode_aggs.values(), key=lambda a: (-a.count, a.opcode)):
        pct = (agg.total_flops / total_flops * 100) if total_flops > 0 else 0
        op_breakdown.append({
            "opcode": agg.opcode,
            "count": agg.count,
            "flops": format_flops(agg.total_flops),
            "flops_raw": agg.total_flops,
            "flops_pct": pct,
        })

    # Expensive ops
    expensive: list[ExpensiveOpDict] = []
    sorted_profiles = sorted(mp.instruction_profiles, key=_get_flops, reverse=True)
    for ip in sorted_profiles[:show_expensive]:
        flops = _get_flops(ip)
        if flops <= 0:
            continue
        shape_str = str(ip.instruction.shape) if ip.instruction.shape else "?"
        expensive.append({
            "name": ip.instruction.name,
            "opcode": str(ip.instruction.opcode),
            "shape": shape_str,
            "flops": format_flops(flops),
            "flops_raw": flops,
            "description": f"{ip.instruction.opcode}",
        })

    n_fusions = sum(str(i.opcode) == "fusion" for i in module.all_instructions)

    summary = HloSummary(
        total_ops=module.instruction_count,
        total_flops=format_flops(total_flops),
        total_flops_raw=total_flops,
        n_fusions=n_fusions,
    )

    # Fusion details
    fusions_list = _collect_fusions(module) if show_fusions else None
    unfused_chains = _detect_unfused_elementwise_chains(module) if show_fusions else []

    return summary, op_breakdown, expensive, fusions_list, unfused_chains


def _save_hlo_text(save_to: str, name: str, extraction: ExtractionResult) -> None:
    """Write HLO text files to *save_to* directory."""
    from pathlib import Path  # noqa: PLC0415

    save_dir = Path(save_to)
    save_dir.mkdir(parents=True, exist_ok=True)
    if extraction.post_opt_text:
        _ = (save_dir / f"{name}_post.hlo").write_text(extraction.post_opt_text)
    if extraction.pre_opt_text:
        _ = (save_dir / f"{name}_pre.mlir").write_text(extraction.pre_opt_text)


_SINGLE_STAGE_NOTES: dict[str, str] = {
    "pre": (
        "Pre-optimization (StableHLO) shows the computation before XLA's "
        "compiler passes. FLOPs here reflect your code's structure directly."
    ),
    "post": (
        "Post-optimization shows the computation after XLA transforms it "
        "(loop unrolling, fusion, inlining). FLOPs may differ significantly "
        "from pre-optimization. Use '--stage both' to compare."
    ),
}


def _compare_stage_flops(
    pre_summary: HloSummary,
    post_summary: HloSummary,
) -> str | None:
    """Compare pre/post FLOP counts and return a human-readable note, or *None*."""
    pre_flops = pre_summary.total_flops_raw
    post_flops = post_summary.total_flops_raw

    if pre_flops == 0:
        if post_flops == 0:
            return None

        return (
            f"Post-optimization reports {post_summary.total_flops} but pre-optimization "
            "reports 0 FLOP. XLA likely expanded implicit operations into explicit ones."
        )
    if post_flops == 0:
        return (
            "XLA optimized the entire computation away (post-optimization reports "
            "0 FLOP). The function may be constant-folded or dead-code eliminated."
        )

    ratio = post_flops / pre_flops

    if _FLOP_RATIO_LOW <= ratio <= _FLOP_RATIO_HIGH:
        # Less than 20% difference -- unremarkable
        return None

    pre_ops = pre_summary.total_ops
    post_ops = post_summary.total_ops

    if ratio > _FLOP_RATIO_HIGH:
        return (
            f"Post-optimization FLOPs are {ratio:.1f}x higher than pre-optimization "
            f"({post_summary.total_flops} vs {pre_summary.total_flops}, "
            f"{post_ops} vs {pre_ops} ops). "
            "This is normal -- XLA unrolls loops, inlines called computations, "
            "and expands higher-level ops into lower-level primitives. "
            "The post-optimization count reflects the actual work the hardware does. "
            "For optimization decisions, use post-optimization FLOPs."
        )

    # ratio < _FLOP_RATIO_LOW — post is lower
    return (
        f"Post-optimization FLOPs are {ratio:.2f}x of pre-optimization "
        f"({post_summary.total_flops} vs {pre_summary.total_flops}, "
        f"{post_ops} vs {pre_ops} ops). "
        "XLA eliminated redundant computation through constant folding, "
        "dead code elimination, or algebraic simplification."
    )


def _build_stage_note(
    stage: str,
    pre_summary: HloSummary | None,
    post_summary: HloSummary | None,
) -> str | None:
    """Build a human-readable note explaining FLOP differences between stages.

    Returns *None* when no note is warranted (single stage with no comparison
    data, or the difference is unremarkable).
    """
    # Single-stage runs: add context about what the stage represents
    if stage in _SINGLE_STAGE_NOTES:
        return _SINGLE_STAGE_NOTES[stage]

    # 'both' mode: compare pre and post
    if pre_summary is None or post_summary is None:
        return None

    return _compare_stage_flops(pre_summary, post_summary)


def _collect_parse_warnings(stage: str, extraction: ExtractionResult) -> list[str]:
    """Collect parse warnings for the requested HLO stage(s)."""
    warnings: list[str] = []
    if stage in {"post", "both"} and extraction.post_opt_parse_error:
        warnings.append(extraction.post_opt_parse_error)
    if stage in {"pre", "both"} and extraction.pre_opt_parse_error:
        warnings.append(extraction.pre_opt_parse_error)
    return warnings


def _resolve_module(stage: str, extraction: ExtractionResult) -> HloMod | None:
    """Pick the HloMod for the requested stage, with fallback for 'both'."""
    module = extraction.post_opt_module if stage != "pre" else extraction.pre_opt_module
    if module is None and stage == "both":
        module = extraction.pre_opt_module
    return module


def _cache_hlo(fx, extraction: ExtractionResult) -> str:
    """Persist extracted HLO text in the perf cache and return the saved path."""
    cache = PerfCache()
    cache_data: dict[str, Any] = {
        "fixture_name": fx.name,
        "has_pre_opt": extraction.pre_opt_text is not None,
        "has_post_opt": extraction.post_opt_text is not None,
    }
    if extraction.post_opt_text:
        cache_data["post_opt_text"] = extraction.post_opt_text
    if extraction.pre_opt_text:
        cache_data["pre_opt_text"] = extraction.pre_opt_text
    return str(cache.save_hlo(fx.name, cache_data, fixture_path=fx.path, import_paths=fx.import_paths))


def _collect_both_summaries(
    stage: str,
    extraction: ExtractionResult,
) -> tuple[HloSummary | None, HloSummary | None]:
    """When *stage* is ``"both"``, analyze pre and post modules to get summaries."""
    if stage != "both":
        return None, None
    pre_summary: HloSummary | None = None
    post_summary: HloSummary | None = None
    if extraction.pre_opt_module is not None:
        pre_summary = _analyze_module(extraction.pre_opt_module, 0, False)[0]
    if extraction.post_opt_module is not None:
        post_summary = _analyze_module(extraction.post_opt_module, 0, False)[0]
    return pre_summary, post_summary


def hlo(
    fixture: str = typer.Argument(..., help="Path to fixture file"),
    stage: str = typer.Option("post", help="HLO stage: pre, post, or both"),
    show_fusions: bool = typer.Option(False, "--show-fusions", help="Show fusion details"),
    show_expensive: int = typer.Option(5, "--show-expensive", help="Number of expensive ops to show"),
    save_to: str | None = typer.Option(None, "--save-to", help="Directory to save HLO text"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Extract and summarize HLO for a function.

    Replaces manual XLA_FLAGS='--xla_dump_to=/tmp/hlo_dump --xla_dump_hlo_as_text' workflows.
    """
    if json_output:
        enable_json_mode()
    fx = load_fixture(fixture)

    try:
        from sigma.jax_lens.extraction import extract_hlo  # noqa: PLC0415
    except ImportError:
        typer.echo("Error: jax-lens or JAX not installed.", err=True)
        raise typer.Exit(1) from None

    if not json_output:
        typer.echo("Compiling fresh HLO...", err=True)
    extraction = extract_hlo(fx.fn, *fx.args, static_argnums=fx.static_argnums, **fx.kwargs)

    parse_warnings = _collect_parse_warnings(stage, extraction)
    module = _resolve_module(stage, extraction)

    if module is not None:
        summary, op_breakdown, expensive, fusions_list, unfused_chains = _analyze_module(
            module, show_expensive, show_fusions
        )
    else:
        summary = HloSummary()
        op_breakdown = []
        expensive = []
        fusions_list = None
        unfused_chains = []

    pre_summary, post_summary = _collect_both_summaries(stage, extraction)
    stage_note = _build_stage_note(stage, pre_summary, post_summary)

    if save_to is not None:
        _save_hlo_text(save_to, fx.name, extraction)

    saved_path = _cache_hlo(fx, extraction)

    hlo_result = HloResult(
        fixture_name=fx.name,
        stage=stage,
        summary=summary,
        pre_summary=pre_summary,
        post_summary=post_summary,
        stage_note=stage_note,
        op_breakdown=tuple(op_breakdown),
        expensive_ops=tuple(expensive),
        fusions=tuple(fusions_list) if fusions_list is not None else None,
        unfused_elementwise_chains=tuple(unfused_chains),
        saved_to=saved_path,
        warnings=tuple(parse_warnings),
    )

    output(hlo_result.to_dict(), json_output, _format_hlo_human, command="hlo")
