"""``jax-perf focus`` -- Deep analysis of a hot source line."""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sigma.hlo_analysis.perf import HardwareSpec, InstructionProfile, ModuleProfile, RooflinePoint
    from sigma.hlo_grammar import HloInstr, HloMod

import typer

from sigma.hlo_analysis import SourceLocationMap
from sigma.jax_perf.cache import PerfCache, load_fixture
from sigma.jax_perf.commands.focus._facts import extract_facts
from sigma.jax_perf.commands.focus._format import format_focus_human
from sigma.jax_perf.commands.focus._helpers import (
    TRIVIAL_FLOP_PCT,
    get_source_loc,
    ip_cost,
    shape_str_from_dict,
    shape_to_dict,
)
from sigma.jax_perf.commands.focus._repetition import detect_repetition, explain_repetitions
from sigma.jax_perf.commands.focus._suggestions import generate_suggestions
from sigma.jax_perf.commands.focus._walk import build_context_and_walks
from sigma.jax_perf.display import enable_json_mode, output
from sigma.jax_perf.schema import (
    FocusContext,
    FocusInstr,
    FocusInstrSummary,
    FocusNeighbor,
    FocusRepetition,
    FocusResult,
)
from sigma.jax_perf.utils import aggregate_bound, get_extraction, resolve_hw
from sigma.pyscope.source import read_source_line

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_target(target: str) -> tuple[str, int]:
    """Parse ``source_file:line`` into ``(source_file, line_number)``."""
    if ":" not in target:
        typer.echo(f"Error: target must be 'source_file:line', got '{target}'", err=True)
        raise typer.Exit(1)

    idx = target.rfind(":")
    source_file = target[:idx]
    try:
        line_num = int(target[idx + 1 :])
    except ValueError as e:
        typer.echo(f"Error: line number must be an integer, got '{target[idx + 1 :]}'", err=True)
        raise typer.Exit(1) from e

    return source_file, line_num


def _build_instruction_summary(
    focus_instrs: list[FocusInstr],
    total_flops: int,
) -> list[FocusInstrSummary]:
    """Group instructions by opcode, separating compute from trivial ops."""
    groups: dict[str, list[FocusInstr]] = defaultdict(list)
    for fi in focus_instrs:
        groups[fi.opcode].append(fi)

    summaries: list[FocusInstrSummary] = []
    for opcode, instrs in groups.items():
        grp_flops = sum(i.flops for i in instrs)
        shapes = tuple(sorted({shape_str_from_dict(i.shape) for i in instrs}))
        summaries.append(
            FocusInstrSummary(
                opcode=opcode,
                count=len(instrs),
                total_flops=grp_flops,
                shapes=shapes,
            )
        )

    threshold = total_flops * TRIVIAL_FLOP_PCT if total_flops > 0 else 0
    compute = sorted((s for s in summaries if s.total_flops >= threshold), key=lambda s: s.total_flops, reverse=True)
    trivial = sorted((s for s in summaries if s.total_flops < threshold), key=lambda s: s.count, reverse=True)
    return compute + trivial


# ---------------------------------------------------------------------------
# Command — build instruction data + context as separate helpers
# ---------------------------------------------------------------------------


def _build_focus_instrs(  # noqa: PLR0914
    target_instrs: list[HloInstr],
    ip_map: dict[str, InstructionProfile],
    roofline_map: dict[str, RooflinePoint],
    locations: SourceLocationMap,
) -> tuple[list[FocusInstr], int, int, int, list[str]]:
    """Build ``FocusInstr`` list and aggregate totals.

    Returns ``(instrs, total_flops, total_rb, total_wb, bounds)``.
    """
    total_flops = 0
    total_rb = 0
    total_wb = 0
    bounds: list[str] = []
    focus_instrs: list[FocusInstr] = []

    for inst in target_instrs:
        flops, rb, wb = ip_cost(ip_map, inst.name)
        total_flops += flops
        total_rb += rb
        total_wb += wb

        rp = roofline_map.get(inst.name)
        bound = rp.bound if rp else None
        ai = rp.arithmetic_intensity if rp else None
        if bound:
            bounds.append(bound)

        attrs_dict: dict[str, Any] = {}
        for key in ("lhs_contracting_dims", "rhs_contracting_dims", "dimensions"):
            val = inst.get_int_tuple(key)
            if val is not None:
                attrs_dict[key] = list(val)
        for key in ("to_apply", "calls"):
            ref = inst.get_computation_ref(key)
            if ref is not None:
                attrs_dict[key] = ref

        src_file, src_line = get_source_loc(inst.name, locations, inst)
        focus_instrs.append(
            FocusInstr(
                name=inst.name,
                opcode=str(inst.opcode),
                shape=shape_to_dict(inst.shape),
                operand_names=inst.operand_names,
                flops=flops,
                bound=bound,
                arithmetic_intensity=round(ai, 2) if ai is not None else None,
                read_bytes=rb,
                written_bytes=wb,
                attrs=attrs_dict,
                source_line=src_line,
                source_file=src_file,
            )
        )

    focus_instrs.sort(key=lambda fi: fi.flops, reverse=True)
    return focus_instrs, total_flops, total_rb, total_wb, bounds


# ---------------------------------------------------------------------------
# Command entry point
# ---------------------------------------------------------------------------


def _find_target_instrs(
    module: HloMod,
    locations: SourceLocationMap,
    target_line: int,
    source_file: str,
    source_file_resolved: str,
) -> list[HloInstr]:
    """Find all HLO instructions mapped to the target source line."""
    target_instrs: list[HloInstr] = []
    source_name = Path(source_file).name
    for inst in module.all_instructions:
        src_file, src_line = get_source_loc(inst.name, locations, inst)
        if (
            src_line == target_line
            and src_file is not None
            and (
                src_file == source_file_resolved
                or source_file_resolved.endswith(src_file)
                or src_file.endswith(source_name)
            )
        ):
            target_instrs.append(inst)
    return target_instrs


def _build_profile_maps(
    module: HloMod,
    hw_spec: HardwareSpec | None,
) -> tuple[ModuleProfile, dict[str, InstructionProfile], dict[str, RooflinePoint]]:
    """Profile the module and build per-instruction lookup maps.

    Returns ``(module_profile, ip_map, roofline_map)``.
    """
    from sigma.hlo_analysis.perf import profile_module  # noqa: PLC0415

    module_profile = profile_module(module)
    ip_map = {ip.instruction.name: ip for ip in module_profile.instruction_profiles}

    roofline_map: dict[str, RooflinePoint] = {}
    if hw_spec is not None:
        from sigma.hlo_analysis.perf import classify_roofline  # noqa: PLC0415

        roofline_points = classify_roofline(module_profile, hw_spec)
        roofline_map = {rp.instruction_name: rp for rp in roofline_points}

    return module_profile, ip_map, roofline_map


_DEFAULT_DOMINANT_PCT = 1.0  # default min_flops threshold when --trace-all-dominant


def _apply_overlap_hints(
    upstream: list[FocusNeighbor],
    downstream: list[FocusNeighbor],
    roofline_map: dict[str, RooflinePoint],
) -> tuple[list[FocusNeighbor], list[FocusNeighbor]]:
    """Post-process walks to add pipeline overlap hints.

    When a memory-bound upstream op feeds a compute-bound downstream op (or
    vice versa), flag the pair as likely overlapping on the hardware pipeline.
    """
    if not roofline_map:
        return upstream, downstream

    bound_types = {"compute", "memory"}

    # Build a bound lookup from roofline_map
    def _bound(name: str) -> str | None:
        rp = roofline_map.get(name)
        return rp.bound if rp else None

    # For each upstream neighbor that feeds into something, check if that
    # "feeds_into" target has a different bound classification
    new_up: list[FocusNeighbor] = []
    for nb in upstream:
        hint: str | None = None
        up_bound = _bound(nb.name)
        if nb.feeds_into and up_bound in bound_types:
            fi_bound = _bound(nb.feeds_into)
            if fi_bound and fi_bound != up_bound and fi_bound in bound_types:
                hint = f"likely overlaps: {up_bound}-bound feeding {fi_bound}-bound"
        new_up.append(dataclasses.replace(nb, overlap_hint=hint) if hint else nb)

    new_down: list[FocusNeighbor] = []
    for nb in downstream:
        hint = None
        down_bound = _bound(nb.name)
        if nb.consumed_by and down_bound in bound_types:
            cb_bound = _bound(nb.consumed_by)
            if cb_bound and cb_bound != down_bound and cb_bound in bound_types:
                hint = f"likely overlaps: {cb_bound}-bound feeding {down_bound}-bound"
        new_down.append(dataclasses.replace(nb, overlap_hint=hint) if hint else nb)

    return new_up, new_down


def _filter_dominant_instrs(
    target_instrs: list[HloInstr],
    ip_map: dict[str, InstructionProfile],
    module_total_flops: int,
    *,
    trace_all_dominant: bool = False,
    min_flops: float | None = None,
) -> list[HloInstr]:
    """Filter target instructions to only dominant ops.

    When *trace_all_dominant* is set, only instructions above the FLOP threshold
    are kept.  When *min_flops* is ``None`` a default of 1% is used.
    """
    if not trace_all_dominant:
        return target_instrs
    threshold_pct = min_flops if min_flops is not None else _DEFAULT_DOMINANT_PCT
    threshold = module_total_flops * threshold_pct / 100.0 if module_total_flops > 0 else 0.0
    dominant = [inst for inst in target_instrs if ip_cost(ip_map, inst.name)[0] >= threshold]
    # If nothing passes the threshold, fall back to all instructions
    return dominant or target_instrs


def _assemble_result(  # noqa: PLR0914
    fixture_name: str,
    source_file: str,
    target_line: int,
    target_instrs: list[HloInstr],
    target_names: set[str],
    module: HloMod,
    module_profile: ModuleProfile,
    ip_map: dict[str, InstructionProfile],
    roofline_map: dict[str, RooflinePoint],
    locations: SourceLocationMap,
    *,
    hw_spec: HardwareSpec | None,
    upstream_depth: int,
    downstream_depth: int,
    trace_all_dominant: bool = False,
    min_flops: float | None = None,
    filter_wrappers: bool = True,
) -> FocusResult:
    """Build the full ``FocusResult`` from profiled data."""
    from sigma.hlo_analysis import format_flops  # noqa: PLC0415

    walk_instrs = _filter_dominant_instrs(
        target_instrs,
        ip_map,
        module_profile.total_flops,
        trace_all_dominant=trace_all_dominant,
        min_flops=min_flops,
    )
    walk_names = {i.name for i in walk_instrs}

    focus_instrs, total_flops, total_rb, total_wb, bounds = _build_focus_instrs(
        target_instrs,
        ip_map,
        roofline_map,
        locations,
    )
    total_bytes = total_rb + total_wb
    flops_pct = (total_flops / module_profile.total_flops * 100) if module_profile.total_flops > 0 else 0.0

    target_comp = next(
        (comp for comp in module.computations if any(inst.name in comp.instruction_map for inst in target_instrs)),
        None,
    )
    up: list[FocusNeighbor] = []
    down: list[FocusNeighbor] = []
    context: FocusContext | None = None
    repetition: list[FocusRepetition] = []

    if target_comp is not None:
        context, up, down = build_context_and_walks(
            target_comp,
            walk_names,
            upstream_depth,
            downstream_depth,
            locations,
            module,
            ip_map,
            roofline_map=roofline_map,
            hw_spec=hw_spec,
        )
        up, down = _apply_overlap_hints(up, down, roofline_map)
        repetition = detect_repetition(module, target_names, locations)

    imap_all = {inst.name: inst for inst in module.all_instructions}
    facts = extract_facts(target_instrs, up, down, imap_all)

    agg_bound = aggregate_bound(bounds) if bounds else None

    # Build repetition explanations linking to Python source
    rep_explanations = explain_repetitions(repetition, locations, filter_wrappers=filter_wrappers)

    result = FocusResult(
        fixture_name=fixture_name,
        target_file=source_file,
        target_line=target_line,
        source_text=read_source_line(source_file, target_line),
        total_flops=total_flops,
        total_flops_formatted=format_flops(total_flops),
        flops_pct=round(flops_pct, 1),
        aggregate_bound=agg_bound,
        aggregate_ai=round(total_flops / total_bytes, 2) if total_bytes > 0 else None,
        total_read_bytes=total_rb,
        total_written_bytes=total_wb,
        instructions=tuple(focus_instrs),
        upstream=tuple(up),
        downstream=tuple(down),
        context=context,
        repetition=tuple(repetition),
        facts=tuple(facts),
        hw_name=hw_spec.name if hw_spec else None,
        instruction_summary=tuple(_build_instruction_summary(focus_instrs, total_flops)),
        repetition_explanations=tuple(rep_explanations),
    )

    # Generate optimization suggestions from typed objects
    # Build read_bytes_map for reduce size checks
    sug_read_bytes_map = {
        inst.name: ip_map[inst.name].memory.read_bytes for inst in target_instrs if inst.name in ip_map
    }
    if suggestions := tuple(
        generate_suggestions(
            target_instrs,
            roofline_points=tuple(roofline_map.values()) if roofline_map else None,
            hw_spec=hw_spec,
            inside_fusion=bool(context.inside_fusion) if context else False,
            aggregate_bound=agg_bound,
            read_bytes_map=sug_read_bytes_map,
            facts=facts,
            repetition_explanations=rep_explanations,
            instruction_map=imap_all,
        )
    ):
        result = dataclasses.replace(result, suggestions=suggestions)

    return result


def focus(  # noqa: PLR0914
    target: str = typer.Argument(..., help="Target: source_file:line (e.g. perf_fixtures/train_step.py:36)"),
    fixture_path: str | None = typer.Option(
        None, "--fixture", help="Explicit fixture file path (default: inferred from target source file)"
    ),
    hw: str | None = typer.Option(
        None, "--hw", help="Hardware spec: preset name (A100_SXM, H100_SXM, ...) or path to JSON file"
    ),
    upstream: int = typer.Option(3, "--upstream", help="Upstream neighborhood depth"),
    downstream: int = typer.Option(2, "--downstream", help="Downstream neighborhood depth"),
    trace_all_dominant: bool = typer.Option(
        False, "--trace-all-dominant", help="Trace all dominant instructions above the FLOP threshold"
    ),
    min_flops_pct: float | None = typer.Option(
        None, "--min-flops", help="Minimum FLOP %% threshold for dominant instruction tracing (default: 1%%)"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show all detail hidden for readability (structural ops, AI values)"
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Force fresh HLO extraction, bypassing cache"),
    include_wrapper_repetitions: bool = typer.Option(
        False,
        "--include-wrapper-repetitions",
        help="Include wrapper-repetition records in focus output (off by default).",
    ),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Deep analysis of a hot source line."""
    if json_output:
        enable_json_mode()
    source_file, target_line = _parse_target(target)
    effective_fixture = fixture_path or source_file
    fx = load_fixture(effective_fixture)

    hw_spec = resolve_hw(hw)
    extraction = get_extraction(fx, PerfCache(), effective_fixture, no_cache=no_cache, quiet=json_output)

    best = extraction.best_module_and_text()
    module = best[0] if best is not None else None
    raw_text = best[1] if best is not None else None

    if module is None:
        typer.echo("Error: No parsed HLO module available.", err=True)
        raise typer.Exit(1)

    from sigma.hlo_analysis import extract_source_locations  # noqa: PLC0415

    locations = extract_source_locations(module, raw_text or "")
    source_file_resolved = str(Path(source_file).resolve())
    target_instrs = _find_target_instrs(module, locations, target_line, source_file, source_file_resolved)

    if not target_instrs:
        typer.echo(
            f"Warning: No HLO instructions mapped to line {target_line} in {source_file}.\n"
            "Try running 'jax-perf costs' first to find lines with HLO ops.",
            err=True,
        )
        result = FocusResult(
            fixture_name=fx.name,
            target_file=source_file,
            target_line=target_line,
            source_text=read_source_line(source_file, target_line),
            total_flops=0,
            total_flops_formatted="0 FLOP",
            flops_pct=0.0,
            hw_name=hw_spec.name if hw_spec else None,
        )
        output(result.to_dict(), json_output, lambda d: format_focus_human(d, verbose=verbose), command="focus")
        return

    # --min-flops implies --trace-all-dominant
    effective_trace_all = trace_all_dominant or min_flops_pct is not None

    module_profile, ip_map, roofline_map = _build_profile_maps(module, hw_spec)

    result = _assemble_result(
        fx.name,
        source_file,
        target_line,
        target_instrs,
        {i.name for i in target_instrs},
        module,
        module_profile,
        ip_map,
        roofline_map,
        locations,
        hw_spec=hw_spec,
        upstream_depth=upstream,
        downstream_depth=downstream,
        trace_all_dominant=effective_trace_all,
        min_flops=min_flops_pct,
        filter_wrappers=not include_wrapper_repetitions,
    )
    output(result.to_dict(), json_output, lambda d: format_focus_human(d, verbose=verbose), command="focus")
