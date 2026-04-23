"""Formatting/display helpers for ``jax-perf focus``."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import cast

from sigma.jax_perf.commands.focus._helpers import TRIVIAL_FLOP_PCT, shape_str_from_dict
from sigma.jax_perf.display import format_bytes
from sigma.jax_perf.schema import FocusNeighborDict, FocusRepetitionDict, FocusResultData

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_REP_INSTANCES_SHOWN = 4
_MAX_REP_LINES_SHOWN = 5
_MAX_REP_GROUPS_SHOWN = 5

# Opcodes that are always repeated in multi-layer models and are not optimization targets.
_STRUCTURAL_OPCODES: frozenset[str] = frozenset({
    "parameter",
    "constant",
    "bitcast",
    "broadcast",
    "get-tuple-element",
    "tuple",
    "get-dimension-size",
})


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _fmt_header(data: FocusResultData, fmt_flops: Callable[[int], str], *, verbose: bool = False) -> list[str]:
    """Format the header/summary section."""
    target_file = data.get("target_file", "?")
    target_line = data.get("target_line", "?")
    source_text = data.get("source_text", "").rstrip()

    lines: list[str] = [
        f"  Focus: {target_file}:{target_line}",
        f"  {source_text}",
    ]
    parts = [f"Total: {data.get('total_flops_formatted', '0 FLOP')} ({data.get('flops_pct', 0):.1f}%)"]
    if bound := data.get("aggregate_bound"):
        parts.append(bound.upper())
    ai = data.get("aggregate_ai")
    if verbose and ai is not None:
        parts.append(f"AI={ai:.1f}")
    parts.append(
        f"R:{format_bytes(data.get('total_read_bytes', 0))} W:{format_bytes(data.get('total_written_bytes', 0))}"
    )
    lines.extend((f"  {'  '.join(parts)}", "  " + "\u2500" * 64))
    return lines


def _fmt_instruction_summary(data: FocusResultData, fmt_flops: Callable[[int], str]) -> list[str]:
    """Compact 1-line instruction summary for default (non-verbose) output."""
    summaries = data.get("instruction_summary", [])
    total_flops_raw = data.get("total_flops", 0)
    threshold = total_flops_raw * TRIVIAL_FLOP_PCT if total_flops_raw > 0 else 0

    if not summaries:
        return []

    compute = [s for s in summaries if s.get("total_flops", 0) >= threshold]
    trivial = [s for s in summaries if s.get("total_flops", 0) < threshold]
    compute_parts = [f"{s['count']}x {s['opcode']}" for s in compute]
    total_compute = sum(s["count"] for s in compute)
    total_trivial = sum(s["count"] for s in trivial)

    parts: list[str] = []
    if compute_parts:
        parts.append(f"{total_compute} compute op{'s' if total_compute != 1 else ''} ({', '.join(compute_parts)})")
    if total_trivial:
        parts.append(f"{total_trivial} data movement op{'s' if total_trivial != 1 else ''}")
    return ["", f"  Instructions: {', '.join(parts)}"] if parts else []


def _fmt_instructions(data: FocusResultData, fmt_flops: Callable[[int], str], *, verbose: bool = False) -> list[str]:
    """Format the instructions section with compute/trivial grouping."""
    instrs = data.get("instructions", [])
    if not instrs:
        return []

    total_flops_raw = data.get("total_flops", 0)
    threshold = total_flops_raw * TRIVIAL_FLOP_PCT if total_flops_raw > 0 else 0

    lines: list[str] = ["", f"  Instructions on this line ({len(instrs)} total):"]
    compute = [i for i in instrs if i.get("flops", 0) >= threshold]
    trivial = [i for i in instrs if i.get("flops", 0) < threshold]

    if compute:
        lines.append("    Compute:")
        for inst in compute:
            shape_str = shape_str_from_dict(inst.get("shape", {}))
            flops = fmt_flops(inst.get("flops", 0))
            parts = [f"      {inst.get('name', '?'):<16} {shape_str:<16} {inst.get('opcode', '?'):<12} {flops:>12}"]
            if inst.get("bound"):
                parts.append(f"  {inst['bound'].upper()}")
            if verbose and inst.get("arithmetic_intensity") is not None:
                parts.append(f"  AI={inst['arithmetic_intensity']:.1f}")
            lines.append("".join(parts))

    if trivial:
        trivial_flops = sum(i.get("flops", 0) for i in trivial)
        grps: dict[str, int] = defaultdict(int)
        for i in trivial:
            grps[i.get("opcode", "?")] += 1
        group_strs = [f"{cnt}x {op}" for op, cnt in sorted(grps.items(), key=lambda x: x[1], reverse=True)]
        lines.extend((
            f"    Data movement ({len(trivial)} ops, {fmt_flops(trivial_flops)}):",
            f"      {', '.join(group_strs)}",
        ))

    return lines


def _fmt_neighbor_entry(  # noqa: PLR0914
    nb: FocusNeighborDict, direction: str, fmt_flops: Callable[[int], str], *, verbose: bool = False
) -> str:
    """Format a single upstream/downstream neighbor line."""
    depth = nb.get("depth", 0)
    name = nb.get("name", "?")
    shape_str = shape_str_from_dict(nb.get("shape", {}))
    opcode = nb.get("opcode", "?")
    sl = nb.get("source_line")
    loc_str = f" (line {sl})" if sl is not None else ""
    nb_flops = nb.get("flops", 0)
    flops_str = f"  {fmt_flops(nb_flops)}" if nb_flops else ""

    rb = nb.get("read_bytes", 0)
    wb = nb.get("written_bytes", 0)
    bytes_str = f"  R:{format_bytes(rb)} W:{format_bytes(wb)}" if rb or wb else ""
    est_ms = nb.get("est_ms")
    est_str = f"  ~{est_ms:.3f}ms" if est_ms is not None else ""

    ai = nb.get("arithmetic_intensity")
    ai_str = f"  AI={ai:.1f}" if verbose and ai is not None else ""

    hint = nb.get("overlap_hint")
    hint_str = f"  [{hint}]" if hint else ""

    if direction == "upstream":
        feeds = nb.get("feeds_into", "")
        note = nb.get("fusion_operand_note")
        note_str = f"  [{note}]" if note else ""
        return (
            f"    [{depth}] {name:<16} {shape_str:<16} {opcode:<12}"
            f"{flops_str}{bytes_str}{est_str}{ai_str}"
            f" <- feeds {feeds}{loc_str}{note_str}{hint_str}"
        )

    # downstream
    extra = ""
    if nb.get("kind"):
        extra += f"  {nb['kind']}"
    if nb.get("inner_op_count"):
        extra += f"  {nb['inner_op_count']} ops"
    if nb.get("inner_flops"):
        extra += f"  {fmt_flops(nb['inner_flops'])}"
    return (
        f"    [{depth}] {name:<16} {shape_str:<16} {opcode:<12}"
        f"{flops_str}{bytes_str}{est_str}{ai_str}{extra}{loc_str}{hint_str}"
    )


def _fmt_neighbors(
    data: FocusResultData, key: str, label: str, fmt_flops: Callable[[int], str], *, verbose: bool = False
) -> list[str]:
    """Format upstream or downstream neighbor section."""
    raw = data.get(key, [])
    nbs: list[FocusNeighborDict] = cast(list, raw) if isinstance(raw, list) else []
    if not nbs:
        return []

    lines: list[str] = [""]
    by_comp: dict[str | None, list[FocusNeighborDict]] = defaultdict(list)
    for nb in nbs:
        by_comp[nb.get("computation")].append(nb)

    for comp_name, group in by_comp.items():
        comp_label = f" (in {comp_name})" if comp_name else ""
        local_max = max(n.get("depth", 0) for n in group)
        lines.append(f"  {label} ({local_max} level{'s' if local_max != 1 else ''}){comp_label}:")
        lines.extend(_fmt_neighbor_entry(nb, key, fmt_flops, verbose=verbose) for nb in group)

    return lines


def _fmt_context(data: FocusResultData) -> list[str]:
    """Format the context section."""
    ctx = data.get("context")
    if not ctx:
        return []

    entry_str = " (ENTRY)" if ctx.get("is_entry") else ""
    lines: list[str] = [
        "",
        "  Context:",
        f"    Computation: {ctx.get('computation', '?')}{entry_str}",
    ]
    if called_by := ctx.get("called_by"):
        caller_desc = f"{called_by} ({ctx.get('caller_opcode', '?')}"
        if ctx.get("caller_fusion_kind"):
            caller_desc += f", {ctx['caller_fusion_kind']}"
        lines.append(f"    Called by: {caller_desc}) in ENTRY")

    lines.append(f"    Loop: {'yes' if ctx.get('inside_loop') else 'none'}")
    inner_ops = ctx.get("inner_op_count")
    if ctx.get("inside_fusion") and inner_ops:
        lines.append(f"    Fusion: yes ({inner_ops} inner ops)")
    else:
        lines.append(f"    Fusion: {'yes' if ctx.get('inside_fusion') else 'none'}")

    return lines


def _filter_repetitions(reps: list[FocusRepetitionDict], *, verbose: bool = False) -> list[FocusRepetitionDict]:
    """Filter repetition entries, removing structural ops unless verbose."""
    if verbose:
        return reps
    return [r for r in reps if r.get("opcode", "") not in _STRUCTURAL_OPCODES]


def _fmt_repetition(data: FocusResultData, *, verbose: bool = False) -> list[str]:
    """Format the repetition section."""
    reps = _filter_repetitions(data.get("repetition", []), verbose=verbose)
    if not reps:
        return []

    shown_reps = reps if verbose else reps[:_MAX_REP_GROUPS_SHOWN]
    hidden_count = len(reps) - len(shown_reps)

    lines: list[str] = ["", "  Repetition:"]
    for rep in shown_reps:
        dims = rep.get("shape_dims", [])
        dims_str = f"[{','.join(str(d) for d in dims)}]" if dims else ""
        instances = rep.get("instances", [])
        inst_parts: list[str] = []
        for inst in instances[:_MAX_REP_INSTANCES_SHOWN]:
            name = inst.get("name", "?")
            sl = inst.get("source_line")
            ct = inst.get("computation_type")
            suffix = ""
            if sl is not None:
                suffix = f" (line {sl}" + (f", {ct}" if ct and ct != "entry" else "") + ")"
            elif ct and ct != "entry":
                suffix = f" ({ct})"
            inst_parts.append(f"{name}{suffix}")
        trail = ", ..." if len(instances) > _MAX_REP_INSTANCES_SHOWN else ""
        lines.append(f"    {rep.get('count', 0)}x {rep.get('opcode', '?')} {dims_str}: {', '.join(inst_parts)}{trail}")

    if hidden_count > 0:
        lines.append(
            f"    ... and {hidden_count} more repetition group{'s' if hidden_count != 1 else ''} (use --verbose to see all)"
        )

    return lines


def _fmt_repetition_explanations(data: FocusResultData, *, verbose: bool = False) -> list[str]:
    """Format the repetition explanations section.

    Structural opcodes (parameter, broadcast, bitcast, etc.) are hidden by
    default and only shown when *verbose* is ``True``.
    """
    expls = data.get("repetition_explanations", [])
    if not expls:
        return []

    if not verbose:
        expls = [e for e in expls if not any(e.get("pattern", "").startswith(op) for op in _STRUCTURAL_OPCODES)]
    if not expls:
        return []

    lines: list[str] = ["", "  Repetition origin:"]
    lines.extend(f"    - {explanation}" for expl in expls if (explanation := expl.get("explanation", "")))

    return lines


# ---------------------------------------------------------------------------
# Main formatter
# ---------------------------------------------------------------------------


def format_focus_human(data: FocusResultData, *, verbose: bool = False) -> str:
    """Format focus result for human output.

    Default: compact view with header, suggestions, instruction summary,
    context, and facts.  ``--verbose`` adds the full instruction table,
    upstream/downstream neighbors, and repetition analysis.
    """
    from sigma.hlo_analysis import format_flops  # noqa: PLC0415

    lines: list[str] = []
    lines.extend(_fmt_header(data, format_flops, verbose=verbose))

    if suggestions := data.get("suggestions", []):
        lines.extend(("", "  Suggestions:"))
        lines.extend(f"    [{sug.get('priority', '?')}] {sug.get('message', '')}" for sug in suggestions)

    if verbose:
        lines.extend(_fmt_instructions(data, format_flops, verbose=verbose))
        lines.extend(_fmt_neighbors(data, "upstream", "Upstream", format_flops, verbose=verbose))
        lines.extend(_fmt_neighbors(data, "downstream", "Downstream", format_flops, verbose=verbose))
    else:
        lines.extend(_fmt_instruction_summary(data, format_flops))

    lines.extend(_fmt_context(data))

    if verbose:
        lines.extend(_fmt_repetition(data, verbose=verbose))
        lines.extend(_fmt_repetition_explanations(data, verbose=verbose))

    if facts := data.get("facts", []):
        lines.extend(("", "  Facts:"))
        lines.extend(f"    - {fact.get('note', '')}" for fact in facts)

    return "\n".join(lines)
