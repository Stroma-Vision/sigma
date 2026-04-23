"""Grouping helpers for HLO cost attribution.

Internal module: extracted from :mod:`sigma.hlo_analysis.perf.cost.attribution`
to keep that module under the 300-line limit.  Not part of the public API.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sigma.hlo_analysis._types import InstrCompMap, SourceLocation, SourceLocationMap
from sigma.hlo_analysis.perf._numeric import pct
from sigma.hlo_analysis.perf._types import InstructionProfile
from sigma.hlo_analysis.perf.cost.models import FusionGroup, LineCost, OpCost
from sigma.hlo_grammar import HloInstr, HloMod, HloShape, classify_instruction
from sigma.pyscope.source import read_source_line

if TYPE_CHECKING:
    from sigma.hlo_analysis.perf.cost.attribution import _ModuleMaps


def _effective_memory(ip: InstructionProfile | None) -> tuple[int | None, int | None]:
    """Return ``(effective_read_bytes, effective_written_bytes)`` from a profile, or ``(None, None)``."""
    if ip and ip.effective_memory is not None:
        return ip.effective_memory.read_bytes, ip.effective_memory.written_bytes
    return None, None


def _resolve_operand_shapes(
    inst: HloInstr,
    comp_imap: dict[str, HloInstr] | None,
) -> tuple[HloShape, ...]:
    """Resolve operand names to their HloShape objects."""
    if comp_imap is None:
        return ()
    return tuple(op_inst.shape for op_name in inst.operand_names if (op_inst := comp_imap.get(op_name)) is not None)


@dataclass(frozen=True, slots=True)
class _GroupResult:
    """Intermediate result from grouping instructions by source line."""

    line_groups: dict[tuple[str, int], list[OpCost]]
    meaningful_ops: int  # total ops excluding structural (parameter, constant)
    mapped_ops: int  # meaningful ops that have a source location
    total_flops: int  # FLOPs across all instructions
    mapped_flops: int  # FLOPs for instructions with a source location
    unmapped_op_count: int = 0  # non-structural ops without a source location
    unmapped_read_bytes: int = 0  # read bytes from unmapped instructions
    unmapped_written_bytes: int = 0  # written bytes from unmapped instructions


@dataclass(frozen=True, slots=True)
class _MemoryTotals:
    """Aggregated naive and effective memory bytes."""

    read_bytes: int
    written_bytes: int
    effective_read_bytes: int | None
    effective_written_bytes: int | None


@dataclass(slots=True)
class _FusionAccum:
    compute_flops: int = 0
    elementwise_flops: int = 0
    compute_ops: int = 0
    elementwise_ops: int = 0
    movement_ops: int = 0


def _aggregate_op_memory(ops: list[OpCost]) -> _MemoryTotals:
    """Aggregate naive and effective memory bytes across ops."""
    rb = sum(op.read_bytes for op in ops)
    wb = sum(op.written_bytes for op in ops)
    has_effective = any(op.effective_read_bytes is not None for op in ops)
    if has_effective:
        eff_rb = sum(op.effective_read_bytes if op.effective_read_bytes is not None else op.read_bytes for op in ops)
        eff_wb = sum(
            op.effective_written_bytes if op.effective_written_bytes is not None else op.written_bytes for op in ops
        )
        return _MemoryTotals(rb, wb, eff_rb, eff_wb)
    return _MemoryTotals(rb, wb, None, None)


def _build_fusion_groups(
    ops: list[OpCost],
    fusion_kind_map: dict[str, str],
) -> tuple[FusionGroup, ...]:
    """Build per-fusion summaries for ops on a single source line."""
    accum: dict[str, _FusionAccum] = {}
    for op in ops:
        if op.fusion_name is None:
            continue
        a = accum.get(op.fusion_name)
        if a is None:
            a = _FusionAccum()
            accum[op.fusion_name] = a
        match op.category:
            case "compute":
                a.compute_flops += op.flops
                a.compute_ops += 1
            case "elementwise":
                a.elementwise_flops += op.flops
                a.elementwise_ops += 1
            case "movement":
                a.movement_ops += 1

    groups = [
        FusionGroup(
            name=fname,
            kind=fusion_kind_map.get(fname, "unknown"),
            compute_flops=a.compute_flops,
            elementwise_flops=a.elementwise_flops,
            movement_ops=a.movement_ops,
            compute_ops=a.compute_ops,
            elementwise_ops=a.elementwise_ops,
        )
        for fname, a in accum.items()
    ]
    groups.sort(key=lambda g: g.compute_flops, reverse=True)
    return tuple(groups)


def _make_op_cost(
    inst: HloInstr,
    ip: InstructionProfile | None,
    loc: SourceLocation | None,
    instr_to_fusion: dict[str, str],
    instr_to_imap: InstrCompMap,
    extract_dtype_fn: Callable[[HloInstr], str | None],
) -> OpCost:
    """Construct an :class:`OpCost` for a single instruction."""
    flops = ip.flops.flops if ip else 0
    read_bytes = ip.memory.read_bytes if ip else 0
    written_bytes = ip.memory.written_bytes if ip else 0
    eff_mem = _effective_memory(ip)
    return OpCost(
        op_name=inst.name,
        opcode=inst.opcode,
        flops=flops,
        operand_shapes=(_resolve_operand_shapes(inst, instr_to_imap.get(inst.name)) if ip else ()),
        result_shape=str(inst.shape),
        source=loc,
        dtype=extract_dtype_fn(inst),
        category=classify_instruction(inst),
        read_bytes=read_bytes,
        written_bytes=written_bytes,
        effective_read_bytes=eff_mem[0],
        effective_written_bytes=eff_mem[1],
        fusion_name=instr_to_fusion.get(inst.name),
    )


def group_ops_by_line(
    module: HloMod,
    ip_map: dict[str, InstructionProfile],
    locations: SourceLocationMap,
    maps: _ModuleMaps,
    extract_dtype_fn: Callable[[HloInstr], str | None],
) -> _GroupResult:
    """Group instructions into per-(file, line) :class:`OpCost` lists."""
    line_groups: dict[tuple[str, int], list[OpCost]] = defaultdict(list)
    mapped_ops = 0
    meaningful_ops = 0
    total_flops = 0
    mapped_flops = 0
    unmapped_op_count = 0
    unmapped_read_bytes = 0
    unmapped_written_bytes = 0
    instr_to_fusion: dict[str, str] = maps.instr_to_fusion
    instr_to_imap = maps.instr_to_imap

    for inst in module.all_instructions:
        ip = ip_map.get(inst.name)
        flops = ip.flops.flops if ip else 0
        total_flops += flops
        is_structural = classify_instruction(inst) == "structural"
        loc = locations.get(inst.name)
        if not is_structural:
            meaningful_ops += 1
        if is_structural and loc is None:
            continue
        if loc is not None:
            if not is_structural:
                mapped_ops += 1
            mapped_flops += flops
            line_groups[loc.file, loc.line].append(
                _make_op_cost(inst, ip, loc, instr_to_fusion, instr_to_imap, extract_dtype_fn)
            )
        elif not is_structural:
            unmapped_op_count += 1
            unmapped_read_bytes += ip.memory.read_bytes if ip else 0
            unmapped_written_bytes += ip.memory.written_bytes if ip else 0

    return _GroupResult(
        line_groups=line_groups,
        meaningful_ops=meaningful_ops,
        mapped_ops=mapped_ops,
        total_flops=total_flops,
        mapped_flops=mapped_flops,
        unmapped_op_count=unmapped_op_count,
        unmapped_read_bytes=unmapped_read_bytes,
        unmapped_written_bytes=unmapped_written_bytes,
    )


def build_line_costs(
    line_groups: dict[tuple[str, int], list[OpCost]],
    total_flops: int,
    fusion_kind_map: dict[str, str] | None = None,
    source_text_for: Callable[[str, int], str] | None = None,
) -> tuple[LineCost, ...]:
    """Build sorted :class:`LineCost` entries from grouped ops.

    Parameters
    ----------
    line_groups : dict[tuple[str, int], list[OpCost]]
        Mapping from ``(file, line)`` to the :class:`OpCost` list for that line.
    total_flops : int
        Module-wide total FLOPs used to compute per-line percentages.
    fusion_kind_map : dict[str, str] | None
        Optional fusion name → kind string mapping.
    source_text_for : Callable[[str, int], str] | None
        Callable ``(file, line) -> str`` returning the source text for a
        given location.  Defaults to a :mod:`linecache` lookup when ``None``.
    """
    if fusion_kind_map is None:
        fusion_kind_map = {}
    get_source = source_text_for if source_text_for is not None else read_source_line
    result: list[LineCost] = []
    for (file, line), ops in line_groups.items():
        line_flops = sum(op.flops for op in ops)
        op_types = tuple(dict.fromkeys(op.opcode for op in ops))  # unique, order-preserving
        source_text = get_source(file, line)
        dtypes = tuple(dict.fromkeys(op.dtype for op in ops if op.dtype is not None))
        compute_flops = sum(op.flops for op in ops if op.category in {"compute", "elementwise"})
        movement_ops = sum(1 for op in ops if op.category == "movement")
        mem = _aggregate_op_memory(ops)
        fusion_groups = _build_fusion_groups(ops, fusion_kind_map)

        from sigma.hlo_analysis.formatting import (  # noqa: PLC0415 (avoid circular import at module level)
            format_shape_summary,
        )

        result.append(
            LineCost(
                file=file,
                line=line,
                source_text=source_text,
                total_flops=line_flops,
                flops_pct=pct(line_flops, total_flops),
                op_types=op_types,
                ops=tuple(ops),
                shape_summary=format_shape_summary(tuple(ops)),
                dtypes=dtypes,
                compute_flops=compute_flops,
                movement_ops=movement_ops,
                read_bytes=mem.read_bytes,
                written_bytes=mem.written_bytes,
                effective_read_bytes=mem.effective_read_bytes,
                effective_written_bytes=mem.effective_written_bytes,
                fusion_groups=fusion_groups,
            )
        )
    result.sort(key=lambda lc: lc.total_flops, reverse=True)
    return tuple(result)
