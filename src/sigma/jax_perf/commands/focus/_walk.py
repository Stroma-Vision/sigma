# src/sigma/jax_perf/commands/focus/_walk.py
"""BFS graph traversal and context building for jax-perf focus."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sigma.hlo_analysis import SourceLocationMap
from sigma.jax_perf.commands.focus._helpers import get_source_loc, ip_cost, shape_to_dict
from sigma.jax_perf.schema import FocusContext, FocusNeighbor

if TYPE_CHECKING:
    from sigma.hlo_analysis.perf import HardwareSpec, InstructionProfile, RooflinePoint
    from sigma.hlo_grammar import HloComp, HloInstr, HloMod


def _roofline_fields(
    name: str,
    flops: int,
    rb: int,
    wb: int,
    roofline_map: dict[str, RooflinePoint],
    hw_spec: HardwareSpec | None,
) -> tuple[float | None, float | None]:
    """Compute ``(arithmetic_intensity, est_ms)`` for a neighbor."""
    rp = roofline_map.get(name)
    ai = rp.arithmetic_intensity if rp else None
    est_ms: float | None = None
    if hw_spec is not None and (flops > 0 or rb + wb > 0):
        time_compute = flops / hw_spec.peak_flops if hw_spec.peak_flops > 0 else 0.0
        time_memory = (rb + wb) / hw_spec.peak_bandwidth if hw_spec.peak_bandwidth > 0 else 0.0
        est_ms = max(time_compute, time_memory) * 1000  # seconds -> ms
    return ai, est_ms


def _seed_queue(
    target_names: set[str],
    imap: dict[str, HloInstr],
    operand_getter: str,
    index: dict[str, list[str]] | None = None,
) -> tuple[set[str], list[tuple[str, int, str]]]:
    """Build initial BFS queue from target instructions.

    *operand_getter* is ``"operand_names"`` (upstream) or unused when *index*
    is provided (downstream via consumer index).
    """
    visited: set[str] = set(target_names)
    queue: list[tuple[str, int, str]] = []
    for tname in target_names:
        if index is not None:
            candidates = index.get(tname, [])
        else:
            inst = imap.get(tname)
            candidates = list(inst.operand_names) if inst is not None else []
        queue.extend((c, 1, tname) for c in candidates if c not in visited)
    return visited, queue


def _build_consumer_index(comp: HloComp) -> dict[str, list[str]]:
    """Map instruction name -> list of instruction names that consume it."""
    consumers: dict[str, list[str]] = defaultdict(list)
    for inst in comp.instructions:
        for op_name in inst.operand_names:
            consumers[op_name].append(inst.name)
    return consumers


def _find_caller(module: HloMod, comp_name: str) -> tuple[HloComp, HloInstr] | None:
    """Find ``(parent_comp, parent_inst)`` that calls *comp_name*."""
    for comp in module.computations:
        for inst in comp.instructions:
            for ref_name in inst.computation_refs.values():
                if ref_name == comp_name:
                    return comp, inst
    return None


def _inspect_fusion(
    inst: HloInstr, module: HloMod, ip_map: dict[str, InstructionProfile]
) -> tuple[str | None, int | None, int | None]:
    """Return ``(kind, inner_op_count, inner_flops)`` for a fusion instruction."""
    from sigma import hlo_grammar  # noqa: PLC0415

    if not isinstance(inst, hlo_grammar.FusionInstr):
        return None, None, None
    kind = str(inst.kind) if inst.kind is not None else None
    comp_name = inst.calls
    if not comp_name:
        return kind, None, None
    comp = module.resolve_computation(comp_name)
    if comp is None:
        return kind, None, None
    inner_flops = sum(ip_map[i.name].flops.flops for i in comp.instructions if i.name in ip_map)
    return kind, len(comp.instructions), inner_flops


def _make_neighbor(
    name: str,
    depth: int,
    inst: HloInstr,
    locations: SourceLocationMap,
    ip_map: dict[str, InstructionProfile],
    roofline_map: dict[str, RooflinePoint] | None,
    hw_spec: HardwareSpec | None,
    *,
    computation: str | None = None,
    feeds_into: str | None = None,
    consumed_by: str | None = None,
    fusion_operand_note: str | None = None,
    kind: str | None = None,
    inner_op_count: int | None = None,
    inner_flops: int | None = None,
) -> FocusNeighbor:
    rm: dict[str, RooflinePoint] = roofline_map or {}
    src_file, src_line = get_source_loc(name, locations, inst)
    flops, rb, wb = ip_cost(ip_map, name)
    ai, est_ms = _roofline_fields(name, flops, rb, wb, rm, hw_spec)
    return FocusNeighbor(
        depth=depth,
        name=name,
        opcode=str(inst.opcode),
        shape=shape_to_dict(inst.shape),
        source_line=src_line,
        source_file=src_file,
        feeds_into=feeds_into,
        consumed_by=consumed_by,
        fusion_operand_note=fusion_operand_note,
        kind=kind,
        inner_op_count=inner_op_count,
        inner_flops=inner_flops,
        flops=flops,
        read_bytes=rb,
        written_bytes=wb,
        computation=computation,
        est_ms=round(est_ms, 4) if est_ms is not None else None,
        arithmetic_intensity=round(ai, 2) if ai is not None else None,
    )


def _walk_upstream(
    target_names: set[str],
    imap: dict[str, HloInstr],
    max_depth: int,
    locations: SourceLocationMap,
    ip_map: dict[str, InstructionProfile],
    computation_name: str | None = None,
    roofline_map: dict[str, RooflinePoint] | None = None,
    hw_spec: HardwareSpec | None = None,
) -> list[FocusNeighbor]:
    """BFS walk backward through operand_names."""
    visited, queue = _seed_queue(target_names, imap, "operand_names")
    neighbors: list[FocusNeighbor] = []
    qi = 0
    while qi < len(queue):
        name, depth, feeds_into = queue[qi]
        qi += 1
        if name in visited or depth > max_depth:
            continue
        visited.add(name)
        inst = imap.get(name)
        if inst is None:
            continue
        neighbors.append(
            _make_neighbor(
                name,
                depth,
                inst,
                locations,
                ip_map,
                roofline_map,
                hw_spec,
                computation=computation_name,
                feeds_into=feeds_into,
            )
        )
        if depth < max_depth:
            queue.extend((op, depth + 1, name) for op in inst.operand_names if op not in visited)
    neighbors.sort(key=lambda n: (n.depth, n.name))
    return neighbors


def _walk_downstream(
    target_names: set[str],
    imap: dict[str, HloInstr],
    consumer_index: dict[str, list[str]],
    max_depth: int,
    locations: SourceLocationMap,
    module: HloMod,
    ip_map: dict[str, InstructionProfile],
    computation_name: str | None = None,
    roofline_map: dict[str, RooflinePoint] | None = None,
    hw_spec: HardwareSpec | None = None,
) -> list[FocusNeighbor]:
    """BFS walk forward through consumers."""
    visited, queue = _seed_queue(target_names, imap, "", index=consumer_index)
    neighbors: list[FocusNeighbor] = []
    qi = 0
    while qi < len(queue):
        name, depth, consumed_by_name = queue[qi]
        qi += 1
        if name in visited or depth > max_depth:
            continue
        visited.add(name)
        inst = imap.get(name)
        if inst is None:
            continue
        kind, inner_op_count, inner_flops = (
            _inspect_fusion(inst, module, ip_map) if str(inst.opcode) == "fusion" else (None, None, None)
        )
        neighbors.append(
            _make_neighbor(
                name,
                depth,
                inst,
                locations,
                ip_map,
                roofline_map,
                hw_spec,
                computation=computation_name,
                consumed_by=consumed_by_name,
                kind=kind,
                inner_op_count=inner_op_count,
                inner_flops=inner_flops,
            )
        )
        if depth < max_depth:
            queue.extend((c, depth + 1, name) for c in consumer_index.get(name, []) if c not in visited)
    neighbors.sort(key=lambda n: (n.depth, n.name))
    return neighbors


def _build_param_map(target_comp: HloComp) -> dict[int, str]:
    """Map parameter index -> parameter instruction name inside a computation."""
    param_map: dict[int, str] = {}
    for inst in target_comp.instructions:
        if str(inst.opcode) == "parameter":
            param_idx = inst.get_int("parameter_number")
            if param_idx is not None:
                param_map[param_idx] = inst.name
    return param_map


def _build_escape_upstream(
    parent_inst: HloInstr,
    parent_comp: HloComp,
    target_comp: HloComp,
    max_depth: int,
    locations: SourceLocationMap,
    ip_map: dict[str, InstructionProfile],
    roofline_map: dict[str, RooflinePoint] | None = None,
    hw_spec: HardwareSpec | None = None,
) -> list[FocusNeighbor]:
    """Walk upstream from the caller instruction in the parent computation."""
    parent_imap = parent_comp.instruction_map
    param_map = _build_param_map(target_comp)
    visited: set[str] = {parent_inst.name}
    queue: list[tuple[str, int, str, str | None]] = []
    for idx, op_name in enumerate(parent_inst.operand_names):
        if op_name not in visited:
            param_name = param_map.get(idx)
            note = f"fusion operand {idx} (= {param_name} inside)" if param_name else f"fusion operand {idx}"
            queue.append((op_name, 1, parent_inst.name, note))
    neighbors: list[FocusNeighbor] = []
    qi = 0
    while qi < len(queue):
        name, depth, feeds_into, fusion_note = queue[qi]
        qi += 1
        if name in visited or depth > max_depth:
            continue
        visited.add(name)
        inst = parent_imap.get(name)
        if inst is None:
            continue
        neighbors.append(
            _make_neighbor(
                name,
                depth,
                inst,
                locations,
                ip_map,
                roofline_map,
                hw_spec,
                computation=parent_comp.name,
                feeds_into=feeds_into,
                fusion_operand_note=fusion_note,
            )
        )
        if depth < max_depth:
            queue.extend((op, depth + 1, name, None) for op in inst.operand_names if op not in visited)
    neighbors.sort(key=lambda n: (n.depth, n.name))
    return neighbors


def _build_escape_downstream(
    parent_inst: HloInstr,
    parent_comp: HloComp,
    max_depth: int,
    locations: SourceLocationMap,
    module: HloMod,
    ip_map: dict[str, InstructionProfile],
    roofline_map: dict[str, RooflinePoint] | None = None,
    hw_spec: HardwareSpec | None = None,
) -> list[FocusNeighbor]:
    """Walk downstream from the caller instruction in the parent computation.

    Works for both fusion and non-fusion callers (e.g. while bodies).
    """
    consumer_index = _build_consumer_index(parent_comp)
    return _walk_downstream(
        {parent_inst.name},
        parent_comp.instruction_map,
        consumer_index,
        max_depth,
        locations,
        module,
        ip_map,
        computation_name=parent_comp.name,
        roofline_map=roofline_map,
        hw_spec=hw_spec,
    )


@dataclass(frozen=True, slots=True)
class _CallerInfo:
    inside_loop: bool = False
    inside_fusion: bool = False
    called_by: str | None = None
    caller_opcode: str | None = None
    caller_fusion_kind: str | None = None
    inner_op_count: int | None = None


def _trace_non_entry_caller(
    target_comp: HloComp,
    module: HloMod,
    ip_map: dict[str, InstructionProfile],
    upstream_depth: int,
    downstream_depth: int,
    locations: SourceLocationMap,
    roofline_map: dict[str, RooflinePoint] | None = None,
    hw_spec: HardwareSpec | None = None,
) -> tuple[_CallerInfo, list[FocusNeighbor], list[FocusNeighbor]]:
    """Trace the caller of a non-entry computation and build escape walks."""
    caller = _find_caller(module, target_comp.name)
    if caller is None:
        return _CallerInfo(), [], []

    parent_comp, parent_inst = caller
    opcode = str(parent_inst.opcode)
    inside_fusion = opcode == "fusion"
    caller_fusion_kind: str | None = None
    if inside_fusion:
        fk, _, _ = _inspect_fusion(parent_inst, module, ip_map)
        caller_fusion_kind = fk

    info = _CallerInfo(
        inside_loop=opcode == "while",
        inside_fusion=inside_fusion,
        called_by=parent_inst.name,
        caller_opcode=opcode,
        caller_fusion_kind=caller_fusion_kind,
        inner_op_count=len(target_comp.instructions),
    )
    extra_up = _build_escape_upstream(
        parent_inst,
        parent_comp,
        target_comp,
        upstream_depth,
        locations,
        ip_map,
        roofline_map=roofline_map,
        hw_spec=hw_spec,
    )
    extra_down = _build_escape_downstream(
        parent_inst,
        parent_comp,
        downstream_depth,
        locations,
        module,
        ip_map,
        roofline_map=roofline_map,
        hw_spec=hw_spec,
    )
    return info, extra_up, extra_down


def _detect_entry_callers(target_comp: HloComp, module: HloMod) -> tuple[bool, bool]:
    """Check if an entry computation is called by while or fusion instructions."""
    inside_loop = False
    inside_fusion = False
    for comp in module.computations:
        for inst in comp.instructions:
            if target_comp.name in inst.computation_refs.values():
                opcode = str(inst.opcode)
                if opcode == "while":
                    inside_loop = True
                elif opcode == "fusion":
                    inside_fusion = True
    return inside_loop, inside_fusion


def build_context_and_walks(
    target_comp: HloComp,
    target_names: set[str],
    upstream_depth: int,
    downstream_depth: int,
    locations: SourceLocationMap,
    module: HloMod,
    ip_map: dict[str, InstructionProfile],
    roofline_map: dict[str, RooflinePoint] | None = None,
    hw_spec: HardwareSpec | None = None,
) -> tuple[FocusContext, list[FocusNeighbor], list[FocusNeighbor]]:
    """Build context, upstream, and downstream walks for a target computation."""
    imap = target_comp.instruction_map
    consumer_index = _build_consumer_index(target_comp)

    up = _walk_upstream(
        target_names,
        imap,
        upstream_depth,
        locations,
        ip_map,
        target_comp.name,
        roofline_map=roofline_map,
        hw_spec=hw_spec,
    )
    down = _walk_downstream(
        target_names,
        imap,
        consumer_index,
        downstream_depth,
        locations,
        module,
        ip_map,
        target_comp.name,
        roofline_map=roofline_map,
        hw_spec=hw_spec,
    )

    if not target_comp.is_entry:
        caller_info, extra_up, extra_down = _trace_non_entry_caller(
            target_comp,
            module,
            ip_map,
            upstream_depth,
            downstream_depth,
            locations,
            roofline_map=roofline_map,
            hw_spec=hw_spec,
        )
        up.extend(extra_up)
        down.extend(extra_down)
        ctx = FocusContext(
            computation=target_comp.name,
            is_entry=False,
            inside_loop=caller_info.inside_loop,
            inside_fusion=caller_info.inside_fusion,
            called_by=caller_info.called_by,
            caller_opcode=caller_info.caller_opcode,
            caller_fusion_kind=caller_info.caller_fusion_kind,
            inner_op_count=caller_info.inner_op_count,
        )
    else:
        inside_loop, inside_fusion = _detect_entry_callers(target_comp, module)
        ctx = FocusContext(
            computation=target_comp.name,
            is_entry=True,
            inside_loop=inside_loop,
            inside_fusion=inside_fusion,
        )

    return ctx, up, down
