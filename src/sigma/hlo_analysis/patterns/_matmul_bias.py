"""Matmul + bias pattern detection for HLO computations."""

from __future__ import annotations

from sigma.hlo_analysis.graph import DependencyGraph
from sigma.hlo_analysis.patterns._graph_probes import (
    PASSTHROUGH_OPCODES,
    collect_passthrough_between,
    skip_passthrough,
)
from sigma.hlo_analysis.patterns._kinds import DetectedPattern, PatternKind
from sigma.hlo_grammar import HloInstr, Opcode

_NEAR_HOP_THRESHOLD = 2


def _find_broadcast_operand(
    add_name: str, dot_name: str, graph: DependencyGraph, instr_map: dict[str, HloInstr]
) -> str | None:
    """Find a broadcast operand of add that is not the dot."""
    add_producers = set(graph.producers.get(add_name, ()))
    other_producers = add_producers - {dot_name}
    for op in other_producers:
        op_inst = instr_map.get(op)
        if op_inst is not None and op_inst.opcode == Opcode.BROADCAST:
            return op
        if op_inst is not None and op_inst.opcode in PASSTHROUGH_OPCODES:
            for deeper in graph.producers.get(op, ()):
                d_inst = instr_map.get(deeper)
                if d_inst is not None and d_inst.opcode == Opcode.BROADCAST:
                    return deeper
    return None


def detect_matmul_bias(
    graph: DependencyGraph, instr_map: dict[str, HloInstr], claimed: set[str]
) -> list[DetectedPattern]:
    """Detect matmul + bias: dot -> (broadcast ->) add."""
    patterns: list[DetectedPattern] = []
    for name, inst in instr_map.items():
        if name in claimed or inst.opcode != Opcode.DOT:
            continue
        dot_name = name
        for add_name, hops in skip_passthrough(dot_name, graph.consumers, instr_map):
            add_inst = instr_map.get(add_name)
            if add_inst is None or add_inst.opcode != Opcode.ADD or add_name in claimed:
                continue
            broadcast_name = _find_broadcast_operand(add_name, dot_name, graph, instr_map)
            if broadcast_name is None:
                continue

            constituents: set[str] = {dot_name, add_name, broadcast_name}
            constituents.update(collect_passthrough_between(dot_name, add_name, graph, instr_map))
            confidence = 1.0 if hops <= _NEAR_HOP_THRESHOLD else 0.8
            patterns.append(
                DetectedPattern(
                    kind=PatternKind.MATMUL_BIAS,
                    anchor_instruction=dot_name,
                    constituent_instructions=tuple(sorted(constituents)),
                    confidence=confidence,
                    description=f"matmul_bias: dot({dot_name}) + broadcast bias -> add({add_name})",
                )
            )
            claimed.update(constituents)
            break  # One pattern per dot.
    return patterns
