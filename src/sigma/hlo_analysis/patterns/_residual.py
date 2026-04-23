"""Residual connection pattern detection for HLO computations."""

from __future__ import annotations

from sigma.hlo_analysis.graph import DependencyGraph
from sigma.hlo_analysis.patterns._kinds import DetectedPattern, PatternKind
from sigma.hlo_grammar import HloInstr, Opcode

_MIN_RESIDUAL_GAP = 5
_RESIDUAL_GAP_FRACTION = 0.2

_EXPECTED_RESIDUAL_INPUTS = 2


def detect_residual(
    graph: DependencyGraph, instr_map: dict[str, HloInstr], topo_order: tuple[str, ...], claimed: set[str]
) -> list[DetectedPattern]:
    """Detect residual connections: add where operands have large topological gap."""
    patterns: list[DetectedPattern] = []
    topo_index = {name: i for i, name in enumerate(topo_order)}

    for name, inst in instr_map.items():
        if name in claimed or inst.opcode != Opcode.ADD:
            continue
        producers = graph.producers.get(name, ())
        if len(producers) != _EXPECTED_RESIDUAL_INPUTS:
            continue
        idx0 = topo_index.get(producers[0])
        idx1 = topo_index.get(producers[1])
        if idx0 is None or idx1 is None:
            continue
        gap = abs(idx0 - idx1)
        total = len(topo_order)
        threshold = max(_MIN_RESIDUAL_GAP, total * _RESIDUAL_GAP_FRACTION)
        if gap >= threshold:
            earlier = producers[0] if idx0 < idx1 else producers[1]
            confidence = min(1.0, gap / total + 0.3)
            patterns.append(
                DetectedPattern(
                    kind=PatternKind.RESIDUAL,
                    anchor_instruction=name,
                    constituent_instructions=(name,),
                    confidence=round(confidence, 2),
                    description=f"residual: add({name}) skip-connects {earlier} (gap={gap} ops)",
                )
            )
            claimed.add(name)
    return patterns
