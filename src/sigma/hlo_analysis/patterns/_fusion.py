"""Unfused elementwise chain pattern detection for HLO computations."""

from __future__ import annotations

from sigma.hlo_analysis.graph import DependencyGraph
from sigma.hlo_analysis.patterns._graph_probes import is_elementwise
from sigma.hlo_analysis.patterns._kinds import DetectedPattern, PatternKind
from sigma.hlo_grammar import HloComp, HloInstr, Opcode

_MIN_UNFUSED_CHAIN = 3


def _is_unclaimed_elementwise(name: str, claimed: set[str], instr_map: dict[str, HloInstr]) -> bool:
    if name in claimed:
        return False
    inst = instr_map.get(name)
    return inst is not None and is_elementwise(inst) and inst.opcode != Opcode.FUSION


def _build_elementwise_chain(
    start: str, graph: DependencyGraph, instr_map: dict[str, HloInstr], claimed: set[str], visited: set[str]
) -> list[str]:
    """Build a chain of elementwise ops starting from *start*."""
    chain: list[str] = [start]
    visited.add(start)
    current = start
    while True:
        next_node: str | None = next(
            (
                c
                for c in graph.consumers.get(current, ())
                if c not in visited and _is_unclaimed_elementwise(c, claimed, instr_map)
            ),
            None,
        )
        if next_node is None:
            break
        chain.append(next_node)
        visited.add(next_node)
        current = next_node
    return chain


def detect_unfused_elementwise(
    graph: DependencyGraph,
    instr_map: dict[str, HloInstr],
    topo_order: tuple[str, ...],
    claimed: set[str],
    computation: HloComp,
) -> list[DetectedPattern]:
    """Detect chains of 3+ elementwise ops not inside a fusion."""
    if not computation.is_entry:
        return []

    patterns: list[DetectedPattern] = []
    visited: set[str] = set()

    for start in topo_order:
        if start in visited or not _is_unclaimed_elementwise(start, claimed, instr_map):
            continue
        chain = _build_elementwise_chain(start, graph, instr_map, claimed, visited)
        if len(chain) >= _MIN_UNFUSED_CHAIN:
            patterns.append(
                DetectedPattern(
                    kind=PatternKind.UNFUSED_ELEMENTWISE,
                    anchor_instruction=chain[0],
                    constituent_instructions=tuple(chain),
                    confidence=1.0,
                    description=f"unfused elementwise chain: {len(chain)} ops starting at {chain[0]}",
                )
            )
            claimed.update(chain)
    return patterns
