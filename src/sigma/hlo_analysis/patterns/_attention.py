"""Attention pattern detection for HLO computations."""

from __future__ import annotations

from sigma.hlo_analysis.graph import DependencyGraph, extract_subgraph
from sigma.hlo_analysis.patterns._graph_probes import collect_passthrough_between, skip_passthrough
from sigma.hlo_analysis.patterns._kinds import DetectedPattern, PatternKind
from sigma.hlo_grammar import HloInstr, Opcode

_ATTENTION_BETWEEN_THRESHOLD = 10


def _check_attention_between(
    qk_dot: str, cand_name: str, graph: DependencyGraph, instr_map: dict[str, HloInstr]
) -> frozenset[str] | None:
    """Check if subgraph between *qk_dot* and *cand_name* has exp + reduce."""
    backward_from_div = extract_subgraph(graph, cand_name, direction="backward")
    forward_from_qk = extract_subgraph(graph, qk_dot, direction="forward")
    between = backward_from_div & forward_from_qk
    has_exp = any(instr_map[n].opcode == Opcode.EXPONENTIAL for n in between if n in instr_map)
    has_reduce = any(instr_map[n].opcode == Opcode.REDUCE for n in between if n in instr_map)
    return between if has_exp and has_reduce else None


def _find_attention_v_dot(
    qk_dot: str,
    cand_name: str,
    between: frozenset[str],
    graph: DependencyGraph,
    instr_map: dict[str, HloInstr],
    claimed: set[str],
) -> DetectedPattern | None:
    """Find the V dot consuming the softmax output in an attention pattern."""
    div_consumers = skip_passthrough(cand_name, graph.consumers, instr_map, max_hops=6)
    for v_dot_name, _ in div_consumers:
        v_dot = instr_map.get(v_dot_name)
        if v_dot is None or v_dot.opcode != Opcode.DOT or v_dot_name in claimed:
            continue
        constituents = {qk_dot, v_dot_name}
        constituents.update(n for n in between if n in instr_map)
        constituents.update(collect_passthrough_between(cand_name, v_dot_name, graph, instr_map))
        confidence = 1.0 if len(between) <= _ATTENTION_BETWEEN_THRESHOLD else 0.7
        return DetectedPattern(
            kind=PatternKind.ATTENTION,
            anchor_instruction=qk_dot,
            constituent_instructions=tuple(sorted(constituents)),
            confidence=confidence,
            description=f"attention: QK dot({qk_dot}) -> softmax -> V dot({v_dot_name})",
        )
    return None


def detect_attention(
    graph: DependencyGraph, instr_map: dict[str, HloInstr], claimed: set[str]
) -> list[DetectedPattern]:
    """Detect attention: QK^T dot -> softmax-like -> V dot."""
    patterns: list[DetectedPattern] = []
    dot_names = [n for n, i in instr_map.items() if i.opcode == Opcode.DOT and n not in claimed]

    for qk_dot in dot_names:
        if qk_dot in claimed:
            continue
        qk_consumers = skip_passthrough(qk_dot, graph.consumers, instr_map, max_hops=6)
        for cand_name, _ in qk_consumers:
            cand = instr_map.get(cand_name)
            if cand is None or cand_name in claimed:
                continue
            if cand.opcode not in {Opcode.DIVIDE, Opcode.MULTIPLY}:
                continue
            between = _check_attention_between(qk_dot, cand_name, graph, instr_map)
            if between is None:
                continue
            pattern = _find_attention_v_dot(qk_dot, cand_name, between, graph, instr_map, claimed)
            if pattern is not None:
                patterns.append(pattern)
                claimed.update(pattern.constituent_instructions)
                break
    return patterns
