"""Softmax pattern detection for HLO computations."""

from __future__ import annotations

from sigma.hlo_analysis.graph import DependencyGraph
from sigma.hlo_analysis.patterns._graph_probes import collect_passthrough_between, skip_passthrough
from sigma.hlo_analysis.patterns._kinds import DetectedPattern, PatternKind
from sigma.hlo_grammar import HloInstr, Opcode


def _match_softmax_div(
    reduce_max_name: str,
    sub_name: str,
    exp_name: str,
    rsum_name: str,
    graph: DependencyGraph,
    instr_map: dict[str, HloInstr],
    claimed: set[str],
    *,
    is_max_reduce: bool,
) -> DetectedPattern | None:
    """Match the final divide/multiply in a softmax and build the pattern."""
    for div_name, _ in skip_passthrough(rsum_name, graph.consumers, instr_map):
        div_inst = instr_map.get(div_name)
        if div_inst is None or div_name in claimed:
            continue
        if div_inst.opcode not in {Opcode.DIVIDE, Opcode.MULTIPLY}:
            continue
        constituents = {reduce_max_name, sub_name, exp_name, rsum_name, div_name}
        for a, b in [
            (reduce_max_name, sub_name),
            (sub_name, exp_name),
            (exp_name, rsum_name),
            (rsum_name, div_name),
        ]:
            constituents.update(collect_passthrough_between(a, b, graph, instr_map))
        confidence = 1.0 if is_max_reduce else 0.8
        return DetectedPattern(
            kind=PatternKind.SOFTMAX,
            anchor_instruction=div_name,
            constituent_instructions=tuple(sorted(constituents)),
            confidence=confidence,
            description=f"softmax: reduce_max({reduce_max_name}) -> subtract -> exp -> reduce_sum -> divide({div_name})",
        )
    return None


def _match_exp_reduce_div(
    reduce_max_name: str,
    sub_name: str,
    graph: DependencyGraph,
    instr_map: dict[str, HloInstr],
    claimed: set[str],
    *,
    is_max_reduce: bool,
) -> DetectedPattern | None:
    """Match the exp -> reduce_sum -> divide portion of a softmax pattern."""
    for exp_name, _ in skip_passthrough(sub_name, graph.consumers, instr_map):
        exp_inst = instr_map.get(exp_name)
        if exp_inst is None or exp_inst.opcode != Opcode.EXPONENTIAL or exp_name in claimed:
            continue
        for rsum_name, _ in skip_passthrough(exp_name, graph.consumers, instr_map):
            rsum_inst = instr_map.get(rsum_name)
            if rsum_inst is None or rsum_inst.opcode != Opcode.REDUCE or rsum_name in claimed:
                continue
            result = _match_softmax_div(
                reduce_max_name, sub_name, exp_name, rsum_name, graph, instr_map, claimed, is_max_reduce=is_max_reduce
            )
            if result is not None:
                return result
    return None


def _try_match_softmax_chain(
    reduce_max_name: str,
    graph: DependencyGraph,
    instr_map: dict[str, HloInstr],
    claimed: set[str],
    *,
    is_max_reduce: bool,
) -> DetectedPattern | None:
    """Try to match a softmax chain starting from a reduce_max instruction."""
    for sub_name, _ in skip_passthrough(reduce_max_name, graph.consumers, instr_map):
        sub_inst = instr_map.get(sub_name)
        if sub_inst is None or sub_inst.opcode != Opcode.SUBTRACT or sub_name in claimed:
            continue
        result = _match_exp_reduce_div(
            reduce_max_name, sub_name, graph, instr_map, claimed, is_max_reduce=is_max_reduce
        )
        if result is not None:
            return result
    return None


def detect_softmax(graph: DependencyGraph, instr_map: dict[str, HloInstr], claimed: set[str]) -> list[DetectedPattern]:
    """Detect softmax: reduce_max -> subtract -> exp -> reduce_sum -> divide."""
    for name, inst in instr_map.items():
        if name in claimed or inst.opcode != Opcode.REDUCE:
            continue
        to_apply = inst.attrs.get("to_apply", "")
        is_max_reduce = "max" in to_apply.lower() or "maximum" in to_apply.lower()
        result = _try_match_softmax_chain(name, graph, instr_map, claimed, is_max_reduce=is_max_reduce)
        if result is not None:
            claimed.update(result.constituent_instructions)
            return [result]
    return []
