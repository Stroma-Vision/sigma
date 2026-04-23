"""GELU and SiLU activation pattern detection for HLO computations."""

from __future__ import annotations

from sigma.hlo_analysis.graph import DependencyGraph
from sigma.hlo_analysis.patterns._graph_probes import skip_passthrough
from sigma.hlo_analysis.patterns._kinds import DetectedPattern, PatternKind
from sigma.hlo_grammar import HloInstr, Opcode


def _match_gelu_multiply_chain(
    activation_name: str,
    add_name: str,
    activation_opcode: Opcode,
    graph: DependencyGraph,
    instr_map: dict[str, HloInstr],
    claimed: set[str],
) -> DetectedPattern | None:
    """Match the multiply chain after erf/tanh + add in a GELU pattern."""
    for mul_name, _ in skip_passthrough(add_name, graph.consumers, instr_map):
        mul_inst = instr_map.get(mul_name)
        if mul_inst is None or mul_inst.opcode != Opcode.MULTIPLY or mul_name in claimed:
            continue
        constituents = {activation_name, add_name, mul_name}
        # Check for an outer multiply (the 0.5 scale).
        outer_mul: str | None = None
        for om_name, _ in skip_passthrough(mul_name, graph.consumers, instr_map):
            om_inst = instr_map.get(om_name)
            if om_inst is not None and om_inst.opcode == Opcode.MULTIPLY and om_name not in claimed:
                outer_mul = om_name
                break
        if outer_mul:
            constituents.add(outer_mul)
            anchor = outer_mul
        else:
            anchor = mul_name

        activation_type = "erf" if activation_opcode == Opcode.ERF else "tanh"
        confidence = 1.0 if activation_opcode == Opcode.ERF else 0.9
        return DetectedPattern(
            kind=PatternKind.GELU,
            anchor_instruction=anchor,
            constituent_instructions=tuple(sorted(constituents)),
            confidence=confidence,
            description=f"gelu ({activation_type}): {activation_name} -> add -> multiply({anchor})",
        )
    return None


def detect_gelu(graph: DependencyGraph, instr_map: dict[str, HloInstr], claimed: set[str]) -> list[DetectedPattern]:
    """Detect GELU: x * 0.5 * (1 + erf(x / sqrt(2))) or tanh approximation."""
    for name, inst in instr_map.items():
        if name in claimed or inst.opcode not in {Opcode.ERF, Opcode.TANH}:
            continue
        activation_name = name
        for add_name, _ in skip_passthrough(activation_name, graph.consumers, instr_map):
            add_inst = instr_map.get(add_name)
            if add_inst is None or add_inst.opcode != Opcode.ADD or add_name in claimed:
                continue
            result = _match_gelu_multiply_chain(activation_name, add_name, inst.opcode, graph, instr_map, claimed)
            if result is not None:
                claimed.update(result.constituent_instructions)
                return [result]
    return []


def detect_silu(graph: DependencyGraph, instr_map: dict[str, HloInstr], claimed: set[str]) -> list[DetectedPattern]:
    """Detect SiLU/Swish: logistic(x) * x."""
    for name, inst in instr_map.items():
        if name in claimed or inst.opcode != Opcode.LOGISTIC:
            continue
        sigmoid_name = name
        sigmoid_inputs = set(graph.producers.get(sigmoid_name, ()))
        for mul_name, _ in skip_passthrough(sigmoid_name, graph.consumers, instr_map):
            mul_inst = instr_map.get(mul_name)
            if mul_inst is None or mul_inst.opcode != Opcode.MULTIPLY or mul_name in claimed:
                continue
            mul_producers = set(graph.producers.get(mul_name, ()))
            other_producers = mul_producers - {sigmoid_name}
            if other_producers & sigmoid_inputs:
                constituents = (sigmoid_name, mul_name)
                pattern = DetectedPattern(
                    kind=PatternKind.SILU,
                    anchor_instruction=mul_name,
                    constituent_instructions=tuple(sorted(constituents)),
                    confidence=1.0,
                    description=f"silu: logistic({sigmoid_name}) * x -> {mul_name}",
                )
                claimed.update(constituents)
                return [pattern]
    return []
