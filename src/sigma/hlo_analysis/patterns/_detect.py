"""Public entry points for pattern detection in HLO computations."""

from __future__ import annotations

from sigma.hlo_analysis.graph import build_graph, topological_sort
from sigma.hlo_analysis.patterns._activation import detect_gelu, detect_silu
from sigma.hlo_analysis.patterns._attention import detect_attention
from sigma.hlo_analysis.patterns._fusion import detect_unfused_elementwise
from sigma.hlo_analysis.patterns._graph_probes import COMPUTE_OPCODES
from sigma.hlo_analysis.patterns._kinds import DetectedPattern, PatternAnalysis
from sigma.hlo_analysis.patterns._matmul_bias import detect_matmul_bias
from sigma.hlo_analysis.patterns._norm import detect_layer_norm
from sigma.hlo_analysis.patterns._residual import detect_residual
from sigma.hlo_analysis.patterns._softmax import detect_softmax
from sigma.hlo_grammar import HloComp, HloMod


def detect_patterns(computation: HloComp, module: HloMod | None = None) -> PatternAnalysis:
    """Detect high-level patterns in a computation.

    Patterns are detected in priority order so that higher-priority
    patterns claim instructions first.  An instruction cannot belong
    to multiple patterns.
    """
    graph = build_graph(computation)
    instr_map = computation.instruction_map
    topo_order = topological_sort(graph)
    claimed: set[str] = set()

    all_patterns: list[DetectedPattern] = []

    # Priority order: attention > layer_norm > softmax > gelu > silu
    #                 > matmul_bias > residual > unfused_elementwise
    all_patterns.extend(detect_attention(graph, instr_map, claimed))
    all_patterns.extend(detect_layer_norm(graph, instr_map, claimed))
    all_patterns.extend(detect_softmax(graph, instr_map, claimed))
    all_patterns.extend(detect_gelu(graph, instr_map, claimed))
    all_patterns.extend(detect_silu(graph, instr_map, claimed))
    all_patterns.extend(detect_matmul_bias(graph, instr_map, claimed))
    all_patterns.extend(detect_residual(graph, instr_map, topo_order, claimed))
    all_patterns.extend(detect_unfused_elementwise(graph, instr_map, topo_order, claimed, computation))

    unmatched_compute: list[str] = []
    for n in topo_order:
        if n in claimed:
            continue
        inst = instr_map.get(n)
        if inst is not None and inst.opcode in COMPUTE_OPCODES:
            unmatched_compute.append(n)

    return PatternAnalysis(
        patterns=tuple(all_patterns),
        computation_name=computation.name,
        unmatched_compute_ops=tuple(unmatched_compute),
    )


def detect_module_patterns(module: HloMod) -> tuple[PatternAnalysis, ...]:
    """Detect patterns across all computations in a module."""
    return tuple(detect_patterns(comp, module) for comp in module.computations)
