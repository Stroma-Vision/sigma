"""Layer norm pattern detection for HLO computations."""

from __future__ import annotations

from sigma.hlo_analysis.graph import DependencyGraph
from sigma.hlo_analysis.patterns._graph_probes import skip_passthrough
from sigma.hlo_analysis.patterns._kinds import DetectedPattern, PatternKind
from sigma.hlo_grammar import HloInstr, Opcode


def _find_variance_reduce(
    rsqrt_name: str, graph: DependencyGraph, instr_map: dict[str, HloInstr], claimed: set[str]
) -> tuple[str | None, str | None]:
    """Find the variance reduce and optional epsilon-add before rsqrt."""
    add_eps_name: str | None = None
    var_reduce_name: str | None = None
    for prod_name, _ in skip_passthrough(rsqrt_name, graph.producers, instr_map):
        prod = instr_map.get(prod_name)
        if prod is None or prod_name in claimed:
            continue
        if prod.opcode == Opcode.ADD:
            add_eps_name = prod_name
            for ap_name, _ in skip_passthrough(add_eps_name, graph.producers, instr_map):
                ap = instr_map.get(ap_name)
                if ap is not None and ap.opcode == Opcode.REDUCE and ap_name not in claimed:
                    var_reduce_name = ap_name
                    break
            break
        if prod.opcode == Opcode.REDUCE:
            var_reduce_name = prod_name
            break
    return add_eps_name, var_reduce_name


def _find_subtract_and_mean(
    var_reduce_name: str, graph: DependencyGraph, instr_map: dict[str, HloInstr], claimed: set[str]
) -> tuple[str | None, str | None]:
    """From variance reduce, trace backward to find subtract and mean reduce."""
    subtract_name: str | None = None
    mean_reduce_name: str | None = None
    for vp_name, _ in skip_passthrough(var_reduce_name, graph.producers, instr_map):
        vp = instr_map.get(vp_name)
        if vp is None or vp_name in claimed:
            continue
        if vp.opcode == Opcode.SUBTRACT:
            subtract_name = vp_name
            break
        if vp.opcode == Opcode.MULTIPLY:
            for mp_name, _ in skip_passthrough(vp_name, graph.producers, instr_map):
                mp = instr_map.get(mp_name)
                if mp is not None and mp.opcode == Opcode.SUBTRACT and mp_name not in claimed:
                    subtract_name = mp_name
                    break
            break

    if subtract_name is not None:
        for sp_name, _ in skip_passthrough(subtract_name, graph.producers, instr_map):
            sp = instr_map.get(sp_name)
            if sp is not None and sp.opcode == Opcode.REDUCE and sp_name not in claimed:
                mean_reduce_name = sp_name
                break

    return subtract_name, mean_reduce_name


def _find_scale_multiply(
    rsqrt_name: str, graph: DependencyGraph, instr_map: dict[str, HloInstr], claimed: set[str]
) -> str | None:
    """Find the scale multiply consuming rsqrt output."""
    for rc_name, _ in skip_passthrough(rsqrt_name, graph.consumers, instr_map):
        rc = instr_map.get(rc_name)
        if rc is not None and rc.opcode == Opcode.MULTIPLY and rc_name not in claimed:
            return rc_name
    return None


def _build_layer_norm_pattern(
    rsqrt_name: str,
    scale_mul_name: str,
    add_eps_name: str | None,
    var_reduce_name: str | None,
    subtract_name: str | None,
    mean_reduce_name: str | None,
) -> DetectedPattern:
    """Build a DetectedPattern for layer norm from constituent names."""
    constituents: set[str] = {rsqrt_name, scale_mul_name}
    for optional in (add_eps_name, var_reduce_name, subtract_name, mean_reduce_name):
        if optional:
            constituents.add(optional)
    confidence = 1.0 if mean_reduce_name and subtract_name else 0.7
    return DetectedPattern(
        kind=PatternKind.LAYER_NORM,
        anchor_instruction=rsqrt_name,
        constituent_instructions=tuple(sorted(constituents)),
        confidence=confidence,
        description=f"layer_norm: rsqrt({rsqrt_name}) with variance reduce and scale multiply",
    )


def detect_layer_norm(
    graph: DependencyGraph, instr_map: dict[str, HloInstr], claimed: set[str]
) -> list[DetectedPattern]:
    """Detect layer norm: look for rsqrt and trace backward for mean/variance."""
    patterns: list[DetectedPattern] = []
    for name, inst in instr_map.items():
        if name in claimed or inst.opcode != Opcode.RSQRT:
            continue
        rsqrt_name = name
        add_eps_name, var_reduce_name = _find_variance_reduce(rsqrt_name, graph, instr_map, claimed)
        if var_reduce_name is None:
            continue
        subtract_name, mean_reduce_name = _find_subtract_and_mean(var_reduce_name, graph, instr_map, claimed)
        scale_mul_name = _find_scale_multiply(rsqrt_name, graph, instr_map, claimed)
        if scale_mul_name is None:
            continue
        pattern = _build_layer_norm_pattern(
            rsqrt_name,
            scale_mul_name,
            add_eps_name,
            var_reduce_name,
            subtract_name,
            mean_reduce_name,
        )
        patterns.append(pattern)
        claimed.update(pattern.constituent_instructions)
    return patterns
