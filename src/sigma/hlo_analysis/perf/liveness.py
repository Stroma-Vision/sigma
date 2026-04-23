"""Liveness-based peak memory estimation for HLO computations.

Estimates peak memory usage by tracking which tensors are simultaneously
live at each point during a topological walk of the computation graph.
"""

from __future__ import annotations

from dataclasses import dataclass

from sigma.hlo_analysis.graph import build_graph, topological_sort
from sigma.hlo_analysis.perf.dtype_bytes import shape_bytes
from sigma.hlo_grammar import HloComp, HloInstr, HloMod, HloShape


@dataclass(frozen=True, slots=True)
class TensorLifetime:
    """Lifetime of a single tensor in the computation."""

    instruction_name: str
    allocated_at: int  # topological index where defined
    freed_at: int  # topological index after last consumer
    size_bytes: int


@dataclass(frozen=True, slots=True)
class LivenessProfile:
    """Peak memory analysis for a computation."""

    peak_bytes: int
    peak_at_instruction: str  # instruction name where peak occurs
    peak_at_index: int  # topological index of peak
    total_allocated_bytes: int  # sum of all tensor sizes (without reuse)
    num_live_at_peak: int  # how many tensors are live at the peak
    lifetimes: tuple[TensorLifetime, ...]  # all tensor lifetimes


@dataclass(frozen=True, slots=True)
class ComputationLiveness:
    """Liveness profile for a single named computation.

    Attributes
    ----------
    computation_name : str
        Name of the computation within the HLO module.
    profile : LivenessProfile
        Peak-memory analysis for this computation.
    """

    computation_name: str
    profile: LivenessProfile


@dataclass(frozen=True, slots=True)
class ModuleLivenessProfile:
    """Liveness analysis for all computations in a module."""

    computation_profiles: tuple[ComputationLiveness, ...]
    entry_computation_peak_bytes: int


def _tensor_size(instruction: HloInstr) -> int:
    """Compute the byte size of an instruction's output tensor.

    Handles tuples (sum of element sizes) and tokens (0 bytes).
    """
    shape: HloShape = instruction.shape
    if shape.is_token:
        return 0
    if shape.is_tuple and shape.elements:
        return sum(shape_bytes(elem) for elem in shape.elements)
    return shape_bytes(shape)


def _aliased_operand_names(computation: HloComp) -> set[str]:
    """Return operand names that are aliased by output_to_operand_aliasing."""
    aliased: set[str] = set()
    for inst in computation.instructions:
        for alias in inst.output_to_operand_aliasing:
            op_idx = alias.operand_number
            if op_idx < len(inst.operand_names):
                aliased.add(inst.operand_names[op_idx])
    return aliased


def _compute_freed_at(
    name: str, consumers: tuple[str, ...], root_name: str | None, name_to_index: dict[str, int], num_instructions: int
) -> int:
    """Determine when a tensor is freed."""
    if name == root_name:
        return num_instructions
    if not consumers:
        return name_to_index[name] + 1
    return max(name_to_index[c] for c in consumers) + 1


def _find_peak(lifetimes: list[TensorLifetime], order: tuple[str, ...]) -> tuple[int, int, int]:
    """Find peak bytes, peak index, and num live at peak via event sweep.

    Returns (peak_bytes, peak_index, num_live_at_peak).
    """
    events: dict[int, int] = {}
    for lt in lifetimes:
        events[lt.allocated_at] = events.get(lt.allocated_at, 0) + lt.size_bytes
        events[lt.freed_at] = events.get(lt.freed_at, 0) - lt.size_bytes

    current_bytes = 0
    peak_bytes = 0
    peak_index = 0

    for idx in sorted(events):
        current_bytes += events[idx]
        if current_bytes > peak_bytes:
            peak_bytes = current_bytes
            peak_index = idx

    num_live = sum(lt.allocated_at <= peak_index < lt.freed_at and lt.size_bytes > 0 for lt in lifetimes)
    return peak_bytes, peak_index, num_live


def analyze_liveness(computation: HloComp) -> LivenessProfile:
    """Analyze peak memory for a single computation.

    Walks the computation in topological order, tracking live tensors.
    When an instruction is visited its output is allocated; after all
    consumers have been visited the tensor is freed.  The root
    instruction's output is never freed (it is the return value).

    Parameters and constants are allocated at index 0.
    """
    graph = build_graph(computation)
    order = topological_sort(graph)
    name_to_index: dict[str, int] = {name: i for i, name in enumerate(order)}
    instr_map = computation.instruction_map
    aliased = _aliased_operand_names(computation)
    root_name: str | None = computation.root.name if computation.root else None

    lifetimes: list[TensorLifetime] = []
    total_allocated = 0

    for name in order:
        size = 0 if name in aliased else _tensor_size(instr_map[name])
        consumers = graph.consumers.get(name, ())
        freed_at = _compute_freed_at(name, consumers, root_name, name_to_index, len(order))

        lifetimes.append(
            TensorLifetime(
                instruction_name=name,
                allocated_at=name_to_index[name],
                freed_at=freed_at,
                size_bytes=size,
            )
        )
        total_allocated += size

    peak_bytes, peak_index, num_live = _find_peak(lifetimes, order)
    peak_instruction = order[peak_index] if peak_index < len(order) else order[-1] if order else ""

    return LivenessProfile(
        peak_bytes=peak_bytes,
        peak_at_instruction=peak_instruction,
        peak_at_index=peak_index,
        total_allocated_bytes=total_allocated,
        num_live_at_peak=num_live,
        lifetimes=tuple(lifetimes),
    )


def analyze_module_liveness(module: HloMod) -> ModuleLivenessProfile:
    """Analyze peak memory for all computations in a module."""
    profiles: list[ComputationLiveness] = []
    entry_peak = 0

    for comp in module.computations:
        profile = analyze_liveness(comp)
        profiles.append(ComputationLiveness(computation_name=comp.name, profile=profile))
        if comp.is_entry:
            entry_peak = profile.peak_bytes

    return ModuleLivenessProfile(
        computation_profiles=tuple(profiles),
        entry_computation_peak_bytes=entry_peak,
    )
