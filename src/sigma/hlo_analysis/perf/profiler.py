"""Module-level performance profiler."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

from sigma.hlo_analysis.perf._types import (
    ComputationProfile,
    FlopCount,
    InstructionProfile,
    MemoryBytes,
    ModuleProfile,
    Unsupported,
)
from sigma.hlo_analysis.perf.flops import count_flops
from sigma.hlo_analysis.perf.fusion import analyze_fusion_memory
from sigma.hlo_analysis.perf.memory import compute_memory
from sigma.hlo_grammar import FusionInstr, HloComp, HloInstr, HloMod, HloShape, Opcode, WhileInstr

# ---------------------------------------------------------------------------
# Opcode aggregation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OpcodeAggregate:
    """Aggregate stats for a single opcode within a module.

    Parameters
    ----------
    opcode : Opcode
        The opcode (e.g. ``Opcode.DOT``).
    count : int
        Number of instructions with this opcode.
    total_flops : int
        Sum of FLOPs across all instructions with this opcode.
        Unsupported instructions contribute 0.
    """

    opcode: Opcode
    count: int
    total_flops: int


def aggregate_by_opcode(profile: ModuleProfile) -> dict[Opcode, OpcodeAggregate]:
    """Group ``profile.instruction_profiles`` by opcode.

    Returns a mapping from :class:`~sigma.hlo_grammar.Opcode` to its aggregate.
    Order in the mapping mirrors insertion order (stable across Python 3.7+).

    Parameters
    ----------
    profile : ModuleProfile
        The module profile whose instruction profiles are aggregated.

    Returns
    -------
    dict[Opcode, OpcodeAggregate]
        Mapping from opcode to its :class:`OpcodeAggregate`.
        Empty if the profile has no instruction profiles.
    """
    aggregates: dict[Opcode, OpcodeAggregate] = {}
    for ip in profile.instruction_profiles:
        opc = ip.instruction.opcode
        existing = aggregates.get(opc)
        if existing is None:
            aggregates[opc] = OpcodeAggregate(opcode=opc, count=1, total_flops=ip.flops.flops)
        else:
            aggregates[opc] = OpcodeAggregate(
                opcode=opc,
                count=existing.count + 1,
                total_flops=existing.total_flops + ip.flops.flops,
            )
    return aggregates


def top_opcodes_by_flops(profile: ModuleProfile, top_n: int | None = None) -> list[OpcodeAggregate]:
    """Return opcode aggregates sorted descending by total FLOPs.

    Parameters
    ----------
    profile : ModuleProfile
        The module profile to aggregate.
    top_n : int or None, optional
        Maximum number of entries to return.  ``None`` returns all.

    Returns
    -------
    list[OpcodeAggregate]
        Aggregates sorted by ``total_flops`` descending.  Ties are broken by
        opcode string (ascending) for deterministic output.
    """
    aggregates = sorted(
        aggregate_by_opcode(profile).values(),
        key=lambda a: (-a.total_flops, a.opcode),
    )
    return aggregates if top_n is None else aggregates[:top_n]


def profile_instruction(instruction: HloInstr, operand_shapes: tuple[HloShape, ...] = ()) -> InstructionProfile:
    """Profile a single instruction."""
    flops = count_flops(instruction, operand_shapes)
    memory = compute_memory(instruction, operand_shapes)
    return InstructionProfile(instruction=instruction, flops=flops, memory=memory)


def _operand_shapes_from_instr_map(instruction: HloInstr, instruction_map: dict[str, HloInstr]) -> tuple[HloShape, ...]:
    """Look up operand shapes from the computation's instruction map."""
    shapes: list[HloShape] = []
    for name in instruction.operand_names:
        operand = instruction_map.get(name)
        if operand is not None:
            shapes.append(operand.shape)
    return tuple(shapes)


def _profile_computation(computation: HloComp) -> ComputationProfile:
    """Profile all instructions in a computation."""
    inst_map = computation.instruction_map
    profiles: list[InstructionProfile] = []
    for inst in computation.instructions:
        operand_shapes = _operand_shapes_from_instr_map(inst, inst_map)
        profiles.append(profile_instruction(inst, operand_shapes))
    return ComputationProfile(
        computation_name=computation.name,
        is_entry=computation.is_entry,
        instruction_profiles=tuple(profiles),
    )


def _map_profiles(
    comp_profiles: tuple[ComputationProfile, ...],
    fn: Callable[[InstructionProfile], InstructionProfile | None],
) -> tuple[ComputationProfile, ...]:
    """Apply *fn* to every instruction profile, rebuilding only changed computations.

    *fn* receives each :class:`InstructionProfile` and returns either a
    replacement profile or ``None`` to keep the original.  When at least one
    profile in a computation changes, a new :class:`ComputationProfile` is
    built; otherwise the original is reused.  If nothing changes across the
    entire module, the original *comp_profiles* tuple is returned unchanged.
    """
    updated: list[ComputationProfile] = []
    changed = False

    for cp in comp_profiles:
        new_ips: list[InstructionProfile] | None = None
        for i, ip in enumerate(cp.instruction_profiles):
            replacement = fn(ip)
            if replacement is not None:
                if new_ips is None:
                    new_ips = list(cp.instruction_profiles)
                new_ips[i] = replacement
                changed = True
        if new_ips is not None:
            updated.append(
                ComputationProfile(
                    computation_name=cp.computation_name,
                    is_entry=cp.is_entry,
                    instruction_profiles=tuple(new_ips),
                )
            )
        else:
            updated.append(cp)

    return tuple(updated) if changed else comp_profiles


def _apply_fusion_look_inside(
    comp_profiles: tuple[ComputationProfile, ...],
) -> tuple[ComputationProfile, ...]:
    """Replace ``Unsupported`` FLOPs on fusion instructions with inner computation totals.

    XLA fuses elementwise ops into fusion instructions.  The profiler marks
    the outer ``fusion`` as ``Unsupported`` (0 FLOPs) but profiles the inner
    fused computation normally.  This pass sums the inner computation's FLOPs
    and attributes them to the fusion instruction.
    """
    comp_map = {cp.computation_name: cp for cp in comp_profiles}

    def _fn(ip: InstructionProfile) -> InstructionProfile | None:
        inst = ip.instruction
        if isinstance(inst, FusionInstr) and isinstance(ip.flops, Unsupported) and inst.calls:
            inner_cp = comp_map.get(inst.calls)
            if inner_cp is not None and inner_cp.total_flops > 0:
                return InstructionProfile(instruction=inst, flops=FlopCount(inner_cp.total_flops), memory=ip.memory)
        return None

    return _map_profiles(comp_profiles, _fn)


def _apply_fusion_memory(
    comp_profiles: tuple[ComputationProfile, ...],
    module: HloMod,
) -> tuple[ComputationProfile, ...]:
    """Replace naive memory on fusion instructions with effective (DRAM-only) memory.

    For each ``FusionInstr``, computes the actual external read/write bytes
    (parameters + root output) and stores them as ``effective_memory`` on the
    ``InstructionProfile``.  The original ``memory`` field is preserved for
    backward compatibility.
    """

    def _fn(ip: InstructionProfile) -> InstructionProfile | None:
        inst = ip.instruction
        if isinstance(inst, FusionInstr) and inst.calls:
            fmp = analyze_fusion_memory(inst, module)
            if fmp is not None:
                effective = MemoryBytes(
                    read_bytes=fmp.external_read_bytes,
                    written_bytes=fmp.external_write_bytes,
                )
                return InstructionProfile(
                    instruction=inst, flops=ip.flops, memory=ip.memory, effective_memory=effective
                )
        return None

    return _map_profiles(comp_profiles, _fn)


def _apply_trip_counts(
    comp_profiles: tuple[ComputationProfile, ...],
    trip_counts: dict[str, int],
) -> tuple[ComputationProfile, ...]:
    """Multiply while-loop body FLOPs by user-provided trip counts.

    The profiler counts body-computation FLOPs once.  When the caller knows
    the iteration count, this pass replaces the while instruction's FLOPs
    with ``body_comp.total_flops * trip_count``.
    """
    comp_map = {cp.computation_name: cp for cp in comp_profiles}

    def _fn(ip: InstructionProfile) -> InstructionProfile | None:
        inst = ip.instruction
        if isinstance(inst, WhileInstr) and inst.name in trip_counts and inst.body:
            body_cp = comp_map.get(inst.body)
            if body_cp is not None:
                adjusted = body_cp.total_flops * trip_counts[inst.name]
                return InstructionProfile(instruction=inst, flops=FlopCount(adjusted), memory=ip.memory)
        return None

    return _map_profiles(comp_profiles, _fn)


def profile_module(
    module: HloMod,
    *,
    trip_counts: dict[str, int] | None = None,
    fusion_aware: bool = True,
) -> ModuleProfile:
    """Profile an entire HLO module.

    Resolves operand shapes from instruction names within each computation,
    then computes FLOPs, memory, and arithmetic intensity per instruction.
    Collects dtype normalization warnings.

    Post-processing passes:

    - **Fusion look-inside**: Fusion instructions are marked ``Unsupported``
      by the FLOP counter since the real work lives in the fused computation.
      This pass sums the inner computation's FLOPs and attributes them to the
      outer fusion instruction.

    - **Fusion memory**: When *fusion_aware* is ``True`` (default), fusion
      instructions get ``effective_memory`` set to only the external DRAM
      traffic (parameter reads + root writes), discounting internal cache
      traffic between fused ops.

    - **While-loop trip counts**: When *trip_counts* is provided, while-loop
      instructions have their FLOPs replaced with
      ``body_comp.total_flops * trip_count``.

    Args:
        module: A parsed HloMod.
        trip_counts: Optional mapping from while instruction names to their
            iteration counts.
        fusion_aware: If ``True`` (default), compute effective (DRAM-only)
            memory for fusion instructions.  Set to ``False`` for backward-
            compatible naive-only memory.

    Returns
    -------
        ModuleProfile with per-instruction profiles and aggregates.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        comp_profiles = tuple(_profile_computation(comp) for comp in module.computations)

    dtype_warnings = tuple(dict.fromkeys(str(w.message) for w in caught))

    # Post-processing passes
    comp_profiles = _apply_fusion_look_inside(comp_profiles)
    if fusion_aware:
        comp_profiles = _apply_fusion_memory(comp_profiles, module)
    if trip_counts:
        comp_profiles = _apply_trip_counts(comp_profiles, trip_counts)

    return ModuleProfile(computation_profiles=comp_profiles, dtype_warnings=dtype_warnings)
