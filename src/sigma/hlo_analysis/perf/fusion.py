"""Fusion-aware memory analysis.

When XLA fuses multiple ops into a single fusion instruction, the
intermediate tensors between inner ops stay in on-chip cache and never
hit DRAM.  This module classifies each inner instruction's memory as
**external** (reads from / writes to DRAM) or **internal** (cache-only),
producing a discounted memory estimate that better reflects actual
DRAM traffic.
"""

from __future__ import annotations

from dataclasses import dataclass

from sigma.hlo_analysis.perf.dtype_bytes import shape_bytes
from sigma.hlo_grammar import FusionInstr, HloMod


@dataclass(frozen=True, slots=True)
class FusionMemoryProfile:
    """Memory profile for a fused computation.

    - **external_read_bytes**: Data read from DRAM into the fusion
      (parameter shapes of the inner computation).
    - **external_write_bytes**: Data written from the fusion to DRAM
      (root instruction's output shape).
    - **internal_bytes**: Traffic between inner ops that stays in cache
      (total naive traffic minus external reads/writes).
    - **naive_total_bytes**: The old sum-of-all-inner-ops estimate.
    """

    external_read_bytes: int
    external_write_bytes: int
    internal_bytes: int
    naive_total_bytes: int

    @property
    def effective_bytes(self) -> int:
        """Effective DRAM traffic = external reads + external writes."""
        return self.external_read_bytes + self.external_write_bytes


def analyze_fusion_memory(
    fusion_instr: FusionInstr,
    module: HloMod,
) -> FusionMemoryProfile | None:
    """Analyze a fusion instruction's actual DRAM traffic.

    Resolves the inner computation via ``fusion_instr.calls`` and classifies
    each inner instruction as external (parameter reads / root writes) or
    internal (cache-only intermediates).

    Args:
        fusion_instr: A ``FusionInstr`` instance.
        module: The parent ``HloMod`` for computation resolution.

    Returns
    -------
        A :class:`FusionMemoryProfile`, or ``None`` if the inner computation
        cannot be resolved (missing ``calls``, computation not found, etc.).
    """
    if not fusion_instr.calls:
        return None

    inner_comp = module.resolve_computation(fusion_instr.calls)
    if inner_comp is None:
        return None

    # External reads: parameters are data read from DRAM into the fusion.
    external_read_bytes = sum(shape_bytes(param.shape) for param in inner_comp.parameters)

    # External writes: the root instruction's output goes to DRAM.
    external_write_bytes = 0
    if inner_comp.root is not None:
        external_write_bytes = shape_bytes(inner_comp.root.shape)

    # Naive total: sum all reads + writes for every inner instruction.
    inst_map = inner_comp.instruction_map
    naive_total = 0
    for inst in inner_comp.instructions:
        # Read bytes: sum operand shapes
        for op_name in inst.operand_names:
            operand = inst_map.get(op_name)
            if operand is not None:
                naive_total += shape_bytes(operand.shape)
        # Write bytes: output shape
        naive_total += shape_bytes(inst.shape)

    internal_bytes = max(0, naive_total - external_read_bytes - external_write_bytes)

    return FusionMemoryProfile(
        external_read_bytes=external_read_bytes,
        external_write_bytes=external_write_bytes,
        internal_bytes=internal_bytes,
        naive_total_bytes=naive_total,
    )
