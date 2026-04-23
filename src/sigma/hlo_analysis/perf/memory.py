"""Memory byte calculation for HLO instructions."""

from __future__ import annotations

from sigma.hlo_analysis.perf._types import MemoryBytes
from sigma.hlo_analysis.perf.dtype_bytes import shape_bytes
from sigma.hlo_grammar import HloInstr, HloShape


def compute_memory(instruction: HloInstr, operand_shapes: tuple[HloShape, ...] = ()) -> MemoryBytes:
    """Compute bytes read and written for an instruction.

    Args:
        instruction: The instruction.
        operand_shapes: Shapes of the instruction's operands.

    Returns
    -------
        MemoryBytes with read and written byte counts.
    """
    read_bytes = sum(shape_bytes(s) for s in operand_shapes)
    written_bytes = shape_bytes(instruction.shape)
    return MemoryBytes(read_bytes=read_bytes, written_bytes=written_bytes)
