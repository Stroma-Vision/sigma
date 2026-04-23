"""Instruction taxonomy — classify HLO instructions into semantic categories."""

from __future__ import annotations

from typing import Literal

from sigma.hlo_grammar._models._base import HloInstr
from sigma.hlo_grammar._models._instruction_types import (
    ConstantInstr,
    DataMovementInstr,
    ElementwiseBinaryInstr,
    ElementwiseTernaryInstr,
    ElementwiseUnaryInstr,
    LinearAlgebraInstr,
    NormalizationInstr,
    ParameterInstr,
    ReductionInstr,
)
from sigma.hlo_grammar._models._opcode import Opcode

type InstrCategory = Literal["compute", "elementwise", "movement", "structural"]

_COMPUTE_TYPES: tuple[type[HloInstr], ...] = (
    LinearAlgebraInstr,
    ReductionInstr,
    NormalizationInstr,
)
_ELEMENTWISE_TYPES: tuple[type[HloInstr], ...] = (
    ElementwiseUnaryInstr,
    ElementwiseBinaryInstr,
    ElementwiseTernaryInstr,
)
_STRUCTURAL_OPCODES: frozenset[Opcode] = frozenset({Opcode.PARAMETER, Opcode.CONSTANT})


def classify_instruction(inst: HloInstr) -> InstrCategory | None:
    """Classify an HLO instruction into a semantic category.

    Parameters
    ----------
    inst : HloInstr
        The instruction to classify.

    Returns
    -------
    InstrCategory | None
        ``"compute"`` for linear algebra, reduction, and normalization ops;
        ``"elementwise"`` for elementwise unary/binary/ternary ops;
        ``"movement"`` for data-movement ops (reshape, transpose, gather, etc.);
        ``"structural"`` for parameter and constant ops that are structural
        plumbing with zero FLOPs and no user-authored source location;
        ``None`` for uncategorized ops (collectives, control flow, system ops).
    """
    if isinstance(inst, _COMPUTE_TYPES):
        return "compute"
    if isinstance(inst, _ELEMENTWISE_TYPES):
        return "elementwise"
    if isinstance(inst, DataMovementInstr):
        return "movement"
    if isinstance(inst, (ParameterInstr, ConstantInstr)):
        return "structural"
    return "structural" if inst.opcode in _STRUCTURAL_OPCODES else None


__all__ = [
    "InstrCategory",
    "classify_instruction",
]
