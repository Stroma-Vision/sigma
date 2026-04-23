"""Models subpackage — core data model and typed instruction subclasses."""

from __future__ import annotations

from sigma.hlo_grammar._models._base import (
    HloComp,
    HloInstr,
    HloMod,
    HloShape,
)
from sigma.hlo_grammar._models._instruction_types import *  # noqa: F403
from sigma.hlo_grammar._models._opcode import Opcode

# __all__ from _instruction_types (generated) covers OPCODE_CLASS_MAP,
# opcode_to_instr, category bases, and all 132 leaf instruction classes.
# The wildcard import above re-exports them; we add base model names here.
__all__ = [
    "HloComp",
    "HloInstr",
    "HloMod",
    "HloShape",
    "Opcode",
]
