"""hlo-grammar — EBNF-based HLO and MLIR parser.

Parse compiled HLO text and StableHLO/MLIR text into a unified
structured data model with typed instruction subclasses.

Basic usage::

    import sigma.hlo_grammar as hg

    module = hg.parse_hlo(compiled.as_text())
    for inst in module.all_instructions:
        match inst:
            case hg.DotInstr(lhs_contracting_dims=lc):
                print(f"dot contracting: {lc}")
"""

from __future__ import annotations

from sigma.hlo_grammar.__version__ import __version__
from sigma.hlo_grammar._models._attrs import (
    AliasKind,
    CompareDirection,
    CompareType,
    ConvDimNumbers,
    FftType,
    FusionKind,
    InputOutputAlias,
    ManualSharding,
    MaximalSharding,
    OperandAlias,
    PadDim,
    PaddingConfig,
    ReplicatedSharding,
    RngAlgorithm,
    RngDistribution,
    ShapeIndex,
    Sharding,
    TiledSharding,
    Transpose,
    UnknownSharding,
    WindowConfig,
    WindowDim,
)
from sigma.hlo_grammar._models._base import Dim, DType, HloComp, HloInstr, HloMod, HloShape
from sigma.hlo_grammar._models._instruction_types import *  # noqa: F403
from sigma.hlo_grammar._models._instruction_types import OPCODE_CLASS_MAP, opcode_to_instr
from sigma.hlo_grammar._models._opcode import Opcode
from sigma.hlo_grammar._parsing import parse_hlo, parse_mlir
from sigma.hlo_grammar._taxonomy import InstrCategory, classify_instruction

__all__ = [
    "OPCODE_CLASS_MAP",
    "AliasKind",
    "CompareDirection",
    "CompareType",
    "ConvDimNumbers",
    "DType",
    "Dim",
    "FftType",
    "FusionKind",
    "HloComp",
    "HloInstr",
    "HloMod",
    "HloShape",
    "InputOutputAlias",
    "InstrCategory",
    "ManualSharding",
    "MaximalSharding",
    "Opcode",
    "OperandAlias",
    "PadDim",
    "PaddingConfig",
    "ReplicatedSharding",
    "RngAlgorithm",
    "RngDistribution",
    "ShapeIndex",
    "Sharding",
    "TiledSharding",
    "Transpose",
    "UnknownSharding",
    "WindowConfig",
    "WindowDim",
    "__version__",
    "classify_instruction",
    "opcode_to_instr",
    "parse_hlo",
    "parse_mlir",
]
