"""FLOP counting for HLO instructions."""

from __future__ import annotations

import math

from sigma.hlo_analysis.perf._types import FlopCount, FlopResult, Unsupported
from sigma.hlo_grammar import (
    ConvolutionInstr,
    DataMovementInstr,
    Dim,
    DotInstr,
    ElementwiseBinaryInstr,
    ElementwiseTernaryInstr,
    ElementwiseUnaryInstr,
    HloInstr,
    HloShape,
    Opcode,
    ReduceInstr,
)

# Opcodes that are zero-FLOP but don't fall under DataMovementInstr.
_ZERO_FLOP_OPCODES = frozenset({
    Opcode.CONSTANT,
    Opcode.PARAMETER,
    Opcode.TUPLE,
    Opcode.IOTA,
    Opcode.CONVERT,
    Opcode.BITCAST_CONVERT,
})


def _dim_product(dims: tuple[Dim, ...]) -> int:
    """Product of dimension values, treating dynamic dims (``"?"``) as 1."""
    return math.prod(d for d in dims if isinstance(d, int))


def _selected_dim_product(dims: tuple[Dim, ...], indices: tuple[int, ...]) -> int:
    """Product of dimensions at *indices*, treating dynamic dims as 1."""
    result = 1
    for i in indices:
        if i < len(dims):
            d = dims[i]
            result *= d if isinstance(d, int) else 1
    return result


def _dot_flops(inst: DotInstr, operand_shapes: tuple[HloShape, ...]) -> FlopCount:
    """FLOPs for dot: 2 * output_elements * product(contracting_dims)."""
    lc = inst.lhs_contracting_dims
    contracting_size = _selected_dim_product(operand_shapes[0].dims, lc) if lc and operand_shapes else 1
    return FlopCount(flops=2 * inst.shape.num_elements * contracting_size)


def _conv_flops(inst: ConvolutionInstr, operand_shapes: tuple[HloShape, ...]) -> FlopResult:
    """FLOPs for convolution: 2 * output_elements * product(kernel_dims[:-1])."""
    if len(operand_shapes) >= 2 and len(operand_shapes[1].dims) >= 2:  # noqa: PLR2004
        kernel_work = _dim_product(operand_shapes[1].dims[:-1])
        return FlopCount(flops=2 * inst.shape.num_elements * kernel_work)
    return Unsupported(reason="convolution: insufficient operand shape info")


def _reduce_flops(inst: ReduceInstr, operand_shapes: tuple[HloShape, ...]) -> FlopCount:
    """FLOPs for reduce: output_elements * max(reduced_size - 1, 1)."""
    reduce_dims = inst.dimensions
    if reduce_dims and operand_shapes:
        reduced_size = _selected_dim_product(operand_shapes[0].dims, reduce_dims)
        input_elements = operand_shapes[0].num_elements
        out_elements = input_elements // max(reduced_size, 1)
        return FlopCount(flops=out_elements * max(reduced_size - 1, 1))
    return FlopCount(flops=inst.shape.num_elements)


def count_flops(instruction: HloInstr, operand_shapes: tuple[HloShape, ...] = ()) -> FlopResult:
    """Count FLOPs for a single instruction.

    Args:
        instruction: The instruction to count.
        operand_shapes: Shapes of the instruction's operands, needed for
            dot (contracting dim sizes) and reduce (input shape).

    Returns
    -------
        FlopCount with the count, or Unsupported with a reason.
    """
    # --- Typed subclass dispatch ---
    match instruction:
        case DotInstr():
            return _dot_flops(instruction, operand_shapes)
        case ConvolutionInstr():
            return _conv_flops(instruction, operand_shapes)
        case ReduceInstr():
            return _reduce_flops(instruction, operand_shapes)

    # --- Category-based dispatch ---
    if isinstance(instruction, DataMovementInstr) or instruction.opcode in _ZERO_FLOP_OPCODES:
        return FlopCount(flops=0)

    if isinstance(instruction, (ElementwiseUnaryInstr, ElementwiseBinaryInstr, ElementwiseTernaryInstr)):
        return FlopCount(flops=max(instruction.shape.num_elements, 1))

    return Unsupported(reason=f"{instruction.opcode}: no defined FLOP count")
