"""Dtype and shape analysis for HLO modules.

Detects wasteful dtype casting chains, computes memory footprints,
and estimates layout transition costs.
"""

from __future__ import annotations

from dataclasses import dataclass

from sigma.hlo_analysis.perf.dtype_bytes import bytes_per_element, shape_bytes
from sigma.hlo_grammar import HloComp, HloInstr, HloMod, Opcode

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DtypeCastChain:
    """A detected dtype round-trip pattern."""

    start_instruction: str  # name of first convert (widening)
    end_instruction: str  # name of last convert (narrowing back)
    intermediate_instructions: tuple[str, ...]  # names of ops in between
    start_dtype: str  # e.g., "bf16"
    intermediate_dtype: str  # e.g., "f32"
    end_dtype: str  # e.g., "bf16" (same as start)
    wasted_bytes: int  # extra bytes from wider intermediate


@dataclass(frozen=True, slots=True)
class ComputationFootprint:
    """Memory footprint for a single computation."""

    computation_name: str
    total_allocated_bytes: int
    instruction_count: int
    largest_tensor_bytes: int
    largest_tensor_instruction: str


@dataclass(frozen=True, slots=True)
class LayoutTransitionCost:
    """Cost of layout-related data movement."""

    computation_name: str
    copy_bytes: int
    transpose_bytes: int
    total_layout_bytes: int
    copy_count: int
    transpose_count: int


@dataclass(frozen=True, slots=True)
class DtypeAnalysisResult:
    """Complete dtype and shape analysis for a module."""

    cast_chains: tuple[DtypeCastChain, ...]
    footprints: tuple[ComputationFootprint, ...]
    layout_costs: tuple[LayoutTransitionCost, ...]


# ---------------------------------------------------------------------------
# Cast chain detection — helpers
# ---------------------------------------------------------------------------


def _is_convert(instr: HloInstr) -> bool:
    return instr.opcode == Opcode.CONVERT


def _walk_backward_for_widening(
    start_operand: HloInstr,
    target_start_dtype: str,
    name_map: dict[str, HloInstr],
) -> tuple[HloInstr | None, list[str]]:
    """Walk backward from *start_operand* looking for a widening convert.

    Returns (widening_convert_or_None, list_of_intermediate_names).
    """
    intermediates: list[str] = []
    current = start_operand

    for _ in range(50):
        if _is_convert(current) and current.operand_names:
            conv_input = name_map.get(current.operand_names[0])
            if conv_input is not None and conv_input.shape.dtype == target_start_dtype:
                return current, intermediates
        # Convert but not the matching widening — record as intermediate
        intermediates.append(current.name)
        # Advance to first operand
        if not current.operand_names:
            break
        next_instr = name_map.get(current.operand_names[0])
        if next_instr is None:
            break
        current = next_instr

    return None, intermediates


def _compute_wasted_bytes(intermediates: list[str], name_map: dict[str, HloInstr], narrow_bpe: int) -> int:
    """Sum extra bytes used by intermediate ops vs the narrow dtype."""
    wasted = 0
    for iname in intermediates:
        iinstr = name_map.get(iname)
        if iinstr is not None:
            narrow_bytes = iinstr.shape.num_elements * narrow_bpe
            actual_bytes = shape_bytes(iinstr.shape)
            wasted += actual_bytes - narrow_bytes
    return wasted


def _detect_chains_in_comp(comp: HloComp) -> list[DtypeCastChain]:
    """Detect cast chains within a single computation."""
    name_map = comp.instruction_map
    chains: list[DtypeCastChain] = []

    for instr in comp.instructions:
        if not _is_convert(instr) or not instr.operand_names:
            continue

        operand = name_map.get(instr.operand_names[0])
        if operand is None:
            continue

        out_dtype = instr.shape.dtype
        operand_dtype = operand.shape.dtype
        out_bpe = bytes_per_element(out_dtype)
        operand_bpe = bytes_per_element(operand_dtype)

        # Only interested in narrowing converts (operand wider than output)
        if operand_bpe <= out_bpe:
            continue

        start_convert, intermediates = _walk_backward_for_widening(operand, out_dtype, name_map)
        if start_convert is None:
            continue

        wasted = _compute_wasted_bytes(intermediates, name_map, out_bpe)
        chains.append(
            DtypeCastChain(
                start_instruction=start_convert.name,
                end_instruction=instr.name,
                intermediate_instructions=tuple(reversed(intermediates)),
                start_dtype=out_dtype,
                intermediate_dtype=operand_dtype,
                end_dtype=out_dtype,
                wasted_bytes=wasted,
            )
        )

    return chains


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def detect_cast_chains(module: HloMod) -> tuple[DtypeCastChain, ...]:
    """Find dtype round-trip patterns (e.g., bf16->f32->bf16)."""
    chains: list[DtypeCastChain] = []
    for comp in module.computations:
        chains.extend(_detect_chains_in_comp(comp))
    return tuple(chains)


def compute_footprints(module: HloMod) -> tuple[ComputationFootprint, ...]:
    """Compute memory footprint per computation."""
    footprints: list[ComputationFootprint] = []

    for comp in module.computations:
        total = 0
        largest = 0
        largest_name = ""
        count = 0

        for instr in comp.instructions:
            nbytes = shape_bytes(instr.shape)
            total += nbytes
            count += 1
            if nbytes > largest:
                largest = nbytes
                largest_name = instr.name

        footprints.append(
            ComputationFootprint(
                computation_name=comp.name,
                total_allocated_bytes=total,
                instruction_count=count,
                largest_tensor_bytes=largest,
                largest_tensor_instruction=largest_name,
            )
        )

    return tuple(footprints)


def estimate_layout_costs(module: HloMod) -> tuple[LayoutTransitionCost, ...]:
    """Estimate layout transition overhead (copy + transpose bytes)."""
    costs: list[LayoutTransitionCost] = []

    for comp in module.computations:
        copy_bytes = 0
        transpose_bytes = 0
        copy_count = 0
        transpose_count = 0

        for instr in comp.instructions:
            if instr.opcode == Opcode.COPY:
                copy_bytes += shape_bytes(instr.shape)
                copy_count += 1
            elif instr.opcode == Opcode.TRANSPOSE:
                transpose_bytes += shape_bytes(instr.shape)
                transpose_count += 1

        costs.append(
            LayoutTransitionCost(
                computation_name=comp.name,
                copy_bytes=copy_bytes,
                transpose_bytes=transpose_bytes,
                total_layout_bytes=copy_bytes + transpose_bytes,
                copy_count=copy_count,
                transpose_count=transpose_count,
            )
        )

    return tuple(costs)


def analyze_dtypes(module: HloMod) -> DtypeAnalysisResult:
    """Run full dtype and shape analysis on a parsed HLO module."""
    return DtypeAnalysisResult(
        cast_chains=detect_cast_chains(module),
        footprints=compute_footprints(module),
        layout_costs=estimate_layout_costs(module),
    )
