"""Tensor reuse (fan-out) analysis for HLO computations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from sigma.hlo_analysis.perf._numeric import safe_div
from sigma.hlo_analysis.perf.dtype_bytes import shape_bytes
from sigma.hlo_grammar import HloComp, HloMod


@dataclass(frozen=True, slots=True)
class TensorReuse:
    """Fan-out info for a single instruction's output."""

    instruction_name: str
    consumer_count: int
    total_read_bytes: int
    single_read_bytes: int


@dataclass(frozen=True, slots=True)
class ReuseSummary:
    """Reuse analysis for a computation."""

    computation_name: str
    tensors: tuple[TensorReuse, ...]
    naive_total_bytes: int
    deduped_total_bytes: int

    @property
    def reuse_ratio(self) -> float | None:
        """Naive / deduped — higher means more reuse. None if no data."""
        return safe_div(float(self.naive_total_bytes), float(self.deduped_total_bytes), on_zero=None)


def _analyze_computation(comp: HloComp) -> ReuseSummary:
    """Compute fan-out reuse for a single computation."""
    consumer_counts: Counter[str] = Counter()
    for inst in comp.instructions:
        for operand_name in inst.operand_names:
            consumer_counts[operand_name] += 1

    tensors: list[TensorReuse] = []
    naive_total = 0
    deduped_total = 0

    for inst in comp.instructions:
        count = consumer_counts.get(inst.name, 0)
        single_bytes = shape_bytes(inst.shape)
        total_bytes = single_bytes * count

        tensors.append(
            TensorReuse(
                instruction_name=inst.name,
                consumer_count=count,
                total_read_bytes=total_bytes,
                single_read_bytes=single_bytes,
            )
        )

        naive_total += total_bytes
        if count > 0:
            deduped_total += single_bytes

    return ReuseSummary(
        computation_name=comp.name,
        tensors=tuple(tensors),
        naive_total_bytes=naive_total,
        deduped_total_bytes=deduped_total,
    )


def compute_reuse(module: HloMod) -> tuple[ReuseSummary, ...]:
    """Compute fan-out reuse per computation.

    Args:
        module: A parsed HloMod.

    Returns
    -------
        One ReuseSummary per computation.
    """
    return tuple(_analyze_computation(comp) for comp in module.computations)
