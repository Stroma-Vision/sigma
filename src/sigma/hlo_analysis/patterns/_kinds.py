"""Data models for pattern detection results."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "DetectedPattern",
    "PatternAnalysis",
    "PatternKind",
]


class PatternKind(StrEnum):
    """Kinds of high-level patterns detectable in HLO computations."""

    MATMUL_BIAS = "matmul_bias"
    ATTENTION = "attention"
    LAYER_NORM = "layer_norm"
    BATCH_NORM = "batch_norm"
    GELU = "gelu"
    SILU = "silu"
    RESIDUAL = "residual"
    SOFTMAX = "softmax"
    UNFUSED_ELEMENTWISE = "unfused_elementwise"


@dataclass(frozen=True, slots=True)
class DetectedPattern:
    """A detected high-level pattern in the HLO graph."""

    kind: PatternKind
    anchor_instruction: str
    constituent_instructions: tuple[str, ...]
    confidence: float
    description: str


@dataclass(frozen=True, slots=True)
class PatternAnalysis:
    """All detected patterns in a computation."""

    patterns: tuple[DetectedPattern, ...]
    computation_name: str
    unmatched_compute_ops: tuple[str, ...]
