"""Roofline model classification for HLO instructions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sigma.hlo_analysis.perf._numeric import check_finite
from sigma.hlo_analysis.perf._types import ModuleProfile, Unsupported
from sigma.hlo_analysis.perf.hardware import HardwareSpec

type RooflineBound = Literal["compute", "memory", "unknown"]
type LineRooflineBound = Literal["compute", "memory", "mixed", "unknown"]


@dataclass(frozen=True, slots=True)
class RooflinePoint:
    """Single instruction's position on the roofline."""

    instruction_name: str
    arithmetic_intensity: float | None  # None when FLOPs are Unsupported or total bytes is zero
    attainable_flops: float | None  # None when FLOPs are Unsupported (bound is "unknown")
    bound: RooflineBound

    def __post_init__(self) -> None:
        """Validate that computed ratio fields are finite at construction."""
        if self.arithmetic_intensity is not None:
            check_finite(self.arithmetic_intensity, field="arithmetic_intensity")
        if self.attainable_flops is not None:
            check_finite(self.attainable_flops, field="attainable_flops")


def classify_roofline(profile: ModuleProfile, hw: HardwareSpec) -> tuple[RooflinePoint, ...]:
    """Classify each profiled instruction as compute-bound or memory-bound.

    Args:
        profile: A ModuleProfile with per-instruction data.
        hw: Hardware spec with peak FLOP/s and bandwidth.

    Returns
    -------
        One RooflinePoint per instruction profile.
    """
    points: list[RooflinePoint] = []
    ridge = hw.ridge_point

    for ip in profile.instruction_profiles:
        ai = ip.arithmetic_intensity
        if ai is None or isinstance(ip.flops, Unsupported):
            attainable = None
            bound: RooflineBound = "unknown"
        else:
            attainable = min(hw.peak_flops, ai * hw.peak_bandwidth)
            bound = "compute" if ai >= ridge else "memory"
        points.append(
            RooflinePoint(
                instruction_name=ip.instruction.name,
                arithmetic_intensity=ai,
                attainable_flops=attainable,
                bound=bound,
            )
        )

    return tuple(points)
