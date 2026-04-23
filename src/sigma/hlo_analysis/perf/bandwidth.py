"""Combined bandwidth analysis: profile + roofline + reuse."""

from __future__ import annotations

from dataclasses import dataclass

from sigma.hlo_analysis.perf._types import ModuleProfile
from sigma.hlo_analysis.perf.hardware import HardwareSpec
from sigma.hlo_analysis.perf.profiler import profile_module
from sigma.hlo_analysis.perf.reuse import ReuseSummary, compute_reuse
from sigma.hlo_analysis.perf.roofline import RooflinePoint, classify_roofline
from sigma.hlo_grammar import HloMod


@dataclass(frozen=True, slots=True)
class BandwidthAnalysis:
    """Combined bandwidth analysis result."""

    profile: ModuleProfile
    roofline: tuple[RooflinePoint, ...]
    reuse: tuple[ReuseSummary, ...]
    hw: HardwareSpec


def analyze_bandwidth(module: HloMod, hw: HardwareSpec, *, fusion_aware: bool = True) -> BandwidthAnalysis:
    """Profile, classify roofline, and analyze reuse in one call.

    Args:
        module: A parsed HloMod.
        hw: Hardware spec for roofline classification.
        fusion_aware: If ``True`` (default), use fusion-discounted memory
            for roofline classification. See :func:`profile_module`.

    Returns
    -------
        BandwidthAnalysis with profile, roofline, and reuse data.
    """
    profile = profile_module(module, fusion_aware=fusion_aware)
    roofline = classify_roofline(profile, hw)
    reuse = compute_reuse(module)
    return BandwidthAnalysis(profile=profile, roofline=roofline, reuse=reuse, hw=hw)
