"""Pattern detection for HLO modules."""

from __future__ import annotations

from sigma.hlo_analysis.patterns._detect import detect_module_patterns, detect_patterns
from sigma.hlo_analysis.patterns._kinds import DetectedPattern, PatternAnalysis, PatternKind

__all__ = [
    "DetectedPattern",
    "PatternAnalysis",
    "PatternKind",
    "detect_module_patterns",
    "detect_patterns",
]
