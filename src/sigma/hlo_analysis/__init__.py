"""hlo-analysis — Structural analysis of HLO modules.

For performance analysis (profiling, cost attribution, roofline, etc.),
import from `sigma.hlo_analysis.perf`.
"""

from __future__ import annotations

from sigma.hlo_analysis._types import (
    ExtractionResult,
    SourceLocation,
    SourceLocationMap,
)
from sigma.hlo_analysis.diff import diff_modules
from sigma.hlo_analysis.formatting import (
    format_flops,
    format_hlo_summary,
    format_line_annotation,
    format_line_costs,
    format_shape_summary,
)
from sigma.hlo_analysis.graph import DependencyGraph, build_graph
from sigma.hlo_analysis.patterns import (
    DetectedPattern,
    PatternAnalysis,
    PatternKind,
    detect_module_patterns,
    detect_patterns,
)
from sigma.hlo_analysis.source_map import (
    build_source_line_map,
    extract_source_locations,
)

__all__ = [
    "DependencyGraph",
    "DetectedPattern",
    "ExtractionResult",
    "PatternAnalysis",
    "PatternKind",
    "SourceLocation",
    "SourceLocationMap",
    "build_graph",
    "build_source_line_map",
    "detect_module_patterns",
    "detect_patterns",
    "diff_modules",
    "extract_source_locations",
    "format_flops",
    "format_hlo_summary",
    "format_line_annotation",
    "format_line_costs",
    "format_shape_summary",
]
