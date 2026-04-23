"""Source location extraction for HLO modules."""

from __future__ import annotations

from sigma.hlo_analysis.source_map._orchestrator import (
    build_source_line_map,
    extract_source_locations,
)

__all__ = [
    "build_source_line_map",
    "extract_source_locations",
]
