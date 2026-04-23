"""Cost attribution subpackage for :mod:`sigma.hlo_analysis.perf`."""

from __future__ import annotations

from sigma.hlo_analysis.perf.cost.attribution import (
    attribute_cost,
    attribute_cost_from_extraction,
    extract_dtype,
)
from sigma.hlo_analysis.perf.cost.models import (
    DiagnosticSignal,
    FunctionCostProfile,
    FusionGroup,
    LineCost,
    OpCost,
)
from sigma.hlo_analysis.perf.cost.overlay import (
    ProfilerHotspot,
    merge_unified,
    overlay_profiler,
)
from sigma.hlo_analysis.perf.cost.schema import (
    CostFileGroupDict,
    CostLineDict,
    CostsDataDict,
    CostsSummaryDict,
)
from sigma.hlo_grammar._taxonomy import InstrCategory

__all__ = [
    "CostFileGroupDict",
    "CostLineDict",
    "CostsDataDict",
    "CostsSummaryDict",
    "DiagnosticSignal",
    "FunctionCostProfile",
    "FusionGroup",
    "InstrCategory",
    "LineCost",
    "OpCost",
    "ProfilerHotspot",
    "attribute_cost",
    "attribute_cost_from_extraction",
    "extract_dtype",
    "merge_unified",
    "overlay_profiler",
]
