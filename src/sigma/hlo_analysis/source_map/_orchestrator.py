"""Orchestrator: _Extractor Protocol and public entry points.

Composes strategy-specific extractors with propagation helpers to produce
the final source location maps.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Protocol

from sigma.hlo_analysis._types import SourceLocationMap
from sigma.hlo_analysis.source_map._compiled_hlo import CompiledHloExtractor
from sigma.hlo_analysis.source_map._mlir import MlirExtractor
from sigma.hlo_analysis.source_map._model_fields import ModelFieldsExtractor
from sigma.hlo_analysis.source_map._propagation import (
    infer_from_operands,
    propagate_to_called_computations,
)
from sigma.hlo_grammar import HloInstr, HloMod

_log = logging.getLogger(__name__)


class _Extractor(Protocol):
    """Consumer-side protocol for source-location extraction strategies."""

    @staticmethod
    def try_extract(module: HloMod, raw_text: str) -> SourceLocationMap: ...


_EXTRACTORS: tuple[_Extractor, ...] = (
    ModelFieldsExtractor(),
    CompiledHloExtractor(),
    MlirExtractor(),
)


def extract_source_locations(module: HloMod, raw_text: str) -> SourceLocationMap:
    """Map instruction names to source locations.

    Prefers reading ``source_file`` / ``source_line`` directly from the
    parsed :class:`HloInstr` model fields.  Falls back to regex
    extraction from *raw_text* when the model fields are unpopulated
    (e.g. JAX CPU compilations using ``stack_frame_id``).

    After initial extraction, propagates source locations from caller
    instructions (fusion, reduce, while, etc.) into their called
    computations so that body instructions inherit the caller's location.

    Args:
        module: The parsed module.
        raw_text: The original HLO or MLIR text *before* parsing.

    Returns
    -------
        Mapping from instruction name to :class:`SourceLocation`.
    """
    locations: SourceLocationMap = {}
    for extractor in _EXTRACTORS:
        if result := extractor.try_extract(module, raw_text):
            locations = result
            _log.debug("source locations: %s (%d instructions)", type(extractor).__name__, len(locations))
            break

    before = len(locations)
    locations = infer_from_operands(module, locations)
    if inferred := len(locations) - before:
        _log.debug("source locations: inferred %d from operand majority vote", inferred)

    before = len(locations)
    locations = propagate_to_called_computations(module, locations)
    if propagated := len(locations) - before:
        _log.debug("source locations: propagated %d from callers into sub-computations", propagated)

    return locations


def build_source_line_map(
    module: HloMod,
    raw_text: str,
) -> dict[tuple[str, int], list[HloInstr]]:
    """Map ``(file, line)`` pairs to the instructions originating there.

    Uses the same primary/fallback strategy as
    :func:`extract_source_locations`.

    Args:
        module: The parsed HLO module.
        raw_text: The original HLO or MLIR text.

    Returns
    -------
        Mapping from ``(file, line)`` to list of :class:`HloInstr`.
    """
    locations = extract_source_locations(module, raw_text)
    instr_map: dict[str, HloInstr] = {inst.name: inst for inst in module.all_instructions}

    result: dict[tuple[str, int], list[HloInstr]] = defaultdict(list)
    for name, loc in locations.items():
        inst = instr_map.get(name)
        if inst is not None:
            result[loc.file, loc.line].append(inst)
    return dict(result)
