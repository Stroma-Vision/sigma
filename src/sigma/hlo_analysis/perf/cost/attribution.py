"""Cost attribution -- map HLO FLOPs back to source lines.

Uses ``profile_module()`` for per-instruction FLOP counts and
:mod:`sigma.hlo_analysis.source_map` for the instruction-to-source mapping.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from sigma.hlo_analysis._types import ExtractionResult, InstrCompMap
from sigma.hlo_analysis.perf._numeric import pct
from sigma.hlo_analysis.perf._types import InstructionProfile, ModuleProfile
from sigma.hlo_analysis.perf.cost._grouping import build_line_costs, group_ops_by_line
from sigma.hlo_analysis.perf.cost.models import FunctionCostProfile
from sigma.hlo_analysis.perf.profiler import profile_module
from sigma.hlo_analysis.source_map import extract_source_locations
from sigma.hlo_grammar import FusionInstr, HloInstr, HloMod, HloShape

_log = logging.getLogger(__name__)


def extract_dtype(inst: HloInstr) -> str | None:
    """Extract the dominant dtype from an instruction's result shape.

    Returns the element dtype (e.g. ``"f32"``, ``"bf16"``) of the
    instruction's result.  Returns ``None`` for token-typed results
    (which have no numeric dtype) and for empty tuples.  For tuple
    results, returns the dtype of the first non-token element.

    Parameters
    ----------
    inst : HloInstr
        The HLO instruction whose result dtype is to be extracted.

    Returns
    -------
    str | None
        The dtype string, or ``None`` when no meaningful dtype exists.
    """
    shape = inst.shape
    match shape:
        case HloShape(is_token=True):
            return None
        case HloShape(is_tuple=True, elements=[first, *_]) if not first.is_token:
            return first.dtype
        case HloShape(is_tuple=True):
            return None
        case _:
            return shape.dtype


def _build_ip_map(module_profile: ModuleProfile) -> dict[str, InstructionProfile]:
    """Map instruction name to its :class:`InstructionProfile`."""
    return {ip.instruction.name: ip for ip in module_profile.instruction_profiles}


@dataclass(frozen=True, slots=True)
class _ModuleMaps:
    """Pre-computed lookup maps for a module, built via a single factory call.

    Attributes
    ----------
    instr_to_fusion : dict[str, str]
        Inner instruction name → enclosing fusion instruction name.
    fusion_kind_map : dict[str, str]
        Fusion instruction name → fusion kind string.
    instr_to_imap : InstrCompMap
        Instruction name → ``instruction_map`` of its parent computation.
    """

    instr_to_fusion: dict[str, str]
    fusion_kind_map: dict[str, str]
    instr_to_imap: InstrCompMap

    @classmethod
    def from_module(cls, module: HloMod) -> _ModuleMaps:
        """Build all module maps.

        Two iteration structures are required — ``module.all_instructions``
        for fusion membership and ``module.computations`` for the parent
        computation map — so they are kept as separate passes inside a single
        factory to avoid duplicating call-site boilerplate.
        """
        instr_to_fusion: dict[str, str] = {}
        fusion_kind_map: dict[str, str] = {}

        for inst in module.all_instructions:
            if isinstance(inst, FusionInstr):
                fusion_kind_map[inst.name] = str(inst.kind) if inst.kind is not None else "unknown"
                if inst.calls:
                    comp = module.resolve_computation(inst.calls)
                    if comp is not None:
                        for inner in comp.instructions:
                            instr_to_fusion[inner.name] = inst.name

        instr_to_imap: InstrCompMap = {
            name: comp.instruction_map for comp in module.computations for name in comp.instruction_map
        }

        return cls(instr_to_fusion, fusion_kind_map, instr_to_imap)


def attribute_cost(
    module: HloMod,
    raw_text: str,
    function_name: str,
    *,
    measured_time_ms: float | None = None,
    trip_counts: dict[str, int] | None = None,
    source_text_for: Callable[[str, int], str] | None = None,
) -> FunctionCostProfile:
    """Attribute HLO FLOPs to source lines.

    Pure HLO cost attribution — no :class:`ExtractionResult` dependency and
    no filesystem access unless *source_text_for* is left as ``None`` (which
    defaults to a :mod:`linecache` lookup).

    Algorithm:
        1. Profile via ``profile_module()`` (handles fusion look-inside and
           while-loop trip counts internally).
        2. Extract source locations from the raw text.
        3. Build module lookup maps in a single factory call.
        4. Group instructions by ``(file, line)``, summing FLOPs.
        5. Build :class:`LineCost` entries sorted by cost descending.

    Parameters
    ----------
    module : HloMod
        Parsed HLO module to attribute.
    raw_text : str
        Raw HLO text corresponding to *module*, used for source-location
        extraction.
    function_name : str
        Name to attach to the returned :class:`FunctionCostProfile`.
    measured_time_ms : float | None
        Optional measured wall time for throughput calculation.
    trip_counts : dict[str, int] | None
        Optional mapping from while instruction names to their iteration
        counts.  Passed through to ``profile_module()``.
    source_text_for : Callable[[str, int], str] | None
        Callable ``(file, line) -> str`` returning source text.  Defaults to
        a :mod:`linecache` lookup when ``None``.

    Returns
    -------
    FunctionCostProfile
        Per-line cost attribution for the module.
    """
    # 1. Profile (fusion look-inside + trip counts handled by hlo-analysis)
    module_profile = profile_module(module, trip_counts=trip_counts)
    ip_map = _build_ip_map(module_profile)

    # 2. Source locations
    locations = extract_source_locations(module, raw_text)

    # 3. Build all module maps via single factory
    maps = _ModuleMaps.from_module(module)

    # 4. Group by (file, line)
    grouped = group_ops_by_line(module, ip_map, locations, maps, extract_dtype)

    # 5. Build LineCost entries sorted by cost descending
    total_flops = module_profile.total_flops
    line_costs_sorted = build_line_costs(
        grouped.line_groups,
        total_flops,
        maps.fusion_kind_map,
        source_text_for,
    )

    return FunctionCostProfile(
        function_name=function_name,
        total_flops=total_flops,
        measured_time_ms=measured_time_ms,
        line_costs=line_costs_sorted,
        source_mapped_pct=pct(grouped.mapped_ops, grouped.meaningful_ops),
        flops_mapped_pct=pct(grouped.mapped_flops, grouped.total_flops),
        unmapped_op_count=grouped.unmapped_op_count,
        unmapped_read_bytes=grouped.unmapped_read_bytes,
        unmapped_written_bytes=grouped.unmapped_written_bytes,
    )


def attribute_cost_from_extraction(
    extraction: ExtractionResult,
    *,
    measured_time_ms: float | None = None,
    trip_counts: dict[str, int] | None = None,
    source_text_for: Callable[[str, int], str] | None = None,
) -> FunctionCostProfile:
    """Attribute HLO FLOPs to source lines from an :class:`ExtractionResult`.

    Thin wrapper around :func:`attribute_cost` that selects the best
    available module and raw text from *extraction* (post-opt preferred over
    pre-opt) and handles the empty-profile case when no parsed module is
    available.

    Parameters
    ----------
    extraction : ExtractionResult
        Parsed HLO extraction (see :class:`~sigma.hlo_analysis._types.ExtractionResult`).
    measured_time_ms : float | None
        Optional measured wall time for throughput calculation.
    trip_counts : dict[str, int] | None
        Optional mapping from while instruction names to their iteration
        counts.  Passed through to ``profile_module()``.
    source_text_for : Callable[[str, int], str] | None
        Callable ``(file, line) -> str`` returning source text.  Defaults to
        a :mod:`linecache` lookup when ``None``.

    Returns
    -------
    FunctionCostProfile
        Per-line cost attribution, or an empty profile if no parsed module
        is available.
    """
    pair = extraction.best_module_and_text()

    if pair is None:
        reasons = [r for r in (extraction.post_opt_parse_error, extraction.pre_opt_parse_error) if r]
        _log.warning(
            "Returning empty cost profile: %s",
            "; ".join(reasons) if reasons else "no parsed HLO module available",
        )
        return FunctionCostProfile(
            function_name=extraction.function_name,
            total_flops=0,
            measured_time_ms=measured_time_ms,
            line_costs=(),
            source_mapped_pct=0.0,
        )

    module, raw_text = pair
    return attribute_cost(
        module,
        raw_text,
        extraction.function_name,
        measured_time_ms=measured_time_ms,
        trip_counts=trip_counts,
        source_text_for=source_text_for,
    )
