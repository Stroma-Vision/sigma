"""Typed result models for jax-perf commands.

Each command produces a structured result that can be serialised to a
``dict[str, Any]`` for JSON output via ``to_dict()``.  Internal consumers
get full type safety; the external JSON format is unchanged.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Required, TypedDict, cast

from sigma.hlo_analysis.perf import CostFileGroupDict

if TYPE_CHECKING:
    # Runtime access to these types pulls LibCST via
    # ``sigma.pyscope.analyzer`` — keep them type-only here so
    # importing ``jax_perf.schema`` stays cheap.
    from sigma.pyscope import FilterStats
    from sigma.pyscope.models import Hotspot, HotspotGroup

# Re-export Focus and Diff models from their own modules.
from sigma.jax_perf.schema.diff import (
    DiffChangedEntry,
    DiffEntry,
    DiffFusionAddedDict,
    DiffFusionRemovedDict,
    DiffFusionSummary,
    DiffLineDelta,
    DiffResult,
)
from sigma.jax_perf.schema.focus import (
    FocusContext,
    FocusFact,
    FocusInstr,
    FocusInstrSummary,
    FocusNeighbor,
    FocusRepetition,
    FocusResult,
    FocusSuggestion,
    RepetitionExplanation,
    RepetitionInstanceDict,
    ShapeDict,
)
from sigma.pyscope.types import FilterStatsDict, FunctionContextDict, HotspotDict, HotspotGroupDict

__all__ = [
    "BenchResultData",
    "BenchStatsDict",
    "CallSiteDict",
    "CalleeDict",
    "CallerDict",
    "CompareResultData",
    "CostDiffDict",
    "CostsResultData",
    "CostsResultSummaryDict",
    "DiffChangedEntry",
    "DiffEntry",
    "DiffFusionAddedDict",
    "DiffFusionRemovedDict",
    "DiffFusionSummary",
    "DiffLineDelta",
    "DiffResult",
    "ExpensiveOpDict",
    "FocusContext",
    "FocusFact",
    "FocusInstr",
    "FocusInstrSummary",
    "FocusNeighbor",
    "FocusRepetition",
    "FocusResult",
    "FocusSuggestion",
    "FunctionUtilizationDict",
    "FusionSummaryDict",
    "HloResultData",
    "HloSummaryDict",
    "InitResultData",
    "InspectResultData",
    "LineCostChangeDict",
    "MultiCompareResult",
    "MultiCompareResultData",
    "OpBreakdownDict",
    "OptimizationDiffData",
    "ProfileLineEntryDict",
    "ProfileResultData",
    "ProfileSummaryDict",
    "RepetitionExplanation",
    "RepetitionInstanceDict",
    "RooflineShiftDict",
    "ShapeDict",
    "SliceCmdResultData",
    "SliceLineDict",
    "SliceSnippetDict",
    "UnfusedChainDict",
    "UnifiedLineDict",
    "VerifyResultData",
    "VerifySampleDict",
]

# ---------------------------------------------------------------------------
# Forward declarations -- all result types are defined in this module.
# Order: Bench, Compare, Profile (existing), then Hlo, Costs, Inspect,
# Slice, Verify, Init (new).
# ---------------------------------------------------------------------------


class BenchStatsDict(TypedDict, total=False):
    """Shape of ``BenchStats.to_dict()`` output.

    ``mean_ms``, ``std_ms``, ``min_ms``, ``max_ms``, and ``cv_pct`` are
    always present. ``jit_ms`` is optional.
    """

    mean_ms: Required[float]
    std_ms: Required[float]
    min_ms: Required[float]
    max_ms: Required[float]
    cv_pct: Required[float]
    jit_ms: float


@dataclass(frozen=True, slots=True)
class BenchStats:
    """Statistical summary of a benchmark run."""

    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    jit_ms: float | None = None

    def to_dict(self) -> BenchStatsDict:
        """Serialize to a JSON-compatible dict."""
        d: BenchStatsDict = {
            "mean_ms": self.mean_ms,
            "std_ms": self.std_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "cv_pct": round((self.std_ms / self.mean_ms * 100) if self.mean_ms > 0 else 0.0, 2),
        }
        if self.jit_ms is not None:
            d["jit_ms"] = self.jit_ms
        return d


class BenchResultData(TypedDict, total=False):
    """Shape of ``BenchResult.to_dict()`` output.

    Core fields are always present; ``label`` and ``saved_to`` are optional.
    """

    fixture_name: Required[str]
    fixture_file: Required[str]
    n_runs: Required[int]
    warmup: Required[int]
    times_ms: Required[list[float]]
    stats: Required[BenchStatsDict]
    git: Required[dict[str, str | bool]]
    label: str
    saved_to: str


@dataclass(frozen=True, slots=True)
class BenchResult:
    """Result of ``jax-perf bench``."""

    fixture_name: str
    fixture_file: str
    n_runs: int
    warmup: int
    times_ms: tuple[float, ...]
    stats: BenchStats
    git: dict[str, str | bool] = field(default_factory=dict)
    # Mutable post-construction metadata (label, saved_to) stored as extras.
    label: str | None = None
    saved_to: str | None = None

    def to_dict(self) -> BenchResultData:
        """Serialize to a JSON-compatible dict."""
        d: BenchResultData = {
            "fixture_name": self.fixture_name,
            "fixture_file": self.fixture_file,
            "n_runs": self.n_runs,
            "warmup": self.warmup,
            "times_ms": list(self.times_ms),
            "stats": self.stats.to_dict(),
            "git": self.git,
        }
        if self.label is not None:
            d["label"] = self.label
        if self.saved_to is not None:
            d["saved_to"] = self.saved_to
        return d


class LineCostChangeDict(TypedDict):
    """Shape of ``LineCostChange.to_dict()`` output. All keys always emitted."""

    file: str
    line: int
    before_flops: int
    after_flops: int
    change_pct: float
    source_text: str


@dataclass(frozen=True, slots=True)
class LineCostChange:
    """Per-source-line FLOP change between two cost profiles."""

    file: str
    line: int
    before_flops: int
    after_flops: int
    change_pct: float
    source_text: str = ""

    def to_dict(self) -> LineCostChangeDict:
        """Serialize to a JSON-compatible dict."""
        return {
            "file": self.file,
            "line": self.line,
            "before_flops": self.before_flops,
            "after_flops": self.after_flops,
            "change_pct": self.change_pct,
            "source_text": self.source_text,
        }


class RooflineShiftDict(TypedDict):
    """Shape of ``RooflineShift.to_dict()`` output. All keys always emitted."""

    file: str
    line: int
    before_bound: str
    after_bound: str


@dataclass(frozen=True, slots=True)
class RooflineShift:
    """A source line whose roofline classification changed."""

    file: str
    line: int
    before_bound: str
    after_bound: str

    def to_dict(self) -> RooflineShiftDict:
        """Serialize to a JSON-compatible dict."""
        return {
            "file": self.file,
            "line": self.line,
            "before_bound": self.before_bound,
            "after_bound": self.after_bound,
        }


class CostDiffDict(TypedDict):
    """Shape of ``CostDiff.to_dict()`` output. All keys always emitted."""

    before_total_flops: int
    after_total_flops: int
    flops_change_pct: float
    before_total_bytes: int
    after_total_bytes: int
    bytes_change_pct: float
    line_changes: list[LineCostChangeDict]
    roofline_shifts: list[RooflineShiftDict]


@dataclass(frozen=True, slots=True)
class CostDiff:
    """Diff between two cost profiles."""

    before_total_flops: int
    after_total_flops: int
    flops_change_pct: float
    before_total_bytes: int
    after_total_bytes: int
    bytes_change_pct: float
    line_changes: tuple[LineCostChange, ...] = ()
    roofline_shifts: tuple[RooflineShift, ...] = ()

    def to_dict(self) -> CostDiffDict:
        """Serialize to a JSON-compatible dict."""
        return {
            "before_total_flops": self.before_total_flops,
            "after_total_flops": self.after_total_flops,
            "flops_change_pct": self.flops_change_pct,
            "before_total_bytes": self.before_total_bytes,
            "after_total_bytes": self.after_total_bytes,
            "bytes_change_pct": self.bytes_change_pct,
            "line_changes": [lc.to_dict() for lc in self.line_changes],
            "roofline_shifts": [rs.to_dict() for rs in self.roofline_shifts],
        }


class CompareResultData(TypedDict, total=False):
    """Shape of ``CompareResult.to_dict()`` output.

    All scalar fields are always present (even when ``None``). ``cost_diff``
    is emitted only when present.
    """

    fixture_name: Required[str]
    before_label: Required[str]
    after_label: Required[str]
    before_stats: Required[BenchStatsDict]
    after_stats: Required[BenchStatsDict]
    speedup: Required[float | None]
    significant: Required[bool]
    p_value: Required[float | None]
    warnings: Required[list[str]]
    cost_diff: CostDiffDict


@dataclass(frozen=True, slots=True)
class CompareResult:
    """Result of ``jax-perf compare``."""

    fixture_name: str
    before_label: str
    after_label: str
    before_stats: BenchStats
    after_stats: BenchStats
    speedup: float | None
    significant: bool
    p_value: float | None = None
    warnings: tuple[str, ...] = ()
    cost_diff: CostDiff | None = None

    def to_dict(self) -> CompareResultData:
        """Serialize to a JSON-compatible dict."""
        d: CompareResultData = {
            "fixture_name": self.fixture_name,
            "before_label": self.before_label,
            "after_label": self.after_label,
            "before_stats": self.before_stats.to_dict(),
            "after_stats": self.after_stats.to_dict(),
            "speedup": self.speedup,
            "significant": self.significant,
            "p_value": self.p_value,
            "warnings": list(self.warnings),
        }
        if self.cost_diff is not None:
            d["cost_diff"] = self.cost_diff.to_dict()
        return d


class MultiCompareResultData(TypedDict, total=False):
    """Shape of ``MultiCompareResult.to_dict()`` output."""

    before_label: Required[str]
    after_label: Required[str]
    comparisons: Required[list[CompareResultData]]
    geo_mean_speedup: float
    errors: list[str]


@dataclass(frozen=True, slots=True)
class MultiCompareResult:
    """Result of ``jax-perf compare --fixtures`` (cross-fixture comparison)."""

    before_label: str
    after_label: str
    comparisons: tuple[CompareResult, ...]
    geo_mean_speedup: float | None = None
    errors: tuple[str, ...] = ()

    def to_dict(self) -> MultiCompareResultData:
        """Serialize to a JSON-compatible dict."""
        d: MultiCompareResultData = {
            "before_label": self.before_label,
            "after_label": self.after_label,
            "comparisons": [c.to_dict() for c in self.comparisons],
        }
        if self.geo_mean_speedup is not None:
            d["geo_mean_speedup"] = self.geo_mean_speedup
        if self.errors:
            d["errors"] = list(self.errors)
        return d


class ProfileSummaryDict(TypedDict):
    """Shape of ``ProfileSummary.to_dict()`` output. All keys always emitted."""

    total_time_ms: float
    mean_ms: float
    jit_time_ms: float
    n_runs: int
    total_cpu_pct: float
    peak_memory_mb: float


@dataclass(frozen=True, slots=True)
class ProfileSummary:
    """Summary section of a profile result."""

    total_time_ms: float = 0.0
    mean_ms: float = 0.0
    jit_time_ms: float = 0.0
    n_runs: int = 0
    total_cpu_pct: float = 0.0
    peak_memory_mb: float = 0.0

    def to_dict(self) -> ProfileSummaryDict:
        """Serialize to a JSON-compatible dict."""
        return {
            "total_time_ms": self.total_time_ms,
            "mean_ms": self.mean_ms,
            "jit_time_ms": self.jit_time_ms,
            "n_runs": self.n_runs,
            "total_cpu_pct": self.total_cpu_pct,
            "peak_memory_mb": self.peak_memory_mb,
        }


class UnifiedLineDict(TypedDict, total=False):
    """Shape of ``UnifiedLine.to_dict()`` output.

    Core metric fields are always present. File, time, roofline, and
    diagnostic fields are emitted only when non-None / truthy.
    """

    line: Required[int]
    source_text: Required[str]
    flops: Required[int]
    flops_formatted: Required[str]
    read_bytes: Required[int]
    write_bytes: Required[int]
    file: str
    time_ms: float
    cpu_percent: float
    roofline: str
    arithmetic_intensity: float
    utilization_pct: float
    diagnostic: str
    estimated: bool


class ProfileLineEntryDict(TypedDict, total=False):
    """Shape of entries in the ``lines`` list built by ``ProfileResult._build_lines()``.

    Maps each ``UnifiedLine`` (or hotspot) to the shared costs-compatible schema
    so that ``profile`` and ``costs`` consumers can use the same code.
    """

    file: Required[str]
    line: Required[int]
    source_text: Required[str]
    flops: Required[str]
    flops_raw: Required[int]
    read_bytes: Required[int]
    written_bytes: Required[int]
    time_ms: float
    cpu_percent: float
    bound: str
    arithmetic_intensity: float
    line_util_pct: float
    estimated: bool


@dataclass(frozen=True, slots=True)
class UnifiedLine:
    """A single line in the unified Python + HLO view."""

    line: int
    source_text: str = ""
    file: str = ""
    time_ms: float | None = None
    cpu_percent: float | None = None
    flops: int = 0
    flops_formatted: str = ""
    read_bytes: int = 0
    write_bytes: int = 0
    roofline: str | None = None
    arithmetic_intensity: float | None = None
    utilization_pct: float | None = None
    diagnostic: str | None = None
    estimated: bool = False

    def to_dict(self) -> UnifiedLineDict:
        """Serialize to a JSON-compatible dict."""
        d: UnifiedLineDict = {
            "line": self.line,
            "source_text": self.source_text,
            "flops": self.flops,
            "flops_formatted": self.flops_formatted,
            "read_bytes": self.read_bytes,
            "write_bytes": self.write_bytes,
        }
        if self.file:
            d["file"] = self.file
        if self.time_ms is not None:
            d["time_ms"] = self.time_ms
        if self.cpu_percent is not None:
            d["cpu_percent"] = self.cpu_percent
        if self.roofline is not None:
            d["roofline"] = self.roofline
        if self.arithmetic_intensity is not None:
            d["arithmetic_intensity"] = self.arithmetic_intensity
        if self.utilization_pct is not None:
            d["utilization_pct"] = self.utilization_pct
        if self.diagnostic is not None:
            d["diagnostic"] = self.diagnostic
        if self.estimated:
            d["estimated"] = True
        return d


class ProfileResultData(TypedDict, total=False):
    """Shape of ``ProfileResult.to_dict()`` output.

    ``fixture_name``, ``mode``, ``hotspots``, ``stats``, ``summary``, and
    ``lines`` are always present. ``unified``, ``unified_note``,
    ``hotspot_groups``, ``ungrouped_hotspots``, and ``filter_stats`` are
    emitted only when populated.
    """

    fixture_name: Required[str]
    mode: Required[str]
    hotspots: Required[list[HotspotDict]]
    stats: Required[ProfileSummaryDict]
    summary: Required[ProfileSummaryDict]
    lines: Required[list[ProfileLineEntryDict]]
    unified: list[UnifiedLineDict]
    unified_note: str
    hotspot_groups: list[HotspotGroupDict]
    ungrouped_hotspots: list[HotspotDict]
    filter_stats: FilterStatsDict


_EMPTY_IMPORTS: Mapping[str, tuple[str, ...]] = MappingProxyType({})
_EMPTY_RENDERED: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ProfileResult:
    """Result of ``jax-perf profile``.

    ``hotspot_groups`` / ``ungrouped_hotspots`` / ``filter_stats`` hold
    rich domain objects; ``to_dict()`` serialises them exactly once.
    ``file_imports`` and ``hotspot_rendered_source`` carry auxiliary
    data that must be computed with a ``FileAnalyzer`` (LibCST) and are
    resolved by the ``profile`` command before constructing the result.
    ``file_imports`` maps source-file paths to import statements;
    ``hotspot_rendered_source`` maps ``"{file}:{qualified_name}"`` keys
    (matching ``HotspotGrouper._classify_hotspot``) to rendered
    annotated source strings.
    """

    fixture_name: str
    mode: str
    hotspots: tuple[HotspotDict, ...]
    summary: ProfileSummary
    unified: tuple[UnifiedLine, ...] = ()
    unified_note: str | None = None
    hotspot_groups: tuple[HotspotGroup, ...] = ()
    ungrouped_hotspots: tuple[Hotspot, ...] = ()
    filter_stats: FilterStats | None = None
    file_imports: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: _EMPTY_IMPORTS)
    hotspot_rendered_source: Mapping[str, str] = field(default_factory=lambda: _EMPTY_RENDERED)

    def _lines_from_unified(self) -> list[dict[str, Any]]:
        lines: list[dict[str, Any]] = []
        for u in self.unified:
            entry: dict[str, Any] = {
                "file": u.file or "",
                "line": u.line,
                "source_text": u.source_text,
                "flops": u.flops_formatted or "0 FLOP",
                "flops_raw": u.flops,
                "read_bytes": u.read_bytes,
                "written_bytes": u.write_bytes,
            }
            if u.time_ms is not None:
                entry["time_ms"] = u.time_ms
            if u.cpu_percent is not None:
                entry["cpu_percent"] = u.cpu_percent
            if u.roofline is not None:
                entry["bound"] = u.roofline
            if u.arithmetic_intensity is not None:
                entry["arithmetic_intensity"] = u.arithmetic_intensity
            if u.utilization_pct is not None:
                entry["line_util_pct"] = u.utilization_pct
            if u.estimated:
                entry["estimated"] = True
            lines.append(entry)
        return lines

    def _lines_from_hotspots(self) -> list[dict[str, Any]]:
        lines: list[dict[str, Any]] = []
        for hs in self.hotspots:
            entry: dict[str, Any] = {
                "file": hs.get("file", ""),
                "line": hs.get("line", 0),
                "source_text": "",
                "flops": "0 FLOP",
                "flops_raw": 0,
                "read_bytes": 0,
                "written_bytes": 0,
            }
            time_ms = hs.get("time_ms")
            if time_ms is not None:
                entry["time_ms"] = time_ms
            cpu_pct = hs.get("cpu_percent")
            if cpu_pct is not None:
                entry["cpu_percent"] = cpu_pct
            lines.append(entry)
        return lines

    def _build_lines(self) -> list[dict[str, Any]]:
        """Build a flat ``lines`` list using the costs-compatible schema.

        When unified data is available, maps each ``UnifiedLine`` to the
        shared schema.  Otherwise falls back to hotspot data with HLO
        cost fields set to zero/null.
        """
        if self.unified:
            return self._lines_from_unified()
        return self._lines_from_hotspots()

    def to_dict(self) -> ProfileResultData:
        """Serialize to a JSON-compatible dict.

        Includes a ``lines`` key with a flat, costs-compatible per-line
        schema so consumers can process per-line data from either
        ``profile`` or ``costs`` using the same code.
        """
        summary_dict = self.summary.to_dict()
        d: ProfileResultData = {
            "fixture_name": self.fixture_name,
            "mode": self.mode,
            "hotspots": list(self.hotspots),
            "stats": summary_dict,
            "summary": summary_dict,  # deprecated alias — use "stats"
            "lines": cast(list[ProfileLineEntryDict], self._build_lines()),
        }
        if self.unified:
            d["unified"] = [u.to_dict() for u in self.unified]
        if self.unified_note is not None:
            d["unified_note"] = self.unified_note
        if self.hotspot_groups:
            # Local import: ``HotspotGroupRenderContext`` lives in
            # ``sigma.pyscope.models`` which transitively pulls LibCST.
            # Keep the import lazy so importing ``jax_perf.schema`` stays
            # cheap for consumers that never serialize hotspot groups.
            from sigma.pyscope.models import HotspotGroupRenderContext  # noqa: PLC0415

            group_dicts: list[HotspotGroupDict] = []
            for group in self.hotspot_groups:
                file = group.hotspots[0].file if group.hotspots else ""
                imports = self.file_imports.get(file, ())
                rendered_key = f"{file}:{group.function.qualified_name}"
                rendered = self.hotspot_rendered_source.get(rendered_key, "")
                context = HotspotGroupRenderContext(
                    imports=imports,
                    annotated_source_rendered=rendered,
                )
                group_dicts.append(group.to_dict(context))
            d["hotspot_groups"] = group_dicts
        if self.ungrouped_hotspots:
            d["ungrouped_hotspots"] = [h.to_dict() for h in self.ungrouped_hotspots]
        if self.filter_stats is not None:
            d["filter_stats"] = self.filter_stats.to_dict()
        return d


# ---------------------------------------------------------------------------
# HLO command
# ---------------------------------------------------------------------------


class OpBreakdownDict(TypedDict):
    """Shape of each entry in ``HloResult.op_breakdown``."""

    opcode: str
    count: int
    flops: str
    flops_raw: int
    flops_pct: float


class ExpensiveOpDict(TypedDict):
    """Shape of each entry in ``HloResult.expensive_ops``."""

    name: str
    opcode: str
    shape: str
    flops: str
    flops_raw: int
    description: str


class FusionSummaryDict(TypedDict):
    """Shape of each entry in ``HloResult.fusions``.

    ``category_breakdown`` is a frequency map (category name → count) —
    mapping semantics, not a record, so it stays ``dict[str, int]``.
    """

    name: str
    kind: str
    computation: str
    op_count: int
    quality: str
    category_breakdown: dict[str, int]


class UnfusedChainDict(TypedDict):
    """Shape of each entry in ``HloResult.unfused_elementwise_chains``."""

    length: int
    ops: list[str]
    note: str


class HloSummaryDict(TypedDict):
    """Shape of ``dataclasses.asdict(HloSummary)`` output. All keys always emitted."""

    total_ops: int
    total_flops: str
    total_flops_raw: int
    n_fusions: int


@dataclass(frozen=True, slots=True)
class HloSummary:
    """Summary section of an HLO result."""

    total_ops: int = 0
    total_flops: str = "0 FLOP"
    total_flops_raw: int = 0
    n_fusions: int = 0

    def to_dict(self) -> HloSummaryDict:
        """Serialize to a JSON-compatible dict."""
        return cast(HloSummaryDict, dataclasses.asdict(self))


class HloResultData(TypedDict, total=False):
    """Shape of ``HloResult.to_dict()`` output.

    ``fixture_name``, ``stage``, ``summary``, ``op_breakdown``, and
    ``expensive_ops`` are always emitted. All others are optional.
    """

    fixture_name: Required[str]
    stage: Required[str]
    summary: Required[HloSummaryDict]
    op_breakdown: Required[list[OpBreakdownDict]]
    expensive_ops: Required[list[ExpensiveOpDict]]
    pre_summary: HloSummaryDict
    post_summary: HloSummaryDict
    stage_note: str
    fusions: list[FusionSummaryDict]
    unfused_elementwise_chains: list[UnfusedChainDict]
    saved_to: str
    warnings: list[str]


@dataclass(frozen=True, slots=True)
class HloResult:
    """Result of ``jax-perf hlo``."""

    fixture_name: str
    stage: str
    summary: HloSummary = field(default_factory=HloSummary)
    pre_summary: HloSummary | None = None
    post_summary: HloSummary | None = None
    stage_note: str | None = None
    op_breakdown: tuple[OpBreakdownDict, ...] = ()
    expensive_ops: tuple[ExpensiveOpDict, ...] = ()
    fusions: tuple[FusionSummaryDict, ...] | None = None
    unfused_elementwise_chains: tuple[UnfusedChainDict, ...] = ()
    saved_to: str | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> HloResultData:
        """Serialize to a JSON-compatible dict."""
        d: HloResultData = {
            "fixture_name": self.fixture_name,
            "stage": self.stage,
            "summary": self.summary.to_dict(),
            "op_breakdown": list(self.op_breakdown),
            "expensive_ops": list(self.expensive_ops),
        }
        if self.pre_summary is not None:
            d["pre_summary"] = self.pre_summary.to_dict()
        if self.post_summary is not None:
            d["post_summary"] = self.post_summary.to_dict()
        if self.stage_note is not None:
            d["stage_note"] = self.stage_note
        if self.fusions is not None:
            d["fusions"] = list(self.fusions)
        if self.unfused_elementwise_chains:
            d["unfused_elementwise_chains"] = list(self.unfused_elementwise_chains)
        if self.saved_to is not None:
            d["saved_to"] = self.saved_to
        if self.warnings:
            d["warnings"] = list(self.warnings)
        return d


# ---------------------------------------------------------------------------
# Costs command
# ---------------------------------------------------------------------------


class CostsResultSummaryDict(TypedDict, total=False):
    """Shape of ``CostsSummary.to_dict()`` output (jax_perf-owned summary dict).

    Named ``CostsResultSummaryDict`` to avoid collision with
    ``sigma.hlo_analysis.perf.cost.schema.CostsSummaryDict``.

    Required keys are always emitted; optional keys are only emitted when
    the corresponding values are available or non-zero.
    """

    total_flops: Required[str]
    total_flops_raw: Required[int]
    source_mapped_pct: Required[float]
    flops_mapped_pct: Required[float]
    total_read_bytes: Required[int]
    total_written_bytes: Required[int]
    total_bytes: Required[int]
    effective_total_read_bytes: int
    effective_total_written_bytes: int
    effective_total_bytes: int
    unmapped_op_count: int
    unmapped_read_bytes: int
    unmapped_written_bytes: int


@dataclass(frozen=True, slots=True)
class CostsSummary:
    """Summary section of a costs result."""

    total_flops: str = "0 FLOP"
    total_flops_raw: int = 0
    source_mapped_pct: float = 0.0
    flops_mapped_pct: float = 100.0
    total_read_bytes: int = 0
    total_written_bytes: int = 0
    effective_total_read_bytes: int | None = None
    effective_total_written_bytes: int | None = None
    unmapped_op_count: int = 0
    unmapped_read_bytes: int = 0
    unmapped_written_bytes: int = 0

    def to_dict(self) -> CostsResultSummaryDict:
        """Serialize to a JSON-compatible dict."""
        d: CostsResultSummaryDict = {
            "total_flops": self.total_flops,
            "total_flops_raw": self.total_flops_raw,
            "source_mapped_pct": self.source_mapped_pct,
            "flops_mapped_pct": self.flops_mapped_pct,
            "total_read_bytes": self.total_read_bytes,
            "total_written_bytes": self.total_written_bytes,
            "total_bytes": self.total_read_bytes + self.total_written_bytes,
        }
        if self.effective_total_read_bytes is not None:
            d["effective_total_read_bytes"] = self.effective_total_read_bytes
            # effective_total_written_bytes is always set together with effective_total_read_bytes
            d["effective_total_written_bytes"] = self.effective_total_written_bytes or 0
            d["effective_total_bytes"] = self.effective_total_read_bytes + (self.effective_total_written_bytes or 0)
        if self.unmapped_op_count > 0:
            d["unmapped_op_count"] = self.unmapped_op_count
            d["unmapped_read_bytes"] = self.unmapped_read_bytes
            d["unmapped_written_bytes"] = self.unmapped_written_bytes
        return d


class OptimizationDiffData(TypedDict):
    """Shape of ``OptimizationDiff.to_dict()`` output. All keys always emitted."""

    pre_op_count: int
    post_op_count: int
    pre_total_flops: int
    post_total_flops: int
    pre_total_bytes: int
    post_total_bytes: int
    fusion_count: int
    fused_instruction_count: int
    inserted_ops: list[str]
    removed_ops: list[str]


@dataclass(frozen=True, slots=True)
class OptimizationDiff:
    """Pre-opt vs post-opt comparison from ``jax-perf costs --show-optimization``."""

    pre_op_count: int
    post_op_count: int
    pre_total_flops: int
    post_total_flops: int
    pre_total_bytes: int
    post_total_bytes: int
    fusion_count: int
    fused_instruction_count: int
    inserted_ops: tuple[str, ...] = ()
    removed_ops: tuple[str, ...] = ()

    def to_dict(self) -> OptimizationDiffData:
        """Serialize to a JSON-compatible dict."""
        return {
            "pre_op_count": self.pre_op_count,
            "post_op_count": self.post_op_count,
            "pre_total_flops": self.pre_total_flops,
            "post_total_flops": self.post_total_flops,
            "pre_total_bytes": self.pre_total_bytes,
            "post_total_bytes": self.post_total_bytes,
            "fusion_count": self.fusion_count,
            "fused_instruction_count": self.fused_instruction_count,
            "inserted_ops": list(self.inserted_ops),
            "removed_ops": list(self.removed_ops),
        }


class FunctionUtilizationDict(TypedDict):
    """Shape of ``FunctionUtilization.to_dict()`` output. All keys always emitted."""

    utilization_pct: float
    achieved_flops_per_sec: float
    peak_flops_per_sec: float
    bench_mean_ms: float
    total_flops: int
    hw_name: str


@dataclass(frozen=True, slots=True)
class FunctionUtilization:
    """Whole-function hardware utilization derived from bench timing + HLO FLOPs."""

    utilization_pct: float
    achieved_flops_per_sec: float
    peak_flops_per_sec: float
    bench_mean_ms: float
    total_flops: int
    hw_name: str

    def to_dict(self) -> FunctionUtilizationDict:
        """Serialize to a JSON-compatible dict."""
        return {
            "utilization_pct": self.utilization_pct,
            "achieved_flops_per_sec": self.achieved_flops_per_sec,
            "peak_flops_per_sec": self.peak_flops_per_sec,
            "bench_mean_ms": self.bench_mean_ms,
            "total_flops": self.total_flops,
            "hw_name": self.hw_name,
        }


class CostsResultData(TypedDict, total=False):
    """Shape of ``CostsResult.to_dict()`` output (jax_perf-owned shape).

    ``fixture_name``, ``files``, ``summary``, and ``lines`` are always
    emitted. All others are optional.

    Note: this TypedDict captures the *extended* shape that jax_perf emits,
    which includes ``lines``, ``optimization_diff``, ``function_utilization``,
    ``utilization_note``, ``bench_mean_ms``, ``bench_std_ms``, ``jit_ms``, and
    ``warnings`` — fields not declared on the upstream ``CostsDataDict``.
    Do not import or reuse ``CostsDataDict`` here.
    """

    fixture_name: Required[str]
    files: Required[list[CostFileGroupDict]]
    summary: Required[CostsResultSummaryDict]
    lines: Required[list[Any]]
    trip_counts: dict[str, int]
    hw_name: str
    optimization_diff: OptimizationDiffData
    function_utilization: FunctionUtilizationDict
    utilization_note: str
    bench_mean_ms: float
    bench_std_ms: float
    jit_ms: float
    warnings: list[str]


@dataclass(frozen=True, slots=True)
class CostsResult:
    """Result of ``jax-perf costs``."""

    fixture_name: str
    files: tuple[CostFileGroupDict, ...] = ()
    summary: CostsSummary = field(default_factory=CostsSummary)
    trip_counts: dict[str, int] | None = None
    hw_name: str | None = None
    optimization_diff: OptimizationDiff | None = None
    function_utilization: FunctionUtilization | None = None
    utilization_note: str | None = None
    bench_mean_ms: float | None = None
    bench_std_ms: float | None = None
    jit_ms: float | None = None
    warnings: tuple[str, ...] = ()

    def _flatten_lines(self) -> list[dict[str, Any]]:
        """Flatten per-file lines into a single list sorted by ``flops_pct`` descending."""
        flat: list[dict[str, Any]] = []
        for fg in self.files:
            fname = fg.get("file", "")
            for ln in fg.get("lines", []):
                entry = dict(ln)
                entry["file"] = fname
                flat.append(entry)
        flat.sort(key=lambda e: e.get("flops_pct", 0), reverse=True)
        return flat

    def to_dict(self) -> CostsResultData:
        """Serialize to a JSON-compatible dict.

        Includes a top-level ``lines`` key with all per-line entries
        flattened across files and sorted by ``flops_pct`` descending,
        each stamped with a ``file`` field for provenance.
        """
        d: CostsResultData = {
            "fixture_name": self.fixture_name,
            "files": list(self.files),
            "summary": self.summary.to_dict(),
            "lines": self._flatten_lines(),
        }
        if self.trip_counts is not None:
            d["trip_counts"] = self.trip_counts
        if self.hw_name is not None:
            d["hw_name"] = self.hw_name
        if self.optimization_diff is not None:
            d["optimization_diff"] = self.optimization_diff.to_dict()
        if self.function_utilization is not None:
            d["function_utilization"] = self.function_utilization.to_dict()
        if self.utilization_note is not None:
            d["utilization_note"] = self.utilization_note
        if self.bench_mean_ms is not None:
            d["bench_mean_ms"] = self.bench_mean_ms
        if self.bench_std_ms is not None:
            d["bench_std_ms"] = self.bench_std_ms
        if self.jit_ms is not None:
            d["jit_ms"] = self.jit_ms
        if self.warnings:
            d["warnings"] = list(self.warnings)
        return d


# ---------------------------------------------------------------------------
# Inspect command
# ---------------------------------------------------------------------------


class CallerDict(TypedDict):
    """Shape of each entry in ``InspectResult.callers``."""

    caller: str
    file: str
    line: int


class CalleeDict(TypedDict):
    """Shape of each entry in ``InspectResult.callees``."""

    name: str
    file: str | None
    line: int


class InspectResultData(TypedDict, total=False):
    """Shape of ``InspectResult.to_dict()`` output.

    ``file`` is always present. All other keys are optional.
    """

    file: Required[str]
    function: FunctionContextDict
    callers: list[CallerDict]
    callees: list[CalleeDict]
    imports: list[str]
    search_note: str


@dataclass(frozen=True, slots=True)
class InspectResult:
    """Result of ``jax-perf inspect``."""

    file: str
    function: FunctionContextDict | None = None
    callers: tuple[CallerDict, ...] | None = None
    callees: tuple[CalleeDict, ...] | None = None
    imports: tuple[str, ...] | None = None
    search_note: str | None = None

    def to_dict(self) -> InspectResultData:
        """Serialize to a JSON-compatible dict."""
        d: InspectResultData = {"file": self.file}
        if self.function is not None:
            d["function"] = self.function
        if self.callers is not None:
            d["callers"] = list(self.callers)
        if self.callees is not None:
            d["callees"] = list(self.callees)
        if self.imports is not None:
            d["imports"] = list(self.imports)
        if self.search_note is not None:
            d["search_note"] = self.search_note
        return d


# ---------------------------------------------------------------------------
# Slice command
# ---------------------------------------------------------------------------


class SliceLineDict(TypedDict):
    """Shape of each entry in ``SliceSnippet.lines``."""

    line: int
    text: str


class CallSiteDict(TypedDict):
    """Shape of each entry in ``SliceCmdResult.called_from``."""

    file: str
    line: int
    caller: str
    text: str


class SliceSnippetDict(TypedDict):
    """Shape of ``dataclasses.asdict(SliceSnippet)`` output. All keys always emitted."""

    lines: list[SliceLineDict]
    start_line: int
    end_line: int


@dataclass(frozen=True, slots=True)
class SliceSnippet:
    """Snippet section of a slice result."""

    lines: tuple[SliceLineDict, ...] = ()
    start_line: int = 0
    end_line: int = 0

    def to_dict(self) -> SliceSnippetDict:
        """Serialize to a JSON-compatible dict."""
        return cast(SliceSnippetDict, dataclasses.asdict(self))


class SliceCmdResultData(TypedDict):
    """Shape of ``SliceCmdResult.to_dict()`` output. All keys always emitted."""

    file: str
    target_line: int
    function: str | None
    snippet: SliceSnippetDict
    dependencies: list[str]
    called_from: list[CallSiteDict]
    included_lines: list[int]


@dataclass(frozen=True, slots=True)
class SliceCmdResult:
    """Result of ``jax-perf slice``."""

    file: str
    target_line: int
    function: str | None = None
    snippet: SliceSnippet = field(default_factory=SliceSnippet)
    dependencies: tuple[str, ...] = ()
    called_from: tuple[CallSiteDict, ...] = ()
    included_lines: tuple[int, ...] = ()

    def to_dict(self) -> SliceCmdResultData:
        """Serialize to a JSON-compatible dict."""
        return {
            "file": self.file,
            "target_line": self.target_line,
            "function": self.function,
            "snippet": self.snippet.to_dict(),
            "dependencies": list(self.dependencies),
            "called_from": list(self.called_from),
            "included_lines": list(self.included_lines),
        }


# ---------------------------------------------------------------------------
# Verify command
# ---------------------------------------------------------------------------


class VerifySampleDict(TypedDict, total=False):
    """Shape of each entry in ``VerifyResult.samples``.

    ``index``, ``passed``, and ``status`` are always present. Remaining
    keys are populated per ``status``: ``max_diff`` for mismatches,
    ``error`` / ``before_structure`` / ``after_structure`` for structure
    mismatches, ``exception_type`` / ``error`` for crashes.
    """

    index: Required[int]
    passed: Required[bool]
    status: Required[str]
    max_diff: float
    error: str
    before_structure: str
    after_structure: str
    exception_type: str


class VerifyResultData(TypedDict):
    """Shape of ``dataclasses.asdict(VerifyResult)`` output. All keys always emitted."""

    fixture_name: str
    n_samples: int
    atol: float
    rtol: float
    samples: list[VerifySampleDict]
    result: str
    device: str


@dataclass(frozen=True, slots=True)
class VerifyResult:
    """Result of ``jax-perf verify``."""

    fixture_name: str
    n_samples: int
    atol: float
    rtol: float
    samples: tuple[VerifySampleDict, ...] = ()
    result: str = "PASS"
    device: str = "unknown"

    def to_dict(self) -> VerifyResultData:
        """Serialize to a JSON-compatible dict."""
        return cast(VerifyResultData, dataclasses.asdict(self))


# ---------------------------------------------------------------------------
# Init command
# ---------------------------------------------------------------------------


class InitResultData(TypedDict):
    """Shape of ``dataclasses.asdict(InitResult)`` output. All keys always emitted."""

    directory: str
    created: bool
    files: list[str]
    existing_files: list[str]


@dataclass(frozen=True, slots=True)
class InitResult:
    """Result of ``jax-perf init``."""

    directory: str
    created: bool
    files: tuple[str, ...] = ()
    existing_files: tuple[str, ...] = ()

    def to_dict(self) -> InitResultData:
        """Serialize to a JSON-compatible dict."""
        return cast(InitResultData, dataclasses.asdict(self))
