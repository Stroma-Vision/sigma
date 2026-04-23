"""JSON cache schema TypedDicts for the ``jax_perf.cache`` boundary.

These types describe the bytes-on-disk format of the cost cache.  They are
intentionally separated from the in-memory domain types in
:mod:`sigma.hlo_analysis.perf.cost_models` to make the dependency direction
explicit: ``jax_perf.cache`` imports from here; internal cost-attribution code
does not.
"""

from __future__ import annotations

from typing import Required, TypedDict


class CostLineDict(TypedDict, total=False):
    """Shape of a single line entry in the serialized ``CostsResult.files[].lines[]``."""

    line: Required[int]
    source_text: Required[str]
    flops: Required[str]
    flops_raw: Required[int]
    flops_pct: Required[float]
    op_types: Required[list[str]]
    shape_summary: Required[str | None]
    read_bytes: Required[int]
    written_bytes: Required[int]
    total_bytes: Required[int]
    bound: Required[str | None]
    arithmetic_intensity: Required[float | None]
    dtypes: Required[list[str]]
    compute_flops: Required[int]
    movement_ops: Required[int]
    fusion_groups: list[dict[str, object]]
    effective_read_bytes: int
    effective_written_bytes: int
    ridge_ratio: float
    dtype_warning: str
    est_ms: float
    line_util_pct: float
    est_ms_note: str


class CostFileGroupDict(TypedDict):
    """Shape of a file group in ``CostsResult.files[]``."""

    file: str
    lines: list[CostLineDict]


class CostsSummaryDict(TypedDict, total=False):
    """Shape of ``CostsResult.summary`` when serialized."""

    total_flops: Required[str]
    total_flops_raw: Required[int]
    source_mapped_pct: Required[float]
    flops_mapped_pct: Required[float]
    total_read_bytes: Required[int]
    total_written_bytes: Required[int]
    effective_total_read_bytes: int
    effective_total_written_bytes: int
    unmapped_op_count: int
    unmapped_read_bytes: int
    unmapped_written_bytes: int


class CostsDataDict(TypedDict, total=False):
    """Shape of ``CostsResult.to_dict()`` output consumed by ``jax_perf.cache``."""

    fixture_name: Required[str]
    files: Required[list[CostFileGroupDict]]
    summary: Required[CostsSummaryDict]
    trip_counts: dict[str, int] | None
    hw_name: str | None
