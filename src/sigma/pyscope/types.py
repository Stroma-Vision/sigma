"""Serialization TypedDict shapes for ``pyscope`` dataclasses.

Each ``TypedDict`` here describes the JSON-safe dict produced by a
matching dataclass's ``to_dict()`` method in :mod:`sigma.pyscope.models`.
Keeping the schemas separate from the runtime dataclasses lets callers
import the shapes (for type-annotating storage layers, JSON round-trips,
etc.) without pulling in the dataclass definitions.
"""

from __future__ import annotations

from typing import Literal, Required, TypedDict

FilterReason = Literal["wrapper", "setup_method", "memory_only"]


class FunctionContextDict(TypedDict, total=False):
    """JSON shape of ``FunctionContext.to_dict()`` output.

    Required keys are always set. Optional keys (``docstring``,
    ``class_name``, ``class_qualified_name``, ``decorator_names``,
    ``base_classes``) appear only when the source data carries them or
    the caller resolves the enclosing class.
    """

    name: Required[str]
    qualified_name: Required[str]
    file: Required[str]
    start_line: Required[int]
    end_line: Required[int]
    parameters: Required[tuple[str, ...]]
    return_type: Required[str | None]
    decorators: Required[tuple[str, ...]]
    is_method: Required[bool]
    is_async: Required[bool]
    decorator_names: tuple[str, ...]
    docstring: str | None
    class_name: str | None
    class_qualified_name: str | None
    base_classes: tuple[str, ...]


class ClassDescriptorDict(TypedDict, total=False):
    """JSON shape of ``ClassContext.to_dict()`` output."""

    name: Required[str]
    qualified_name: Required[str]
    start_line: Required[int]
    end_line: Required[int]
    base_classes: Required[tuple[str, ...]]
    docstring: str | None


class HotspotDict(TypedDict, total=False):
    """Typed shape of ``Hotspot.to_dict()`` output."""

    file: str
    line: int
    function: str
    cpu_percent: float
    cpu_python_pct: float
    cpu_native_pct: float
    memory_mb: float
    time_ms: float
    flags: tuple[str, ...]


class HotspotMetricsDict(TypedDict):
    """JSON shape of ``HotspotMetrics.to_dict()`` output."""

    line: int
    cpu_percent: float
    memory_mb: float


class FilterStatsDict(TypedDict):
    """JSON shape of ``FilterStats.to_dict()`` output."""

    total_hotspots: int
    filtered_no_file_line: int
    filtered_module_level: int
    filtered_wrapper: int
    filtered_setup_method: int
    filtered_memory_only: int
    filtered_functions: dict[str, FilterReason]


class HotspotGroupDict(TypedDict):
    """JSON shape of ``HotspotGroup.to_dict()`` output."""

    function: FunctionContextDict
    class_context: ClassDescriptorDict | None
    hotspots: tuple[HotspotDict, ...]
    hotspot_metrics: tuple[HotspotMetricsDict, ...]
    hotspot_lines: tuple[int, ...]
    callers: tuple[FunctionContextDict, ...]
    callees: tuple[FunctionContextDict, ...]
    external_calls: tuple[str, ...]
    imports: tuple[str, ...]
    total_cpu_percent: float
    total_memory_mb: float
    annotated_source_rendered: str
