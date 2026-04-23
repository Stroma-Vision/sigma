"""Hotspot grouping."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from sigma.pyscope.analyzer import FileAnalyzer
from sigma.pyscope.filters import should_filter_function
from sigma.pyscope.models import (
    ClassContext,
    FunctionContext,
    Hotspot,
    HotspotGroup,
)
from sigma.pyscope.types import FilterReason, FilterStatsDict

_REASON_TO_COUNTER: dict[FilterReason, str] = {
    "wrapper": "filtered_wrapper",
    "setup_method": "filtered_setup_method",
    "memory_only": "filtered_memory_only",
}


@dataclass(frozen=True, slots=True)
class _GroupMeta:
    """Internal metadata for a hotspot group being built."""

    function: FunctionContext
    class_context: ClassContext | None
    callers: tuple[FunctionContext, ...]
    callees: tuple[FunctionContext, ...]
    external_calls: tuple[str, ...]


@dataclass(slots=True)
class _GroupBuilder:
    """Mutable accumulator for a single hotspot group during grouping.

    Holds the frozen ``_GroupMeta`` (populated once when the group is first
    seen) and the running list of ``Hotspot`` instances bucketed into it.
    Flipped into a ``HotspotGroup`` via ``HotspotGroup.build`` after the
    inner grouping loop finishes.
    """

    meta: _GroupMeta
    hotspots: list[Hotspot] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class FilterStats:
    """Frozen snapshot of filtering statistics produced during hotspot grouping.

    Built once by :meth:`_FilterStatsBuilder.build` and surfaced on
    :class:`GroupedHotspots`. ``filtered_functions`` is a plain dict (not
    ``MappingProxyType``) because a shallow copy is taken at build time and
    the result is never mutated afterwards.
    """

    total_hotspots: int = 0
    filtered_no_file_line: int = 0
    filtered_module_level: int = 0
    filtered_wrapper: int = 0
    filtered_setup_method: int = 0
    filtered_memory_only: int = 0
    filtered_functions: dict[str, FilterReason] = field(default_factory=dict)

    def to_dict(self) -> FilterStatsDict:
        """Serialize to a JSON-safe dict. ``filtered_functions`` is shallow-copied."""
        return FilterStatsDict(
            total_hotspots=self.total_hotspots,
            filtered_no_file_line=self.filtered_no_file_line,
            filtered_module_level=self.filtered_module_level,
            filtered_wrapper=self.filtered_wrapper,
            filtered_setup_method=self.filtered_setup_method,
            filtered_memory_only=self.filtered_memory_only,
            filtered_functions=dict(self.filtered_functions),
        )


@dataclass(slots=True)
class _FilterStatsBuilder:
    """Mutable accumulator for filter statistics during grouping.

    Flipped into a frozen :class:`FilterStats` via :meth:`build` at the end
    of :meth:`HotspotGrouper.group_hotspots` so consumers receive an
    immutable value object.
    """

    total_hotspots: int = 0
    filtered_no_file_line: int = 0
    filtered_module_level: int = 0
    filtered_wrapper: int = 0
    filtered_setup_method: int = 0
    filtered_memory_only: int = 0
    filtered_functions: dict[str, FilterReason] = field(default_factory=dict)

    def build(self) -> FilterStats:
        """Return a frozen snapshot of the current counters and flagged functions."""
        return FilterStats(
            total_hotspots=self.total_hotspots,
            filtered_no_file_line=self.filtered_no_file_line,
            filtered_module_level=self.filtered_module_level,
            filtered_wrapper=self.filtered_wrapper,
            filtered_setup_method=self.filtered_setup_method,
            filtered_memory_only=self.filtered_memory_only,
            filtered_functions=dict(self.filtered_functions),
        )


@dataclass(frozen=True, slots=True)
class GroupedHotspots:
    """Result of ``HotspotGrouper.group_hotspots``.

    Immutable bundle of the grouped and ungrouped hotspots plus the
    :class:`FilterStats` produced during classification. Consumers read
    these fields instead of reaching back into the grouper's attributes.
    """

    groups: tuple[HotspotGroup, ...]
    ungrouped: tuple[Hotspot, ...]
    filter_stats: FilterStats


def _group_key(file_path: str, func: FunctionContext) -> str:
    """Compose the canonical ``"{file}:{qualified_name}"`` group key."""
    return f"{file_path}:{func.qualified_name}"


class HotspotGrouper:
    """Groups hotspots by their containing function."""

    def __init__(self, analyzer: FileAnalyzer) -> None:
        """Initialize the grouper with a FileAnalyzer.

        Parameters
        ----------
            analyzer: FileAnalyzer instance for code analysis.
        """
        self.analyzer = analyzer

    def _resolve_function(
        self,
        hotspot: Hotspot,
        stats: _FilterStatsBuilder,
        *,
        filter_setup_methods: bool,
    ) -> FunctionContext | None:
        """Resolve the enclosing function for a hotspot or return ``None`` if filtered.

        Increments the appropriate counter on ``stats`` for every rejected
        hotspot (missing file/line, module-level, or matched filter). A
        non-``None`` return means the hotspot survived classification and
        should be bucketed into its group.
        """
        if not hotspot.file or not hotspot.line:
            stats.filtered_no_file_line += 1
            return None

        func = self.analyzer.find_function_at_line(hotspot.file, hotspot.line)
        if func is None:
            stats.filtered_module_level += 1
            return None

        # Memory-only filtering happens in the post-grouping loop, not per-hotspot.
        reason = should_filter_function(
            func,
            hotspot.file,
            filter_setup_methods=filter_setup_methods,
        )
        if reason is not None:
            counter = _REASON_TO_COUNTER[reason]
            setattr(stats, counter, getattr(stats, counter) + 1)
            stats.filtered_functions[func.qualified_name] = reason
            return None

        return func

    def _build_group_meta(self, file_path: str, func: FunctionContext) -> _GroupMeta:
        """Build metadata for a new hotspot group."""
        return _GroupMeta(
            function=func,
            class_context=self.analyzer.find_class_for_method(file_path, func),
            callers=tuple(self.analyzer.find_callers(file_path, func)),
            callees=tuple(self.analyzer.find_callees(file_path, func)),
            external_calls=tuple(self.analyzer.find_external_calls(file_path, func)),
        )

    def group_hotspots(
        self,
        hotspots: Sequence[Hotspot],
        min_cpu_percent: float = 0.5,
        *,
        filter_setup_methods: bool = True,
        filter_memory_only: bool = False,
    ) -> GroupedHotspots:
        """Group hotspots by containing function.

        Wrapper functions are always filtered. Setup method and memory-only
        filtering are optional.

        Parameters
        ----------
            hotspots: Hotspot instances to group. Use ``Hotspot.from_dict()``
                to convert raw profiler dicts before calling this method.
            filter_setup_methods: Whether to filter __init__ and similar methods.
            filter_memory_only: Whether to filter functions with only memory hotspots.
            min_cpu_percent: Minimum CPU percentage to keep when filter_memory_only=True.

        Returns
        -------
            ``GroupedHotspots`` bundling the surviving groups, ungrouped
            hotspots, and the frozen :class:`FilterStats` produced during
            classification.
        """
        builders_by_key: dict[str, _GroupBuilder] = {}
        ungrouped: list[Hotspot] = []
        stats = _FilterStatsBuilder(total_hotspots=len(hotspots))

        for hotspot in hotspots:
            func = self._resolve_function(hotspot, stats, filter_setup_methods=filter_setup_methods)
            if func is None:
                ungrouped.append(hotspot)
                continue

            key = _group_key(hotspot.file, func)
            builder = builders_by_key.get(key)
            if builder is None:
                builder = _GroupBuilder(meta=self._build_group_meta(hotspot.file, func))
                builders_by_key[key] = builder
            builder.hotspots.append(hotspot)

        # Build HotspotGroup objects (frozen) with metrics populated.
        groups_list: list[HotspotGroup] = [
            HotspotGroup.build(
                function=b.meta.function,
                hotspots=tuple(b.hotspots),
                class_context=b.meta.class_context,
                callers=b.meta.callers,
                callees=b.meta.callees,
                external_calls=b.meta.external_calls,
            )
            for b in builders_by_key.values()
        ]

        # Post-grouping filter: memory-only hotspots
        if filter_memory_only:
            final_groups: list[HotspotGroup] = []
            for group in groups_list:
                if sum(h.cpu_percent for h in group.hotspots) < min_cpu_percent:
                    ungrouped.extend(group.hotspots)
                    stats.filtered_memory_only += len(group.hotspots)
                    stats.filtered_functions[group.function.qualified_name] = "memory_only"
                else:
                    final_groups.append(group)
        else:
            final_groups = groups_list

        return GroupedHotspots(
            groups=tuple(final_groups),
            ungrouped=tuple(ungrouped),
            filter_stats=stats.build(),
        )
