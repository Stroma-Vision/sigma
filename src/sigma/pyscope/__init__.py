"""pyscope -- Pure Python code understanding library.

Provides AST-based file analysis, backward dataflow slicing,
call graph resolution, and annotated source generation.
Built on LibCST. Zero JAX dependency.

The facade eagerly imports only submodules that do not transitively
pull LibCST (``models``, ``types``, ``filters``, ``source``, ``rendering``).
LibCST-dependent names (``FileAnalyzer``, ``HotspotGrouper``, ``BackwardSlicer``,
``extract_minimal_snippet``, and their companions) are loaded lazily via
:pep:`562` ``__getattr__`` on first attribute access. Importing the facade
or any leaf-safe submodule therefore does not trigger the ~60 ms LibCST
import cost.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sigma.pyscope.filters import should_filter_function
from sigma.pyscope.models import (
    AnnotatedSource,
    ClassContext,
    CodeRange,
    CodeSnippet,
    FileAnalysis,
    FunctionContext,
    Hotspot,
    HotspotGroup,
    HotspotGroupMetrics,
    HotspotGroupRenderContext,
    HotspotMetrics,
)
from sigma.pyscope.rendering import get_annotated_source
from sigma.pyscope.source import (
    clear_source_cache,
    read_source_line,
    read_source_text,
    read_source_text_if_exists,
)
from sigma.pyscope.types import (
    ClassDescriptorDict,
    FilterReason,
    FilterStatsDict,
    FunctionContextDict,
    HotspotDict,
    HotspotGroupDict,
    HotspotMetricsDict,
)

# Lazy exports: each value is ``(submodule, attribute)``. These names pull
# LibCST transitively and are only loaded on first attribute access via the
# PEP 562 ``__getattr__`` hook below. This IS a re-export table; RUF067's
# "only docstrings and re-exports" check does not understand the lazy form.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {  # noqa: RUF067 (PEP 562 lazy re-export table)
    "FileAnalyzer": ("sigma.pyscope.analyzer", "FileAnalyzer"),
    "HotspotGrouper": ("sigma.pyscope.grouper", "HotspotGrouper"),
    "GroupedHotspots": ("sigma.pyscope.grouper", "GroupedHotspots"),
    "FilterStats": ("sigma.pyscope.grouper", "FilterStats"),
    "BackwardSlicer": ("sigma.pyscope.slicer", "BackwardSlicer"),
    "extract_minimal_snippet": ("sigma.pyscope.slicer", "extract_minimal_snippet"),
}

if TYPE_CHECKING:
    from sigma.pyscope.analyzer import FileAnalyzer
    from sigma.pyscope.grouper import FilterStats, GroupedHotspots, HotspotGrouper
    from sigma.pyscope.slicer import BackwardSlicer, extract_minimal_snippet


def __getattr__(name: str) -> object:
    """Lazily import LibCST-dependent names on first access (PEP 562).

    Resolved values are cached on the module namespace so subsequent
    attribute access is a plain dict lookup.
    """
    entry = _LAZY_EXPORTS.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib  # noqa: PLC0415

    module_name, attr_name = entry
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy names in ``dir()`` so interactive tools see the full surface."""
    return sorted(set(globals()) | _LAZY_EXPORTS.keys())


__all__ = [
    "AnnotatedSource",
    "BackwardSlicer",
    "ClassContext",
    "ClassDescriptorDict",
    "CodeRange",
    "CodeSnippet",
    "FileAnalysis",
    "FileAnalyzer",
    "FilterReason",
    "FilterStats",
    "FilterStatsDict",
    "FunctionContext",
    "FunctionContextDict",
    "GroupedHotspots",
    "Hotspot",
    "HotspotDict",
    "HotspotGroup",
    "HotspotGroupDict",
    "HotspotGroupMetrics",
    "HotspotGroupRenderContext",
    "HotspotGrouper",
    "HotspotMetrics",
    "HotspotMetricsDict",
    "clear_source_cache",
    "extract_minimal_snippet",
    "get_annotated_source",
    "read_source_line",
    "read_source_text",
    "read_source_text_if_exists",
    "should_filter_function",
]
