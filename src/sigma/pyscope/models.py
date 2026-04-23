"""Data models for Python code analysis, slicing, and hotspot grouping."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from sigma.pyscope.types import (
    ClassDescriptorDict,
    FunctionContextDict,
    HotspotDict,
    HotspotGroupDict,
    HotspotMetricsDict,
)


@dataclass(frozen=True, slots=True)
class CodeRange:
    """Line range in source code (1-indexed, inclusive)."""

    start_line: int
    end_line: int

    def contains(self, line: int) -> bool:
        """Check if a line number is within this range."""
        return self.start_line <= line <= self.end_line

    def __len__(self) -> int:
        """Return the number of lines in this range."""
        return self.end_line - self.start_line + 1


@dataclass(frozen=True, slots=True)
class FunctionContext:
    """Extracted context for a function or method."""

    name: str
    qualified_name: str  # e.g., "ClassName.method_name" or "function_name"
    source_code: str  # Full function source with formatting preserved
    range: CodeRange
    docstring: str | None = None
    decorators: tuple[str, ...] = ()  # Full decorator source (e.g. "functools.wraps(fn)")
    decorator_names: tuple[str, ...] = ()  # Normalized dotted names (e.g. "functools.wraps"); "" when unnamed
    parameters: tuple[str, ...] = ()  # Parameter names with types
    return_type: str | None = None
    is_method: bool = False
    class_name: str | None = None  # Bare enclosing class name (for display)
    class_qualified_name: str | None = None  # Qualified enclosing class name (for lookup)
    is_async: bool = False

    def to_dict(self, *, file: str, base_classes: tuple[str, ...] = ()) -> FunctionContextDict:
        """Serialize to a JSON-safe dict.

        ``file`` is keyword-only because the dataclass does not carry the
        owning file path. ``base_classes`` defaults to empty -- callers
        resolve them from ``FileAnalysis.classes`` when relevant.
        ``docstring``, ``class_name``, and ``class_qualified_name`` are
        omitted when ``None``; ``base_classes`` and ``decorator_names``
        are omitted when empty.
        """
        d: FunctionContextDict = {
            "name": self.name,
            "qualified_name": self.qualified_name,
            "file": file,
            "start_line": self.range.start_line,
            "end_line": self.range.end_line,
            "parameters": self.parameters,
            "return_type": self.return_type,
            "decorators": self.decorators,
            "is_method": self.is_method,
            "is_async": self.is_async,
        }
        if self.decorator_names:
            d["decorator_names"] = self.decorator_names
        if self.docstring is not None:
            d["docstring"] = self.docstring
        if self.class_name is not None:
            d["class_name"] = self.class_name
        if self.class_qualified_name is not None:
            d["class_qualified_name"] = self.class_qualified_name
        if base_classes:
            d["base_classes"] = base_classes
        return d


@dataclass(frozen=True, slots=True)
class ClassContext:
    """Extracted context for a class."""

    name: str
    source_code: str
    range: CodeRange
    docstring: str | None = None
    base_classes: tuple[str, ...] = ()
    methods: tuple[FunctionContext, ...] = ()
    # Qualified class path, e.g. "Outer.Inner" for nested classes or
    # "factory.Inner" for classes defined inside a function. Defaults to
    # empty so directly-constructed ClassContexts (tests, legacy
    # callers) keep working; the visitor always sets it.
    qualified_name: str = ""

    def to_dict(self) -> ClassDescriptorDict:
        """Serialize to a JSON-safe dict. ``docstring`` is omitted when ``None``."""
        d: ClassDescriptorDict = {
            "name": self.name,
            "qualified_name": self.qualified_name or self.name,
            "start_line": self.range.start_line,
            "end_line": self.range.end_line,
            "base_classes": self.base_classes,
        }
        if self.docstring is not None:
            d["docstring"] = self.docstring
        return d


_CallType = Literal["simple", "method", "self_method", "attribute"]


@dataclass(frozen=True, slots=True)
class _CallInfo:
    """Information about a function call site."""

    caller_qualified_name: str  # Function making the call
    callee_name: str  # Function being called (may be unqualified) -- used for matching
    line: int
    call_type: _CallType = "simple"
    receiver: str | None = None  # 'self', 'obj', or None for simple calls
    # Human-readable rendering of the call (e.g. "np.array", "np.random.rand").
    # Used for external-call display; matching still goes through ``callee_name``.
    # Defaults to ``callee_name`` when the visitor does not populate it.
    display_name: str = ""


@dataclass(frozen=True, slots=True)
class _ImportInfo:
    """A parsed import statement for cross-module resolution."""

    module: str | None  # "pymdp.maths" for from-imports, dotted name for plain imports
    names: tuple[str, ...]  # ("compute_log_likelihood",) or ("*",)
    aliases: tuple[tuple[str, str], ...]  # ((local_name, original_name), ...)
    is_from: bool  # True = "from X import Y"
    # Number of leading dots in a from-import (``from .foo import bar`` -> 1,
    # ``from ..foo import bar`` -> 2). Always ``0`` for plain ``import`` and
    # for absolute ``from pkg import bar``.
    relative_level: int = 0


@dataclass(frozen=True, slots=True)
class FileAnalysis:
    """Complete analysis of a Python file."""

    file_path: str
    imports: tuple[str, ...]
    functions: MappingProxyType[str, FunctionContext]  # qualified_name -> FunctionContext
    classes: MappingProxyType[str, ClassContext]  # qualified_name -> ClassContext
    calls: tuple[_CallInfo, ...]  # All calls in the file
    parsed_imports: tuple[_ImportInfo, ...] = ()  # Structured import data for cross-module resolution


# --- Slicer models ---

_VarKind = Literal["assign", "augassign", "annassign", "for", "with", "walrus", "param", "except"]


@dataclass(frozen=True, slots=True)
class _VarDefinition:
    """A variable definition with context for slicing."""

    line: int
    kind: _VarKind
    in_block: int | None = None  # Line of enclosing if/for/while/try header


@dataclass(frozen=True, slots=True)
class _SliceResult:
    """Result of backward slicing from a target line."""

    needed_lines: frozenset[int]
    block_headers: frozenset[int]  # Control-flow headers to include for coherence
    external_inputs: frozenset[str]  # Vars with no in-function definition (params, globals)
    mutation_lines: frozenset[int]  # Lines that mutate needed containers


CodeSnippetKind = Literal["slice", "window"]


@dataclass(frozen=True, slots=True)
class CodeSnippet:
    """A minimal code slice with context.

    ``kind`` distinguishes the two semantics produced by
    :func:`sigma.pyscope.slicer.extract_minimal_snippet`: ``"slice"`` is a
    backward-sliced function excerpt; ``"window"`` is a small
    context window around a module-level target (no enclosing function).
    Defaults to ``"slice"`` to keep backward compatibility for
    directly-constructed instances.
    """

    file: str
    start_line: int
    end_line: int
    code: str
    label: str  # e.g., "target", "helper:func_name"
    kind: CodeSnippetKind = "slice"


# --- Hotspot models ---


# Common key aliases used by various profiler outputs and legacy dicts.
_KEY_ALIASES: dict[str, str] = {
    "line_number": "line",
    "lineno": "line",
    "time_pct": "cpu_percent",
    "cpu_python": "cpu_python_pct",
    "cpu_native": "cpu_native_pct",
    "cpu_python_percent": "cpu_python_pct",
    "cpu_native_percent": "cpu_native_pct",
    "n_cpu_percent_python": "cpu_python_pct",
    "n_cpu_percent_c": "cpu_native_pct",
    "peak_mb": "memory_mb",
    "n_peak_mb": "memory_mb",
}


def _normalize_hotspot_keys(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Collapse key aliases via ``_KEY_ALIASES``; first occurrence of a canonical key wins.

    When both a canonical key and an alias are present (e.g. ``"cpu_percent"``
    and ``"time_pct"``), whichever appears first in ``mapping`` is retained.
    Unknown keys pass through unchanged.
    """
    norm: dict[str, Any] = {}
    for k, v in mapping.items():
        canonical = _KEY_ALIASES.get(k, k)
        if canonical not in norm:
            norm[canonical] = v
    return norm


@dataclass(frozen=True, slots=True)
class Hotspot:
    """A single profiler hotspot with typed fields."""

    file: str
    line: int
    function: str
    cpu_percent: float
    cpu_python_pct: float = 0.0
    cpu_native_pct: float = 0.0
    memory_mb: float = 0.0
    time_ms: float = 0.0
    flags: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, d: HotspotDict | Mapping[str, Any]) -> Hotspot:
        """Construct a ``Hotspot`` from a profiler dict, handling key variations.

        Accepts either a fully-typed ``HotspotDict`` or an arbitrary
        ``Mapping`` of profiler-emitted keys. Unknown keys are silently
        ignored so callers can pass raw profiler output without stripping
        extra fields first.
        """
        norm = _normalize_hotspot_keys(d)

        flags_raw = norm.get("flags", ())
        flags = flags_raw if isinstance(flags_raw, tuple) else tuple(flags_raw)

        cpu: float = float(norm.get("cpu_percent", 0.0))
        cpu_py: float = float(norm.get("cpu_python_pct", 0.0))
        cpu_nat: float = float(norm.get("cpu_native_pct", 0.0))

        # If cpu_percent is missing but python/native are present, sum them.
        # Check key membership (not truthiness) so an explicit ``0.0`` from the
        # profiler is preserved rather than overridden by the python/native sum.
        if "cpu_percent" not in norm and (cpu_py or cpu_nat):
            cpu = cpu_py + cpu_nat

        return cls(
            file=norm.get("file", ""),
            line=norm.get("line", 0),
            function=norm.get("function", ""),
            cpu_percent=cpu,
            cpu_python_pct=cpu_py,
            cpu_native_pct=cpu_nat,
            memory_mb=float(norm.get("memory_mb", 0.0)),
            time_ms=float(norm.get("time_ms", 0.0)),
            flags=flags,
        )

    def to_dict(self) -> HotspotDict:
        """Serialize to a plain dict (JSON-safe)."""
        return HotspotDict(
            file=self.file,
            line=self.line,
            function=self.function,
            cpu_percent=self.cpu_percent,
            cpu_python_pct=self.cpu_python_pct,
            cpu_native_pct=self.cpu_native_pct,
            memory_mb=self.memory_mb,
            time_ms=self.time_ms,
            flags=self.flags,
        )


@dataclass(frozen=True, slots=True)
class HotspotMetrics:
    """Per-line profiling numbers (generic, not tied to any specific profiler)."""

    line: int
    cpu_percent: float = 0.0
    memory_mb: float = 0.0

    def format_annotation(self) -> str:
        """Format as inline annotation comment."""
        parts: list[str] = []
        if self.cpu_percent > 0:
            parts.append(f"{self.cpu_percent:.1f}% CPU")
        if self.memory_mb > 0:
            parts.append(f"{self.memory_mb:.1f}MB")
        return f"# <<< HOTSPOT: {', '.join(parts)}" if parts else "# <<< HOTSPOT"

    def to_dict(self) -> HotspotMetricsDict:
        """Serialize to a JSON-safe dict."""
        return HotspotMetricsDict(line=self.line, cpu_percent=self.cpu_percent, memory_mb=self.memory_mb)


@dataclass(frozen=True, slots=True)
class HotspotGroupMetrics:
    """Per-group aggregated hotspot metrics.

    Single source of truth for the aggregated view of a ``HotspotGroup``:
    insertion-ordered ``hotspot_lines`` (non-deduped), per-line
    ``HotspotMetrics`` (deduped by line, zero-line entries skipped, sorted
    by line), and the group's ``total_cpu_percent`` / ``total_memory_mb``
    sums (both computed with zero-line hotspots excluded).
    """

    hotspot_lines: tuple[int, ...]
    per_line: tuple[HotspotMetrics, ...]
    total_cpu_percent: float
    total_memory_mb: float

    @classmethod
    def from_hotspots(cls, hotspots: Sequence[Hotspot]) -> HotspotGroupMetrics:
        """Aggregate ``hotspots`` into a ``HotspotGroupMetrics``.

        ``hotspot_lines`` preserves the input order (no dedup). ``per_line``
        dedupes by line (summing ``cpu_percent`` and ``memory_mb`` across
        hotspots sharing a line), skips ``h.line <= 0`` entries, and is
        sorted ascending by line. ``total_cpu_percent`` and
        ``total_memory_mb`` also exclude ``h.line <= 0`` hotspots.
        """
        hotspot_lines = tuple(h.line for h in hotspots)

        total_cpu = 0.0
        total_memory = 0.0
        by_line: dict[int, HotspotMetrics] = {}

        for h in hotspots:
            if h.line <= 0:
                continue

            total_cpu += h.cpu_percent
            total_memory += h.memory_mb

            existing = by_line.get(h.line)
            if existing is None:
                by_line[h.line] = HotspotMetrics(
                    line=h.line,
                    cpu_percent=h.cpu_percent,
                    memory_mb=h.memory_mb,
                )
            else:
                by_line[h.line] = HotspotMetrics(
                    line=h.line,
                    cpu_percent=existing.cpu_percent + h.cpu_percent,
                    memory_mb=existing.memory_mb + h.memory_mb,
                )

        per_line = tuple(by_line[line] for line in sorted(by_line))
        return cls(
            hotspot_lines=hotspot_lines,
            per_line=per_line,
            total_cpu_percent=total_cpu,
            total_memory_mb=total_memory,
        )

    @property
    def by_line(self) -> MappingProxyType[int, HotspotMetrics]:
        """Read-only ``line -> HotspotMetrics`` view, used by the annotator."""
        return MappingProxyType({m.line: m for m in self.per_line})


@dataclass(frozen=True, slots=True)
class HotspotGroupRenderContext:
    """Auxiliary data needed to serialize a :class:`HotspotGroup`.

    ``imports`` are the import statements of the file containing the
    group's function; ``annotated_source_rendered`` is the string
    produced by :func:`sigma.pyscope.rendering.get_annotated_source`
    applied to :meth:`AnnotatedSource.from_group`. Neither can be
    derived from the group alone, so callers assemble them and pass
    them in.
    """

    imports: tuple[str, ...]
    annotated_source_rendered: str


@dataclass(frozen=True, slots=True)
class HotspotGroup:
    """Group of hotspots in the same function."""

    function: FunctionContext
    hotspots: tuple[Hotspot, ...]  # Typed hotspot instances
    metrics: HotspotGroupMetrics
    class_context: ClassContext | None = None
    callers: tuple[FunctionContext, ...] = ()
    callees: tuple[FunctionContext, ...] = ()
    external_calls: tuple[str, ...] = ()

    @classmethod
    def build(
        cls,
        *,
        function: FunctionContext,
        hotspots: tuple[Hotspot, ...],
        class_context: ClassContext | None = None,
        callers: tuple[FunctionContext, ...] = (),
        callees: tuple[FunctionContext, ...] = (),
        external_calls: tuple[str, ...] = (),
    ) -> HotspotGroup:
        """Construct a ``HotspotGroup`` with its aggregated ``metrics`` populated."""
        return cls(
            function=function,
            hotspots=hotspots,
            metrics=HotspotGroupMetrics.from_hotspots(hotspots),
            class_context=class_context,
            callers=callers,
            callees=callees,
            external_calls=external_calls,
        )

    def to_dict(self, context: HotspotGroupRenderContext) -> HotspotGroupDict:
        """Serialize to a JSON-safe dict.

        ``context`` bundles the auxiliary data (``imports``,
        ``annotated_source_rendered``) that the group itself cannot
        compute: imports come from the file containing the function,
        and the rendered annotated source is produced by
        ``AnnotatedSource.from_group`` + ``get_annotated_source``.
        Function/caller/callee file paths are taken from the first
        hotspot, which by construction shares the function's file.
        Caller/callee dicts use the same file because pyscope groups
        by intra-file function membership. Per-line metrics, totals,
        and hotspot lines are read from ``self.metrics``, the single
        source of truth for group aggregations.
        """
        file = self.hotspots[0].file if self.hotspots else ""
        base_classes = self.class_context.base_classes if self.class_context else ()
        return HotspotGroupDict(
            function=self.function.to_dict(file=file, base_classes=base_classes),
            class_context=self.class_context.to_dict() if self.class_context else None,
            hotspots=tuple(h.to_dict() for h in self.hotspots),
            hotspot_metrics=tuple(m.to_dict() for m in self.metrics.per_line),
            hotspot_lines=self.metrics.hotspot_lines,
            callers=tuple(c.to_dict(file=file) for c in self.callers),
            callees=tuple(c.to_dict(file=file) for c in self.callees),
            external_calls=self.external_calls,
            imports=context.imports,
            total_cpu_percent=self.metrics.total_cpu_percent,
            total_memory_mb=self.metrics.total_memory_mb,
            annotated_source_rendered=context.annotated_source_rendered,
        )


@dataclass(frozen=True, slots=True)
class AnnotatedSource:
    """Function source annotated with profiling data and call graph context."""

    function: FunctionContext
    class_context: ClassContext | None
    callers: tuple[FunctionContext, ...]
    callees: tuple[FunctionContext, ...]
    imports: tuple[str, ...]
    hotspot_lines: tuple[int, ...]  # Absolute line numbers with hotspots
    hotspot_metrics: MappingProxyType[int, HotspotMetrics]  # line -> metrics
    total_cpu_percent: float
    total_memory_mb: float
    external_calls: tuple[str, ...] = ()

    @classmethod
    def from_group(cls, group: HotspotGroup, imports: tuple[str, ...]) -> AnnotatedSource:
        """Build an ``AnnotatedSource`` from a grouped hotspot cluster.

        Reads the group's aggregated ``metrics`` (single source of truth
        for per-line metrics and totals) rather than recomputing them.
        """
        return cls(
            function=group.function,
            class_context=group.class_context,
            callers=group.callers,
            callees=group.callees,
            imports=imports,
            hotspot_lines=group.metrics.hotspot_lines,
            hotspot_metrics=group.metrics.by_line,
            total_cpu_percent=group.metrics.total_cpu_percent,
            total_memory_mb=group.metrics.total_memory_mb,
            external_calls=group.external_calls,
        )

    def get_annotated_source(self, max_lines: int = 200, context_lines: int = 15) -> str:
        """Delegate to the module-level function in ``sigma.pyscope.rendering``."""
        # Local import to avoid a circular dependency: ``rendering`` imports
        # ``AnnotatedSource``/``HotspotMetrics`` from this module.
        from sigma.pyscope.rendering import get_annotated_source  # noqa: PLC0415

        return get_annotated_source(self, max_lines, context_lines)
