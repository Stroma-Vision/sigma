"""Filters for excluding profiling wrappers, setup methods, and low-value hotspots."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sigma.pyscope.models import FunctionContext, Hotspot
from sigma.pyscope.types import FilterReason

# Known profiling wrapper patterns
_WRAPPER_DECORATORS = frozenset({
    "functools.wraps",
    "wraps",
})

_WRAPPER_NAMES = frozenset({
    "wrapper",
    "_wrapper",
    "__wrapper",
    "inner",
    "_inner",
    "decorated",
    "_decorated",
})

_PROFILING_FILE_NAMES = frozenset({
    "profiling.py",
    "profiler.py",
    "profile.py",
    "timing.py",
    "tracing.py",
})

# Setup/initialization methods that are not hot paths
_SETUP_METHOD_NAMES = frozenset({
    "__init__",
    "__new__",
    "__post_init__",
    "__init_subclass__",
    "_init",
    "setup",
    "_setup",
    "__setup__",
    "initialize",
    "_initialize",
    "configure",
    "_configure",
})


def _is_wrapper_function(func: FunctionContext, file_path: str) -> bool:
    """Return whether this looks like a decorator/profiling wrapper (low-signal for optimization)."""
    decs = func.decorator_names or func.decorators
    has_wraps_decorator = any(d in _WRAPPER_DECORATORS for d in decs)
    in_profiling_file = Path(file_path).name in _PROFILING_FILE_NAMES
    short_wrapper_name = func.name in _WRAPPER_NAMES
    nested_tail_is_wrapper = (
        "." in func.qualified_name and func.qualified_name.rsplit(".", maxsplit=1)[-1] in _WRAPPER_NAMES
    )

    return (
        (in_profiling_file and (short_wrapper_name or has_wraps_decorator))
        or (has_wraps_decorator and short_wrapper_name)
        or nested_tail_is_wrapper
    )


def should_filter_function(
    func: FunctionContext,
    file_path: str,
    *,
    filter_wrappers: bool = True,
    filter_setup_methods: bool = True,
    filter_memory_only: bool = False,
    hotspots: Sequence[Hotspot] | None = None,
    min_cpu_percent: float = 0.5,
) -> FilterReason | None:
    """Check whether a function should be filtered from analysis.

    Combines wrapper, setup-method, and memory-only filter criteria with
    individually toggleable flags. Memory-only filtering only runs when the
    caller opts in by passing ``hotspots`` and ``filter_memory_only=True``.

    Parameters
    ----------
    func
        FunctionContext to classify.
    file_path
        Path to the file containing the function.
    filter_wrappers
        Filter decorator/profiling wrapper functions when ``True`` (default).
    filter_setup_methods
        Filter ``__init__`` and similar setup methods when ``True`` (default).
    filter_memory_only
        Filter functions whose hotspots have only memory pressure when
        ``True``. Default ``False``; effective only when ``hotspots`` is
        provided.
    hotspots
        Hotspots associated with the function, used for memory-only filtering.
    min_cpu_percent
        Minimum total CPU percentage to be considered significant when
        ``filter_memory_only=True``.

    Returns
    -------
    FilterReason | None
        ``"wrapper"``, ``"setup_method"``, or ``"memory_only"`` when the
        function should be filtered, otherwise ``None``.
    """
    if filter_wrappers and _is_wrapper_function(func, file_path):
        return "wrapper"

    if filter_setup_methods and func.name in _SETUP_METHOD_NAMES:
        return "setup_method"

    if filter_memory_only and hotspots and sum(h.cpu_percent for h in hotspots) < min_cpu_percent:
        return "memory_only"

    return None
