"""Cross-computation repetition detection and source explanation for jax-perf focus."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from sigma.hlo_analysis import SourceLocationMap
from sigma.jax_perf.commands.focus._helpers import get_source_loc
from sigma.jax_perf.schema import FocusRepetition, RepetitionExplanation, RepetitionInstanceDict
from sigma.pyscope.filters import should_filter_function
from sigma.pyscope.models import FunctionContext

if TYPE_CHECKING:
    from sigma.hlo_grammar import HloComp, HloInstr, HloMod
    from sigma.pyscope import FileAnalyzer

_MAX_REP_LINES_SHOWN = 5


def _comp_type(comp: HloComp, module: HloMod) -> str:
    """Classify a computation as entry, fusion, while-body, etc."""
    if comp.is_entry:
        return "entry"
    for c in module.computations:
        for inst in c.instructions:
            for ref_name in inst.computation_refs.values():
                if ref_name == comp.name:
                    opcode = str(inst.opcode)
                    if opcode == "fusion":
                        return "fusion"
                    if opcode == "while":
                        return "while-body"
                    return "conditional" if opcode == "conditional" else opcode
    return "unknown"


def detect_repetition(
    module: HloMod,
    target_names: set[str],
    locations: SourceLocationMap,
) -> list[FocusRepetition]:
    """Find instructions with same (opcode, shape.dims) that repeat.

    Scans all computations, not just the entry computation.
    """
    groups: dict[tuple[str, tuple[int, ...]], list[tuple[HloInstr, str]]] = defaultdict(list)
    comp_type_cache: dict[str, str] = {}

    for comp in module.computations:
        if comp.name not in comp_type_cache:
            comp_type_cache[comp.name] = _comp_type(comp, module)
        ct = comp_type_cache[comp.name]
        for inst in comp.instructions:
            dims = tuple(d for d in inst.shape.dims if isinstance(d, int))
            groups[str(inst.opcode), dims].append((inst, ct))

    result: list[FocusRepetition] = []
    for (opcode, dims), entries in groups.items():
        if len(entries) <= 1:
            continue
        if all(inst.name not in target_names for inst, _ct in entries):
            continue

        instances: list[RepetitionInstanceDict] = []
        for inst, ct in entries:
            src_file, src_line = get_source_loc(inst.name, locations, inst)
            instances.append({
                "name": inst.name,
                "source_line": src_line,
                "source_file": src_file,
                "computation_type": ct,
            })

        result.append(
            FocusRepetition(
                opcode=opcode,
                shape_dims=dims,
                count=len(entries),
                instances=tuple(instances),
            )
        )

    result.sort(key=lambda r: r.count, reverse=True)
    return result


def _rep_pattern(rep: FocusRepetition) -> str:
    """Build a human-readable pattern string like ``dot [128,128]``."""
    dims_str = f"[{','.join(str(d) for d in rep.shape_dims)}]" if rep.shape_dims else ""
    return f"{rep.opcode} {dims_str}" if dims_str else rep.opcode


def _collect_source_locs(rep: FocusRepetition) -> list[tuple[str, int]]:
    """Collect ``(file, line)`` pairs from repetition instances."""
    locs: list[tuple[str, int]] = []
    for inst in rep.instances:
        sf = inst.get("source_file")
        sl = inst.get("source_line")
        if sf and sl is not None:
            locs.append((sf, sl))
    return locs


def _find_enclosing_and_caller(
    analyzer: FileAnalyzer,
    src_file: str,
    src_line: int,
) -> tuple[str | None, str | None]:
    """Return ``(enclosing_function_name, caller_info_str)``.

    Pyscope converts parse/read failures into ``None`` results already
    (``find_function_at_line`` returns ``None``, ``find_callers`` returns
    ``[]``), so there is no broad exception guard here -- any raised
    exception is a programming error and should propagate.
    """
    func = analyzer.find_function_at_line(src_file, src_line)
    if func is None:
        return None, None
    callers = analyzer.find_callers(src_file, func)
    caller_str = callers[0].qualified_name if callers else None
    return func.qualified_name, caller_str


def _explain_same_line(
    rep: FocusRepetition,
    pattern: str,
    loc: tuple[str, int],
    analyzer: FileAnalyzer,
) -> RepetitionExplanation:
    """All repeated instructions map to the same source line."""
    src_file, src_line = loc
    origin = f"{src_file}:{src_line}"
    func_name, caller_info = _find_enclosing_and_caller(analyzer, src_file, src_line)
    msg = (
        f"{rep.count}x {pattern} from `{func_name}` at {origin}" if func_name else f"{rep.count}x {pattern} at {origin}"
    )
    if caller_info:
        msg += f", called from `{caller_info}` (likely XLA loop unrolling)"
    else:
        msg += " (likely XLA loop unrolling)"
    return RepetitionExplanation(
        pattern=pattern,
        count=rep.count,
        source_origin=origin,
        enclosing_function=func_name,
        likely_cause="loop_unroll",
        explanation=msg,
    )


def _find_enclosing_function(
    analyzer: FileAnalyzer,
    src_file: str,
    src_line: int,
) -> str | None:
    """Return the name of the function enclosing *src_line*, or ``None``.

    ``find_function_at_line`` returns ``None`` on parse/read failure, so no
    broad exception guard is needed here.
    """
    func = analyzer.find_function_at_line(src_file, src_line)
    return func.qualified_name if func else None


def _explain_different_lines(
    rep: FocusRepetition,
    pattern: str,
    unique_locations: set[tuple[str, int]],
    unique_files: set[str],
    analyzer: FileAnalyzer,
) -> RepetitionExplanation:
    """Repeated instructions from different lines in the same file."""
    src_file = next(iter(unique_files))
    lines_sorted = sorted({line for _f, line in unique_locations})
    origin = f"{src_file}:{lines_sorted[0]}"
    func_name = _find_enclosing_function(analyzer, src_file, lines_sorted[0])
    shown = ", ".join(str(n) for n in lines_sorted[:_MAX_REP_LINES_SHOWN])
    trail = " ..." if len(lines_sorted) > _MAX_REP_LINES_SHOWN else ""
    msg = f"{rep.count}x {pattern} across lines {shown}{trail} in {src_file}"
    if func_name:
        msg += f" (function `{func_name}`)"
    return RepetitionExplanation(
        pattern=pattern,
        count=rep.count,
        source_origin=origin,
        enclosing_function=func_name,
        likely_cause="repeated_layer",
        explanation=msg,
    )


def _pick_repetition_anchor(src_locs: list[tuple[str, int]]) -> tuple[str, int] | None:
    """Pick the ``(file, line)`` anchor shared by the filter and explain paths.

    Contract: ``src_locs`` is already non-empty (callers check). Returns:
    - First location when there is a single unique location or multiple files.
    - ``None`` for the single-file-multiple-lines case, which uses different
      per-line semantics (``_explain_different_lines`` walks every line; the
      filter picks min line). Callers handle ``None`` with that logic.
    """
    unique_locations = set(src_locs)
    unique_files = {f for f, _line in unique_locations}

    has_single_location = len(unique_locations) == 1
    has_multiple_files = len(unique_files) > 1
    return src_locs[0] if has_single_location or has_multiple_files else None


def _explain_single_rep(
    rep: FocusRepetition,
    analyzer: FileAnalyzer,
) -> RepetitionExplanation:
    """Build explanation for one repetition group."""
    pattern = _rep_pattern(rep)
    src_locs = _collect_source_locs(rep)

    if not src_locs:
        return RepetitionExplanation(
            pattern=pattern,
            count=rep.count,
            likely_cause="unknown",
            explanation=f"{rep.count}x {pattern} -- source locations unavailable",
        )

    unique_locations = set(src_locs)
    unique_files = {f for f, _line in unique_locations}

    if len(unique_locations) == 1:
        return _explain_same_line(rep, pattern, src_locs[0], analyzer)

    if len(unique_files) == 1:
        return _explain_different_lines(rep, pattern, unique_locations, unique_files, analyzer)

    # Multiple files — unusual; use the shared anchor helper.
    # src_locs is non-empty (we returned early above) and unique_files > 1,
    # so _pick_repetition_anchor is guaranteed to return src_locs[0].
    anchor = src_locs[0]
    origin = f"{anchor[0]}:{anchor[1]}"
    return RepetitionExplanation(
        pattern=pattern,
        count=rep.count,
        source_origin=origin,
        likely_cause="unknown",
        explanation=f"{rep.count}x {pattern} from multiple source files",
    )


def _resolve_enclosing(
    analyzer: FileAnalyzer,
    rep: FocusRepetition,
) -> tuple[FunctionContext | None, str | None]:
    """Return ``(func, src_file)`` for the rep's enclosing function, or ``(None, None)``.

    Picks the same anchor location that ``_explain_single_rep`` uses so the
    filter decision matches the function that would be reported. The
    single-file, multi-line case falls back to the earliest line in that
    file (to match ``_explain_different_lines``).
    """
    src_locs = _collect_source_locs(rep)
    if not src_locs:
        return None, None

    anchor = _pick_repetition_anchor(src_locs)
    if anchor is not None:
        src_file, src_line = anchor
    else:
        # Single-file, multiple-lines: fall back to min line in that file.
        unique_files = {f for f, _line in src_locs}
        src_file = next(iter(unique_files))
        src_line = min(line for _f, line in src_locs)

    # ``find_function_at_line`` returns ``None`` on parse/read failure, so no
    # broad exception guard is needed.
    return analyzer.find_function_at_line(src_file, src_line), src_file


def explain_repetitions(
    repetitions: list[FocusRepetition],
    locations: SourceLocationMap,
    *,
    filter_wrappers: bool = True,
) -> list[RepetitionExplanation]:
    """Build source-linked explanations for each repetition group.

    For each group of repeated instructions, collects source locations and
    uses pyscope (when available) to identify the enclosing function and
    likely cause (loop unrolling, repeated layers, or unknown).

    Parameters
    ----------
    repetitions
        Detected repetition groups, in display order.
    locations
        Source-location map for the module (passed through for callers).
    filter_wrappers
        When ``True`` (default), explanations whose enclosing function is a
        decorator/profiling wrapper are dropped. ``__init__`` and similar
        setup methods are always filtered regardless of this flag, matching
        the ``jax-perf profile`` defaults. Memory-only filtering does not
        apply here because no hotspots are available.
    """
    if not repetitions:
        return []

    from sigma.pyscope import FileAnalyzer  # noqa: PLC0415

    analyzer = FileAnalyzer()
    explanations: list[RepetitionExplanation] = []
    for rep in repetitions:
        func, src_file = _resolve_enclosing(analyzer, rep)
        if func is not None and src_file is not None:
            reason = should_filter_function(
                func,
                src_file,
                filter_wrappers=filter_wrappers,
                filter_setup_methods=True,
                filter_memory_only=False,
            )
            if reason is not None:
                continue
        explanations.append(_explain_single_rep(rep, analyzer))
    return explanations
