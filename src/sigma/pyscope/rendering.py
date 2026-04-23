"""Source annotation rendering for ``AnnotatedSource``.

Pure formatting helpers — no I/O, no mutation. Operates on an
``AnnotatedSource`` and returns a rendered string. Split out of
``models.py`` to keep data models separate from display logic.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sigma.pyscope.models import AnnotatedSource, HotspotMetrics


def _annotate_line(metrics: MappingProxyType[int, HotspotMetrics], line: str, abs_line: int) -> str:
    """Append hotspot annotation to a source line if metrics exist for it."""
    if abs_line in metrics:
        return f"{line.rstrip()}  {metrics[abs_line].format_annotation()}"
    return line


def _find_signature_end(lines: list[str]) -> int:
    """Return the 0-based index of the first line after the function signature."""
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("@"):
            continue
        if stripped.startswith(("def ", "async def ")):
            if stripped.endswith(":"):
                return i + 1
            return next(
                (j + 1 for j in range(i + 1, len(lines)) if lines[j].strip().endswith(":")),
                i + 1,
            )
    return min(1, len(lines))


def _find_docstring_end(lines: list[str], start: int) -> int:
    """Return the 0-based index of the first line after the docstring."""
    if start >= len(lines):
        return start

    for i in range(start, min(start + 3, len(lines))):
        stripped = lines[i].strip()
        if not stripped:
            continue
        if stripped.startswith(('"""', "'''")):
            quote = stripped[:3]
            if stripped.endswith(quote) and len(stripped) >= 2 * len(quote):
                return i + 1
            return next(
                (j + 1 for j in range(i + 1, len(lines)) if lines[j].strip().endswith(quote)),
                i + 1,
            )
        if stripped.startswith(('"', "'")):
            return i + 1
        break

    return start


def _merge_windows(windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent (start, end) intervals."""
    if not windows:
        return []
    sorted_windows = sorted(windows)
    merged = [sorted_windows[0]]
    for start, end in sorted_windows[1:]:
        _, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (merged[-1][0], max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def get_annotated_source(source: AnnotatedSource, max_lines: int = 200, context_lines: int = 15) -> str:
    """Render function source with hotspot lines annotated inline.

    If the function exceeds *max_lines*, shows:
    1. Function signature and decorators
    2. Docstring (if present)
    3. Context windows around each hotspot (*context_lines* before/after)
    4. Omission markers between sections
    """
    lines = source.function.source_code.splitlines(keepends=False)
    func_start = source.function.range.start_line
    metrics = source.hotspot_metrics

    # Short function or no hotspots — annotate every line.
    if len(lines) <= max_lines or not metrics:
        return "\n".join(_annotate_line(metrics, line, func_start + i) for i, line in enumerate(lines))

    # Long function — show signature + docstring + windowed hotspots.
    total = len(lines)
    sig_end = _find_signature_end(lines)
    doc_end = _find_docstring_end(lines, sig_end)

    # Build context windows around each hotspot line.
    windows: list[tuple[int, int]] = []
    for abs_line in sorted(metrics):
        rel = abs_line - func_start
        if 0 <= rel < total:
            windows.append((max(0, rel - context_lines), min(total, rel + context_lines + 1)))
    merged = _merge_windows(windows)

    def annotate(i: int) -> str:
        return _annotate_line(metrics, lines[i], func_start + i)

    output = [annotate(i) for i in range(doc_end)]
    last_end = doc_end

    for ws, we in merged:
        if ws > last_end:
            output.append(f"        # ... ({ws - last_end} lines omitted) ...")
        output.extend(annotate(i) for i in range(ws, min(we, total)))
        last_end = we

    if last_end < total:
        output.append(f"        # ... ({total - last_end} lines omitted) ...")

    return "\n".join(output)
