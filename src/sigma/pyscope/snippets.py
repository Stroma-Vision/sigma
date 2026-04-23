"""Snippet formatting helpers for the backward slicer.

Pure display helpers — no AST analysis, no dataflow. Split out of
``slicer.py`` to separate formatting concerns from slicing logic.
The orchestrator ``extract_minimal_snippet`` in ``slicer.py`` composes
the two.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sigma.pyscope.models import _SliceResult


_FuncDef = ast.FunctionDef | ast.AsyncFunctionDef


_MAX_DECORATORS_SHOWN = 3
_MAX_EXTERNAL_INPUTS_SHOWN = 10


def _get_signature_lines(source_lines: list[str], func_node: _FuncDef) -> tuple[list[str], int]:
    """Get function signature including decorators.

    Returns
    -------
        Tuple of (display lines, last source line number covered by the
        signature).  The display lines may include synthetic markers (e.g.
        ``"# ... more decorators ..."``) that don't correspond to real source
        lines, so callers must use the returned line number — not
        ``len(display_lines)`` — to determine where the body starts.
    """
    result: list[str] = [
        source_lines[dec.lineno - 1].rstrip()
        for dec in func_node.decorator_list[:_MAX_DECORATORS_SHOWN]
        if hasattr(dec, "lineno") and dec.lineno <= len(source_lines)
    ]

    if len(func_node.decorator_list) > _MAX_DECORATORS_SHOWN:
        result.append("# ... more decorators ...")

    def_start = func_node.lineno
    last_source_line = def_start
    for i in range(last_source_line - 1, min(last_source_line + 5, len(source_lines))):
        result.append(source_lines[i].rstrip())
        last_source_line = i + 1  # 1-indexed
        if source_lines[i].rstrip().endswith(":"):
            break

    return result, last_source_line


def _get_indent(line: str) -> str:
    """Return the leading whitespace of a line."""
    return line[: len(line) - len(line.lstrip())]


def format_snippet(
    source_lines: list[str],
    slice_result: _SliceResult,
    func_node: _FuncDef,
    target_line: int,
    max_lines: int = 25,
    omission_threshold: int = 8,
) -> str:
    """Format snippet with importance-based content.

    Parameters
    ----------
        source_lines: Full file source lines.
        slice_result: Result from BackwardSlicer.
        func_node: AST node of function.
        target_line: Target line to highlight.
        max_lines: Maximum lines in output.
        omission_threshold: Only show omission markers if gap > this many lines.

    Returns
    -------
        Formatted code string with omission markers and annotations.
    """
    # Local import to avoid a circular dependency: ``slicer`` imports
    # ``format_snippet`` from this module.
    from sigma.pyscope.slicer import _end_line  # noqa: PLC0415

    all_needed = slice_result.needed_lines | slice_result.block_headers | slice_result.mutation_lines

    sig_lines, sig_end_line = _get_signature_lines(source_lines, func_node)
    output = list(sig_lines)
    sorted_lines = sorted(all_needed)

    func_end = _end_line(func_node)
    body_lines = [ln for ln in sorted_lines if sig_end_line < ln <= func_end]

    last_included = sig_end_line

    for line_no in body_lines:
        if len(output) >= max_lines - 2:
            output.append("    # ... (truncated for brevity)")
            break

        gap = line_no - last_included - 1
        if gap > omission_threshold:
            next_indent = _get_indent(source_lines[line_no - 1])
            output.append(f"{next_indent}# ... ({gap} lines omitted)")
        elif gap > 0:
            output.extend(
                source_lines[omitted_line - 1].rstrip()
                for omitted_line in range(last_included + 1, line_no)
                if omitted_line <= len(source_lines)
            )

        line_content = source_lines[line_no - 1].rstrip()
        if line_no == target_line:
            suffix = "  # <<< TARGET"
        elif line_no in slice_result.block_headers:
            suffix = "  # (control flow)"
        elif line_no in slice_result.mutation_lines:
            suffix = "  # (mutation)"
        else:
            suffix = ""
        output.append(f"{line_content}{suffix}")

        last_included = line_no

    if slice_result.external_inputs:
        inputs = ", ".join(sorted(slice_result.external_inputs)[:_MAX_EXTERNAL_INPUTS_SHOWN])
        if len(slice_result.external_inputs) > _MAX_EXTERNAL_INPUTS_SHOWN:
            inputs += f" ... (+{len(slice_result.external_inputs) - _MAX_EXTERNAL_INPUTS_SHOWN} more)"
        output.append(f"# Depends on: {inputs}")

    return "\n".join(output)
