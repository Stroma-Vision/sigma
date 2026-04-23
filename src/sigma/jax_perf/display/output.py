"""Unified output formatting -- the ``--json`` switch.

Every command produces a ``dict`` of structured data. If ``--json`` is set,
print it as JSON to stdout. Otherwise, call a human formatter and print the
result.
"""

from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Callable
from typing import Any

JSON_SCHEMA_VERSION = 2

_real_stdout: Any = None
_original_showwarning: Any = None


def _stderr_showwarning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: Any = None,
    line: str | None = None,
) -> None:
    """Forward warnings to stderr regardless of the *file* argument.

    The default ``warnings.showwarning`` writes to *file* (which defaults to
    ``sys.stderr``), but some libraries explicitly pass ``sys.stdout``.  By
    ignoring the *file* parameter and always writing to ``sys.stderr`` we
    guarantee stdout stays clean for JSON output.
    """
    if _original_showwarning is not None:
        _original_showwarning(message, category, filename, lineno, file=sys.stderr, line=line)
    else:
        # Fallback: write a formatted warning directly to stderr
        print(
            warnings.formatwarning(message, category, filename, lineno, line),
            file=sys.stderr,
            end="",
        )


def enable_json_mode() -> None:
    """Redirect stdout and warnings to stderr so JSON output stays clean.

    Call at the start of a command body when ``--json`` is active.
    ``output()`` will print the final JSON to the original stdout.

    Two layers of protection:

    1. ``sys.stdout`` is swapped to ``sys.stderr`` so any ``print()`` calls
       (including from JAX, equinox, or other libraries) go to stderr.
    2. ``warnings.showwarning`` is replaced with a handler that forces
       warnings to ``sys.stderr`` even if a caller explicitly passes
       ``file=sys.stdout``.
    """
    global _real_stdout, _original_showwarning  # noqa: PLW0603
    _real_stdout = sys.stdout
    sys.stdout = sys.stderr

    # Redirect warnings.showwarning to always target stderr
    _original_showwarning = warnings.showwarning
    warnings.showwarning = _stderr_showwarning  # type: ignore[assignment]


def output(
    data: Any,
    json_mode: bool,
    human_formatter: Callable[[Any], str],
    *,
    command: str | None = None,
) -> None:
    """Print JSON if *json_mode*, otherwise call *human_formatter* and print."""
    global _real_stdout, _original_showwarning  # noqa: PLW0603
    if json_mode:
        if command is not None:
            data["command"] = command
        data["schema_version"] = JSON_SCHEMA_VERSION
    if json_mode and _real_stdout is not None:
        print(json.dumps(data, indent=2, default=str), file=_real_stdout)
        sys.stdout = _real_stdout
        _real_stdout = None
        # Restore original warnings.showwarning
        if _original_showwarning is not None:
            warnings.showwarning = _original_showwarning  # type: ignore[assignment]
            _original_showwarning = None
    elif json_mode:
        print(json.dumps(data, indent=2, default=str))
    else:
        print(human_formatter(data))


def print_table(
    rows: list[dict[str, Any]],
    columns: list[str],
    *,
    headers: list[str] | None = None,
    align: dict[str, str] | None = None,
    max_col_width: int = 60,
) -> str:
    """Format a simple table for terminal output.

    Args:
        rows: List of row dicts.
        columns: Column keys to display.
        headers: Display headers (defaults to column keys).
        align: Per-column alignment (``"<"`` left, ``">"`` right, ``"^"`` center).
        max_col_width: Maximum column width before truncation.

    Returns
    -------
        Formatted table string.
    """
    if not rows:
        return "(no data)"

    hdrs = headers or columns
    align = align or {}

    # Compute column widths
    widths: dict[str, int] = {}
    for i, col in enumerate(columns):
        vals = [str(row.get(col, "")) for row in rows]
        widths[col] = min(max(len(hdrs[i]), *(len(v) for v in vals)), max_col_width)

    # Header line
    parts: list[str] = []
    hdr_parts = []
    sep_parts = []
    for i, col in enumerate(columns):
        w = widths[col]
        a = align.get(col, "<")
        hdr_parts.append(f"{hdrs[i]:{a}{w}}")
        sep_parts.append("-" * w)
    parts.extend(("  ".join(hdr_parts), "  ".join(sep_parts)))

    # Data rows
    for row in rows:
        row_parts = []
        for col in columns:
            w = widths[col]
            a = align.get(col, "<")
            val = str(row.get(col, ""))
            if len(val) > max_col_width:
                val = f"{val[: max_col_width - 3]}..."
            row_parts.append(f"{val:{a}{w}}")
        parts.append("  ".join(row_parts))

    return "\n".join(parts)
