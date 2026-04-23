"""``jax-perf slice`` -- Backward dataflow slice from a target line."""

from __future__ import annotations

import re
from typing import Any

import typer

from sigma.jax_perf.display import enable_json_mode, output
from sigma.jax_perf.schema import CallSiteDict, SliceCmdResult, SliceLineDict, SliceSnippet

_LINE_SPEC_RE = re.compile(r"^(.+):(\d+)$")


def _format_slice_human(data: dict[str, Any]) -> str:
    """Human-readable slice output."""
    file_path = data.get("file", "?")
    target_line = data.get("target_line", "?")
    lines: list[str] = [
        f"  {file_path} -- backward slice from line {target_line}",
        "  " + "-" * 50,
    ]
    snippet = data.get("snippet", {})
    for sl in snippet.get("lines", []):
        line_num = sl.get("line", "?")
        text = sl.get("text", "").rstrip()
        lines.append(f"  {line_num:>4} | {text}")

    if deps := data.get("dependencies", []):
        lines.extend(("", f"  Depends on: {', '.join(deps)}"))

    if called_from := data.get("called_from", []):
        lines.extend(("", "  Called from:"))
        lines.extend(f"    {cf['caller']}  at {cf['file']}:{cf['line']}" for cf in called_from)

    return "\n".join(lines)


def _find_callers(file_path: str, line_num: int) -> list[CallSiteDict]:
    """Find call sites that invoke the function at *line_num*."""
    try:
        from sigma.pyscope.analyzer import FileAnalyzer  # noqa: PLC0415
    except ImportError:
        return []

    analyzer = FileAnalyzer()
    func_ctx = analyzer.find_function_at_line(file_path, line_num)
    if func_ctx is None:
        return []
    analysis = analyzer.analyze_file(file_path)
    if analysis is None:
        return []

    from sigma.pyscope import read_source_text  # noqa: PLC0415

    src_lines = read_source_text(file_path).splitlines()

    results: list[CallSiteDict] = []
    target_names = {func_ctx.name, func_ctx.qualified_name}
    for call in analysis.calls:
        if call.callee_name in target_names:
            text = src_lines[call.line - 1].strip() if call.line <= len(src_lines) else ""
            results.append(
                CallSiteDict(
                    file=file_path,
                    line=call.line,
                    caller=call.caller_qualified_name,
                    text=text,
                )
            )

    # Cross-module callers
    for xm_file, xm_call in analyzer.find_cross_module_callers(file_path, func_ctx):
        xm_lines = read_source_text(xm_file).splitlines()
        text = xm_lines[xm_call.line - 1].strip() if xm_call.line <= len(xm_lines) else ""
        results.append(
            CallSiteDict(
                file=xm_file,
                line=xm_call.line,
                caller=xm_call.caller_qualified_name,
                text=text,
            )
        )

    return results


def slice_cmd(
    target: str = typer.Argument(..., help="Target: file.py:line_number"),
    depth: int = typer.Option(10, "--depth", help="Maximum dependency depth"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Backward dataflow slice from a target line."""
    if json_output:
        enable_json_mode()
    m = _LINE_SPEC_RE.match(target)
    if m is None:
        typer.echo("Error: Target must be file.py:line_number", err=True)
        raise typer.Exit(1)

    file_path = m.group(1)
    line_num = int(m.group(2))

    from pathlib import Path  # noqa: PLC0415

    if not Path(file_path).exists():
        typer.echo(f"Error: File not found: {file_path}", err=True)
        raise typer.Exit(1)

    import ast  # noqa: PLC0415

    from sigma.pyscope import BackwardSlicer, extract_minimal_snippet, read_source_text  # noqa: PLC0415
    from sigma.pyscope.slicer import find_enclosing_function  # noqa: PLC0415

    result = extract_minimal_snippet(file_path, line_num, max_depth=depth)

    if result is None:
        typer.echo(f"Error: Could not extract slice from {file_path}:{line_num}", err=True)
        raise typer.Exit(1)

    # Run backward slicer to get external_inputs (dependencies)
    dependencies: list[str] = []
    try:
        source = read_source_text(file_path)
        tree = ast.parse(source)
        func_node = find_enclosing_function(tree, line_num)
        if func_node is not None:
            slicer = BackwardSlicer(func_node, line_num, max_depth=depth)
            slicer_result = slicer.compute_slice()
            dependencies = sorted(slicer_result.external_inputs)
    except (OSError, SyntaxError):
        pass

    # Build output: CodeSnippet has .code (str), .start_line, .end_line, .label
    # Note: extract_minimal_snippet() already appends "# <<< TARGET" to the target line
    # in the text, so we don't add a separate marker here.
    snippet_lines: list[SliceLineDict] = [
        SliceLineDict(
            line=result.start_line + i,
            text=text,
        )
        for i, text in enumerate(result.code.splitlines())
    ]

    # Find callers of the enclosing function via pyscope FileAnalyzer
    called_from = _find_callers(file_path, line_num)

    slice_result = SliceCmdResult(
        file=file_path,
        target_line=line_num,
        function=result.label,
        snippet=SliceSnippet(
            lines=tuple(snippet_lines),
            start_line=result.start_line,
            end_line=result.end_line,
        ),
        dependencies=tuple(dependencies),
        called_from=tuple(called_from),
        included_lines=tuple(range(result.start_line, result.end_line + 1)),
    )

    output(slice_result.to_dict(), json_output, _format_slice_human, command="slice")
