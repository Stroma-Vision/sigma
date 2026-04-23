"""``jax-perf inspect`` -- AST analysis: function, class, callers, callees."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import typer

from sigma.jax_perf.display import enable_json_mode, output
from sigma.jax_perf.schema import CalleeDict, CallerDict, InspectResult

if TYPE_CHECKING:
    from sigma.pyscope import ClassContext, FileAnalysis, FileAnalyzer, FunctionContext

_LINE_SPEC_RE = re.compile(r"^(.+):(\d+)$")
_QUAL_SPEC_RE = re.compile(r"^(.+?)::(.+)$")


def _format_fn_section(fn: dict[str, Any]) -> list[str]:
    """Format the function details section."""
    name = fn.get("qualified_name", fn.get("name", "?"))
    lines: list[str] = [
        f"  {name}  ({fn.get('file', '?')}:{fn.get('start_line', '?')}-{fn.get('end_line', '?')})",
        "  " + "-" * 50,
    ]
    if fn.get("class_name"):
        bases = ", ".join(fn.get("base_classes", []))
        lines.append(f"  Class:  {fn['class_name']}({bases})" if bases else f"  Class:  {fn['class_name']}")
    if fn.get("parameters"):
        lines.append(f"  Params: {', '.join(fn['parameters'])}")
    if fn.get("return_type"):
        lines.append(f"  Return: {fn['return_type']}")
    if fn.get("decorators"):
        lines.append(f"  Decorators: {', '.join(fn['decorators'])}")
    return lines


def _format_inspect_human(data: dict[str, Any]) -> str:
    """Human-readable inspect output."""
    lines: list[str] = []
    fn = data.get("function")

    if fn:
        lines.extend(_format_fn_section(fn))

    callers = data.get("callers", [])
    if callers:
        lines.extend(("", "  Callers:"))
        lines.extend(f"    {c.get('caller', '?'):<30} {c.get('file', '')}:{c.get('line', '?')}" for c in callers)

    callees = data.get("callees", [])
    if callees:
        lines.extend(("", "  Callees:"))
        for c in callees:
            loc = f"{c['file']}:{c['line']}" if c.get("file") else "(external)"
            lines.append(f"    {c.get('name', '?'):<30} {loc}")

    if imports := data.get("imports", []):
        lines.extend(("", "  Imports:"))
        lines.extend(f"    {imp}" for imp in imports)

    if note := data.get("search_note"):
        lines.extend(("", f"  Note: {note}"))

    if not fn and not callers and not callees:
        lines.append("  (no results)")

    return "\n".join(lines)


def _resolve_function(analysis: FileAnalysis, qualified_name: str) -> FunctionContext | None:
    """Find a function by qualified or simple name."""
    if qualified_name in analysis.functions:
        return analysis.functions[qualified_name]
    return next(
        (
            fn_ctx
            for fn_name, fn_ctx in analysis.functions.items()
            if fn_name.endswith(f".{qualified_name}") or fn_name == qualified_name
        ),
        None,
    )


def _parse_target(
    target: str,
    analyzer: FileAnalyzer,
) -> tuple[str, FileAnalysis, FunctionContext]:
    """Parse a target spec and return ``(file_path, analysis, func_ctx)``."""
    qual_match = _QUAL_SPEC_RE.match(target)
    line_match = _LINE_SPEC_RE.match(target)

    if qual_match:
        file_path = qual_match.group(1)
        qualified_name = qual_match.group(2)
        analysis = analyzer.analyze_file(file_path)
        if analysis is None:
            typer.echo(f"Error: Could not analyze file: {file_path}", err=True)
            raise typer.Exit(1)
        func_ctx = _resolve_function(analysis, qualified_name)
        if func_ctx is None:
            typer.echo(f"Error: Function {qualified_name!r} not found in {file_path}", err=True)
            raise typer.Exit(1)
        return file_path, analysis, func_ctx

    if line_match:
        file_path = line_match.group(1)
        line_num = int(line_match.group(2))
        analysis = analyzer.analyze_file(file_path)
        if analysis is None:
            typer.echo(f"Error: Could not analyze file: {file_path}", err=True)
            raise typer.Exit(1)
        for fn_ctx in analysis.functions.values():
            if fn_ctx.range.contains(line_num):
                return file_path, analysis, fn_ctx
        typer.echo(f"Error: No function found at line {line_num} in {file_path}", err=True)
        raise typer.Exit(1)

    typer.echo("Error: Target must be file.py::QualifiedName or file.py:line_number", err=True)
    raise typer.Exit(1)


def _resolve_base_classes(analysis: FileAnalysis, func_ctx: FunctionContext) -> tuple[str, ...]:
    """Return the enclosing class's base classes, or ``()`` if none."""
    if not func_ctx.class_name:
        return ()
    # ``analysis.classes`` is keyed by qualified name; fall back to a bare-name
    # scan for legacy FunctionContexts without ``class_qualified_name``.
    cls_ctx: ClassContext | None = None
    if func_ctx.class_qualified_name:
        cls_ctx = analysis.classes.get(func_ctx.class_qualified_name)
    if cls_ctx is None:
        cls_ctx = next((c for c in analysis.classes.values() if c.name == func_ctx.class_name), None)
    return cls_ctx.base_classes if cls_ctx is not None else ()


def inspect(
    target: str = typer.Argument(..., help="Target: file.py::QualifiedName or file.py:line"),
    callers: bool = typer.Option(False, "--callers", help="Show callers"),
    callees: bool = typer.Option(False, "--callees", help="Show callees"),
    show_class: bool = typer.Option(False, "--class", help="Show class context"),
    imports: bool = typer.Option(False, "--imports", help="Show imports"),
    all_info: bool = typer.Option(False, "--all", help="Show all info"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """AST analysis: function context, class, callers, callees."""
    if json_output:
        enable_json_mode()
    from sigma.pyscope import FileAnalyzer  # noqa: PLC0415

    analyzer = FileAnalyzer()

    if all_info:
        callers = callees = show_class = imports = True

    file_path, analysis, func_ctx = _parse_target(target, analyzer)
    fn_data = func_ctx.to_dict(
        file=file_path,
        base_classes=_resolve_base_classes(analysis, func_ctx) if show_class else (),
    )

    caller_results: list[CallerDict] | None = None
    callee_results: list[CalleeDict] | None = None

    if callers:
        caller_results = [
            CallerDict(caller=call.caller_qualified_name, file=file_path, line=call.line)
            for call in analysis.calls
            if call.callee_name in {func_ctx.name, func_ctx.qualified_name}
        ]
        # Cross-module callers
        for xm_file, xm_call in analyzer.find_cross_module_callers(file_path, func_ctx):
            caller_results.append(
                CallerDict(
                    caller=xm_call.caller_qualified_name,
                    file=xm_file,
                    line=xm_call.line,
                )
            )

    if callees:
        callee_results = []
        for call in analysis.calls:
            if call.caller_qualified_name == func_ctx.qualified_name:
                callee_fn = analysis.functions.get(call.callee_name)
                callee_results.append(
                    CalleeDict(
                        name=call.callee_name,
                        file=file_path if callee_fn else None,
                        line=callee_fn.range.start_line if callee_fn else call.line,
                    )
                )

    import_results = list(analysis.imports) if imports else None

    search_note: str | None = None
    if callers and caller_results is not None and not caller_results:
        search_note = "No callers found (searched same file and cross-module imports)"

    inspect_result = InspectResult(
        file=file_path,
        function=fn_data,
        callers=tuple(caller_results) if caller_results is not None else None,
        callees=tuple(callee_results) if callee_results is not None else None,
        imports=tuple(import_results) if import_results is not None else None,
        search_note=search_note,
    )

    output(inspect_result.to_dict(), json_output, _format_inspect_human, command="inspect")
