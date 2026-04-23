"""LibCST-based AST visitor for code structure extraction."""

from __future__ import annotations

import ast
import dataclasses
from collections.abc import Collection
from typing import ClassVar, cast, override

import libcst as cst
from libcst.metadata import CodeRange as CstCodeRange
from libcst.metadata import PositionProvider
from libcst.metadata.base_provider import ProviderT

from sigma.pyscope.models import ClassContext, CodeRange, FunctionContext, _CallInfo, _CallType

# Sentinel module used by _node_to_code — avoids creating a throwaway
# cst.Module([]) on every call.
EMPTY_MODULE = cst.Module([])


def _get_full_name_for_node(node: cst.BaseExpression) -> str | None:
    """Get the full dotted name for a node (e.g., 'module.function').

    Iterative to avoid recursion limits on deeply chained attribute access.
    """
    # Unwrap Call wrappers (e.g. ``foo()().bar``).
    while isinstance(node, cst.Call):
        node = node.func

    # Collect attribute chain right-to-left, then join.
    parts: list[str] = []
    while isinstance(node, cst.Attribute):
        parts.append(node.attr.value)
        node = node.value
        # Unwrap intermediate calls (e.g. ``foo().bar.baz``).
        while isinstance(node, cst.Call):
            node = node.func

    if isinstance(node, cst.Name):
        parts.append(node.value)
        return ".".join(reversed(parts))

    return None


def _strip_quotes(raw: str) -> str:
    """Strip string literal quotes and prefixes."""
    prefixes = ("rb", "br", "fr", "rf", "r", "b", "u", "f")
    lower_raw = raw.lower()
    for prefix in prefixes:
        if lower_raw.startswith(prefix):
            raw = raw[len(prefix) :]
            break

    if raw.startswith(('"""', "'''")):
        return raw[3:-3].strip()
    return raw[1:-1].strip() if raw.startswith(('"', "'")) else raw


def _safe_literal_eval(raw: str) -> str:
    """Try ``ast.literal_eval``, fall back to simple quote stripping."""
    try:
        result = ast.literal_eval(raw)
        return result if isinstance(result, str) else str(result)
    except (ValueError, SyntaxError):
        return _strip_quotes(raw)


def _node_to_code(node: cst.CSTNode) -> str:
    """Convert a CST node back to source code."""
    return EMPTY_MODULE.code_for_node(node)


def _extract_docstring(body: cst.BaseSuite) -> str | None:
    """Extract docstring from function/class body if present."""
    if not isinstance(body, cst.IndentedBlock) or not body.body:
        return None

    first_stmt = body.body[0]
    if not isinstance(first_stmt, cst.SimpleStatementLine) or not first_stmt.body:
        return None

    expr_stmt = first_stmt.body[0]
    if not isinstance(expr_stmt, cst.Expr):
        return None

    expr = expr_stmt.value
    if isinstance(expr, cst.SimpleString):
        return _safe_literal_eval(expr.value)

    if isinstance(expr, cst.ConcatenatedString):
        parts: list[str] = []
        # ConcatenatedString is a binary tree — flatten it.
        stack: list[cst.BaseExpression] = [expr.right, expr.left]
        while stack:
            node = stack.pop()
            if isinstance(node, cst.ConcatenatedString):
                stack.extend((node.right, node.left))
            elif isinstance(node, cst.SimpleString):
                parts.append(_safe_literal_eval(node.value))
        return "".join(parts).strip() if parts else None

    return None


def _format_param(param: cst.Param, prefix: str = "") -> str:
    """Render a parameter, preserving annotation and default value.

    ``prefix`` is prepended verbatim (used for ``*``/``**`` markers
    on ``*args``/``**kwargs``). Defaults are rendered with
    ``_node_to_code`` and attached as ``=value``; libcst's
    ``cst.Param.default`` is a ``BaseExpression | None`` (not an
    ``Assign`` wrapper).
    """
    result = f"{prefix}{param.name.value}"
    if param.annotation:
        result += f": {_node_to_code(param.annotation.annotation).strip()}"
    if param.default is not None:
        # Keyword-only and regular params with annotations conventionally
        # use ``name: T = value`` (spaces); others use ``name=value``.
        default_src = _node_to_code(param.default).strip()
        sep = " = " if param.annotation else "="
        result += f"{sep}{default_src}"
    return result


def _render_parameters(params: cst.Parameters) -> tuple[str, ...]:
    """Render a function's parameter list preserving full signature shape.

    Captures: positional-only params + ``/`` marker, regular positional
    params, defaults, ``*args``, bare ``*`` marker (when keyword-only
    params exist without ``*args``), keyword-only params (including
    defaults), and ``**kwargs``.
    """
    rendered: list[str] = []

    # Positional-only parameters and their ``/`` separator.
    if params.posonly_params:
        rendered.extend(_format_param(p) for p in params.posonly_params)
        rendered.append("/")

    # Regular positional parameters.
    rendered.extend(_format_param(p) for p in params.params)

    # ``*args`` captures or bare ``*`` marker for keyword-only sections.
    if isinstance(params.star_arg, cst.Param):
        rendered.append(_format_param(params.star_arg, prefix="*"))
    elif isinstance(params.star_arg, cst.ParamStar):
        # Bare ``*`` with no ``*args`` name — introduces keyword-only params.
        rendered.append("*")
    elif params.kwonly_params and not isinstance(params.star_arg, cst.Param):
        # Defensive: if keyword-only params exist without an explicit
        # ParamStar node, still emit ``*`` so the signature is valid.
        rendered.append("*")

    rendered.extend(_format_param(p) for p in params.kwonly_params)

    if params.star_kwarg is not None:
        rendered.append(_format_param(params.star_kwarg, prefix="**"))

    return tuple(rendered)


class CodeStructureVisitor(cst.CSTVisitor):
    """LibCST visitor that extracts function definitions, class definitions, and call sites.

    Uses PositionProvider metadata for accurate line number tracking.
    """

    METADATA_DEPENDENCIES: ClassVar[Collection[ProviderT]] = (PositionProvider,)

    def __init__(self, source_code: str) -> None:
        super().__init__()
        self.source_lines: list[str] = source_code.splitlines(keepends=True)

        # Collected data. ``classes`` and ``_class_methods`` are keyed by the
        # class's qualified_name so nested or duplicate bare names don't
        # collide.
        self.functions: dict[str, FunctionContext] = {}
        self.classes: dict[str, ClassContext] = {}
        self.calls: list[_CallInfo] = []

        # Context tracking during traversal
        self._class_stack: list[str] = []
        self._function_stack: list[str] = []
        # Track methods per class (keyed by qualified class name) for
        # building ClassContext at the end.
        self._class_methods: dict[str, list[FunctionContext]] = {}

    def _position_range(self, node: cst.CSTNode) -> CstCodeRange:
        return cast(CstCodeRange, self.get_metadata(PositionProvider, node))

    def _get_qualified_name(self, name: str) -> str:
        """Build qualified name by appending ``name`` to the current class/function stacks."""
        return ".".join([*self._class_stack, *self._function_stack, name])

    def _get_current_scope(self) -> str | None:
        """Return the qualified name of the current enclosing function, or None."""
        if not self._function_stack:
            return None
        return ".".join([*self._class_stack, *self._function_stack])

    def _extract_source(self, start_line: int, end_line: int) -> str:
        """Extract source code for a line range (1-indexed, inclusive)."""
        return "".join(self.source_lines[start_line - 1 : end_line])

    @override
    def visit_ClassDef(self, node: cst.ClassDef) -> bool | None:
        """Visit a class definition and extract its context."""
        pos = self._position_range(node)
        class_name = node.name.value
        qualified_class_name = self._get_qualified_name(class_name)

        # Serialize every base expression. Simple names, attribute chains,
        # subscripted generics (``Generic[T]``), and calls
        # (``factory.Base()``) all round-trip through ``_node_to_code``.
        bases: list[str] = [_node_to_code(arg.value).strip() for arg in node.bases]

        docstring = _extract_docstring(node.body)

        self.classes[qualified_class_name] = ClassContext(
            name=class_name,
            qualified_name=qualified_class_name,
            source_code=self._extract_source(pos.start.line, pos.end.line),
            range=CodeRange(pos.start.line, pos.end.line),
            docstring=docstring,
            base_classes=tuple(bases),
            methods=(),  # Will be populated on leave
        )

        self._class_stack.append(class_name)
        self._class_methods[qualified_class_name] = []
        return True

    @override
    def leave_ClassDef(self, original_node: cst.ClassDef) -> None:
        """Leave a class definition, finalize methods list."""
        class_name = self._class_stack.pop()
        # Rebuild the qualified key the same way visit_ClassDef did: pop
        # first so the stack reflects the enclosing scope, then stitch
        # the class name back on.
        qualified_class_name = ".".join([*self._class_stack, *self._function_stack, class_name])
        if qualified_class_name in self.classes:
            methods = self._class_methods.pop(qualified_class_name, [])
            self.classes[qualified_class_name] = dataclasses.replace(
                self.classes[qualified_class_name], methods=tuple(methods)
            )

    @override
    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
        """Visit a function definition and extract its context."""
        pos = self._position_range(node)
        func_name = node.name.value
        qualified_name = self._get_qualified_name(func_name)

        # Extract decorators: full source (for display/filters on called
        # forms) plus the normalized dotted name (for filters matching
        # short names like ``"functools.wraps"``). An unnamed decorator
        # (rare; e.g. lambda) contributes ``""`` to ``decorator_names``
        # so the two tuples stay positionally aligned.
        decorator_sources: list[str] = []
        decorator_names: list[str] = []
        for dec in node.decorators:
            decorator_sources.append(_node_to_code(dec.decorator).strip())
            decorator_names.append(_get_full_name_for_node(dec.decorator) or "")

        parameters = _render_parameters(node.params)

        return_type = _node_to_code(node.returns.annotation) if node.returns else None
        docstring = _extract_docstring(node.body)

        # Build enclosing-class identifiers. ``class_name`` is the bare
        # name for display; ``class_qualified_name`` keys into
        # ``FileAnalysis.classes``.
        class_name = self._class_stack[-1] if self._class_stack else None
        class_qualified_name: str | None = None
        if self._class_stack:
            # Stack currently contains the enclosing classes; strip the
            # last one from the prefix since the function stack is
            # separately tracked.
            class_qualified_name = ".".join([*self._class_stack[:-1], *self._function_stack, self._class_stack[-1]])

        func_ctx = FunctionContext(
            name=func_name,
            qualified_name=qualified_name,
            source_code=self._extract_source(pos.start.line, pos.end.line),
            range=CodeRange(pos.start.line, pos.end.line),
            docstring=docstring,
            decorators=tuple(decorator_sources),
            decorator_names=tuple(decorator_names),
            parameters=parameters,
            return_type=return_type,
            is_method=bool(self._class_stack),
            class_name=class_name,
            class_qualified_name=class_qualified_name,
            is_async=node.asynchronous is not None,
        )

        self.functions[qualified_name] = func_ctx

        # Add to class methods tracking (keyed by qualified class name).
        if class_qualified_name and class_qualified_name in self._class_methods:
            self._class_methods[class_qualified_name].append(func_ctx)

        self._function_stack.append(func_name)
        return True

    @override
    def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
        """Leave a function definition."""
        _ = self._function_stack.pop()

    @override
    def visit_Call(self, node: cst.Call) -> None:
        """Record all function calls with their caller context and call type.

        ``callee_name`` carries the bare name used for matching against
        in-file functions (e.g. ``"array"`` for ``np.array(...)``).
        ``display_name`` carries the full dotted rendering used when
        reporting unresolved/external calls (e.g. ``"np.array"`` or
        ``"np.random.rand"``), so callers see the full receiver chain
        without losing it in matching.
        """
        pos = self._position_range(node)
        caller = self._get_current_scope()

        callee = None
        display: str | None = None
        call_type: _CallType = "simple"
        receiver = None

        if isinstance(node.func, cst.Name):
            callee = node.func.value
            display = callee
        elif isinstance(node.func, cst.Attribute):
            callee = node.func.attr.value
            call_type = "attribute"
            full_name = _get_full_name_for_node(node.func)

            if isinstance(node.func.value, cst.Name):
                receiver = node.func.value.value
                call_type = "self_method" if receiver == "self" else "method"
                # Full chain like "np.array" — preserves the receiver for display.
                display = full_name or f"{receiver}.{callee}"
            elif full_name:
                callee = full_name
                display = full_name
            else:
                display = callee
        else:
            callee = _get_full_name_for_node(node.func)
            display = callee

        if caller and callee:
            self.calls.append(
                _CallInfo(
                    caller_qualified_name=caller,
                    callee_name=callee,
                    line=pos.start.line,
                    call_type=call_type,
                    receiver=receiver,
                    display_name=display or callee,
                )
            )
