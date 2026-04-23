"""Backward dataflow slicer for minimal code extraction.

Extracts only the statements that contribute to a target expression,
producing minimal code snippets. Features:
- Nearest-definition-before-target (handles reassignments)
- Multi-line statement handling via end_lineno
- Multiple definition forms (Assign, AugAssign, For, With, NamedExpr, etc.)
- Control-flow header inclusion for coherence
- Mutation tracking (append, extend, etc.)
"""

from __future__ import annotations

import ast
import builtins
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator

from sigma.pyscope.models import CodeSnippet, _SliceResult, _VarDefinition, _VarKind
from sigma.pyscope.snippets import format_snippet
from sigma.pyscope.source import read_source_text_if_exists

_FuncDef = ast.FunctionDef | ast.AsyncFunctionDef


def _end_line(node: ast.expr | ast.stmt | _FuncDef) -> int:
    """Return ``end_lineno`` (guaranteed non-``None`` on parsed nodes since Python 3.8)."""
    end = node.end_lineno
    if end is None:
        raise ValueError(f"node {type(node).__name__} at line {node.lineno} has no end_lineno")
    return end


_MUTATION_METHODS = frozenset({
    "append",
    "extend",
    "insert",
    "pop",
    "remove",
    "add",
    "discard",
    "update",
    "clear",
    "setdefault",
    "__setitem__",
})


def _walk_scope(node: ast.AST) -> Iterator[ast.AST]:
    """Like ``ast.walk`` but does NOT descend into nested function/class bodies.

    This keeps variable collection and name extraction scoped to a single
    function, preventing leakage from nested definitions.
    """
    queue: deque[ast.AST] = deque([node])
    while queue:
        current = queue.popleft()
        yield current
        for child in ast.iter_child_nodes(current):
            # Skip bodies of nested functions and classes — they are separate scopes.
            if isinstance(child, _FuncDef | ast.ClassDef) and child is not node:
                continue
            queue.append(child)


class BackwardSlicer:
    """AST-based backward slicer that extracts lines contributing to a target.

    Given a function and target line, computes the minimal set of lines
    needed to understand how the target expression is computed.
    """

    def __init__(self, func_node: _FuncDef, target_line: int, *, max_depth: int | None = None) -> None:
        """Initialize the slicer.

        Parameters
        ----------
            func_node: AST node of the function to slice.
            target_line: Line number of the target expression (1-indexed).
            max_depth: Maximum dependency traversal depth.  ``None`` means
                unlimited (follow all transitive dependencies).  ``1`` includes
                only direct dependencies of the target line, ``2`` includes
                dependencies of dependencies, etc.
        """
        self.func_node: _FuncDef = func_node
        self.target_line: int = target_line
        self.max_depth: int | None = max_depth

        # var_name -> list of _VarDefinition (sorted by line)
        self.var_definitions: dict[str, list[_VarDefinition]] = defaultdict(list)

        # line -> enclosing block header line (if/for/while/try)
        self.line_to_block: dict[int, int] = {}

        # Function parameters (no in-function definition)
        self.params: set[str] = set()

        # Mutation calls: (var_name, line)
        self.mutations: list[tuple[str, int]] = []

        # line -> smallest enclosing statement (built once in _build_stmt_index)
        self._stmt_index: dict[int, ast.stmt] = {}

    def _build_stmt_index(self) -> None:
        """Pre-build a mapping from line number to smallest enclosing statement."""
        for node in _walk_scope(self.func_node):
            if not isinstance(node, ast.stmt):
                continue
            start = node.lineno
            end = _end_line(node)
            span = end - start
            for line_no in range(start, end + 1):
                prev = self._stmt_index.get(line_no)
                if prev is None or span < _end_line(prev) - prev.lineno:
                    self._stmt_index[line_no] = node

    def _collect_params(self) -> None:
        """Collect function parameter names into ``self.params``."""
        args = self.func_node.args
        for arg_list in (args.args, args.posonlyargs, args.kwonlyargs):
            for arg in arg_list:
                self.params.add(arg.arg)
        if args.vararg:
            self.params.add(args.vararg.arg)
        if args.kwarg:
            self.params.add(args.kwarg.arg)

    def _extract_assigned_names(self, target: ast.AST) -> list[str]:
        """Extract variable names from assignment target (handles tuples)."""
        match target:
            case ast.Name(id=name):
                return [name]
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                return [n for elt in elts for n in self._extract_assigned_names(elt)]
            case _:
                return []

    def _record_def(self, names: list[str], lineno: int, kind: _VarKind, block_line: int | None) -> None:
        """Append a :class:`_VarDefinition` for each name."""
        for name in names:
            self.var_definitions[name].append(_VarDefinition(lineno, kind, block_line))

    def _collect_definition_for_node(self, node: ast.AST, block_line: int | None) -> None:
        """Collect variable definitions from a single AST node."""
        match node:
            case ast.Assign(targets=targets, lineno=ln):
                for target in targets:
                    self._record_def(self._extract_assigned_names(target), ln, "assign", block_line)
            case ast.AnnAssign(target=target, lineno=ln) if target:
                self._record_def(self._extract_assigned_names(target), ln, "annassign", block_line)
            case ast.AugAssign(target=target, lineno=ln):
                self._record_def(self._extract_assigned_names(target), ln, "augassign", block_line)
            case ast.For(target=target, lineno=ln):
                self._record_def(self._extract_assigned_names(target), ln, "for", ln)
            case ast.With(items=items, lineno=ln):
                for item in items:
                    if item.optional_vars:
                        self._record_def(self._extract_assigned_names(item.optional_vars), ln, "with", ln)
            case ast.NamedExpr(target=ast.Name(id=name), lineno=ln):
                self._record_def([name], ln, "walrus", block_line)
            case ast.ExceptHandler(name=name, lineno=ln) if name:
                self._record_def([name], ln, "except", ln)

    def _collect_definitions(self) -> None:
        """Collect all variable definitions with their context."""
        for node in _walk_scope(self.func_node):
            block_line = self.line_to_block.get(getattr(node, "lineno", 0))
            self._collect_definition_for_node(node, block_line)

        for var in self.var_definitions:
            self.var_definitions[var].sort(key=lambda d: d.line)

    def _collect_block_structure(self) -> None:
        """Map lines to their enclosing block headers.

        Uses an iterative stack instead of recursion, and respects scope
        boundaries (does not descend into nested functions/classes).
        ``line_to_block[line]`` records the line number of the immediate
        enclosing control-flow header. ``setdefault`` preserves the first
        (outermost statement-level) assignment so child expressions at
        the same line don't overwrite it -- without this guarantee,
        walking outward via the map terminates prematurely on
        self-references such as ``line_to_block[2] = 2``.
        """
        block_types = (ast.If, ast.For, ast.While, ast.Try, ast.With)
        stack: list[tuple[ast.AST, int | None]] = [(self.func_node, None)]

        while stack:
            node, current_header = stack.pop()

            if hasattr(node, "lineno") and current_header:
                self.line_to_block.setdefault(node.lineno, current_header)  # pyright: ignore[reportAttributeAccessIssue]

            new_header = node.lineno if isinstance(node, block_types) else current_header

            for child in ast.iter_child_nodes(node):
                if isinstance(child, _FuncDef | ast.ClassDef) and child is not self.func_node:
                    continue
                stack.append((child, new_header))

    def _collect_mutations(self) -> None:
        """Find method calls that mutate containers."""
        for node in _walk_scope(self.func_node):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _MUTATION_METHODS
                and isinstance(node.func.value, ast.Name)
            ):
                self.mutations.append((node.func.value.id, node.lineno))

    def _nearest_def_before(self, var: str, pivot: int) -> _VarDefinition | None:
        """Find the nearest definition of var before pivot line."""
        defs = self.var_definitions.get(var, [])
        if not defs:
            return None
        # defs are sorted by line — use bisect to find the insertion point
        # for pivot, then take the entry just before it.
        idx = bisect_right(defs, pivot, key=lambda d: d.line)
        return defs[idx - 1] if idx > 0 else None

    def _find_statement_containing(self, line: int) -> ast.stmt | None:
        """Find smallest statement containing line (handles multi-line)."""
        return self._stmt_index.get(line)

    @staticmethod
    def _extract_used_names(node: ast.AST) -> set[str]:
        """Extract variable names loaded (not stored) in node."""
        names: set[str] = {
            child.id for child in _walk_scope(node) if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        }
        return names

    def _find_relevant_mutations(self, needed_vars: set[str], needed_lines: set[int]) -> set[int]:
        """Find mutation lines on needed vars between earliest def and target."""
        if not needed_lines:
            return set()
        earliest = min(needed_lines)
        return {line for var, line in self.mutations if var in needed_vars and earliest <= line <= self.target_line}

    @staticmethod
    def _add_stmt_lines(stmt: ast.stmt, needed_lines: set[int]) -> None:
        """Add all lines of a statement to the needed set."""
        needed_lines.update(range(stmt.lineno, _end_line(stmt) + 1))

    def _enclosing_headers(self, line: int) -> Iterable[int]:
        """Yield every control-flow header line enclosing ``line``.

        Walks up ``self.line_to_block`` until no further parent block is
        recorded. Handles nested blocks (e.g. ``for`` inside ``if`` inside
        ``with``) so adding a deeply nested statement also pulls in the
        outer headers. No-op when ``line`` has no recorded enclosing
        block (e.g. the line is itself a block header or a top-level
        statement of the function body).
        """
        current = self.line_to_block.get(line)
        seen = set[int]()
        while current is not None and current not in seen:
            yield current
            seen.add(current)
            current = self.line_to_block.get(current)

    def compute_slice(self) -> _SliceResult:
        """Compute the backward slice from target_line.

        Returns
        -------
            _SliceResult with needed lines, block headers, external inputs, mutations.
        """
        self._collect_params()
        self._build_stmt_index()
        self._collect_block_structure()
        self._collect_definitions()
        self._collect_mutations()

        target_stmt = self._find_statement_containing(self.target_line)
        if not target_stmt:
            return _SliceResult(frozenset(), frozenset(), frozenset(), frozenset())

        needed_lines = set[int]()
        block_headers = set[int]()
        external_inputs = set[str]()

        self._add_stmt_lines(target_stmt, needed_lines)
        # Ensure the target's own enclosing headers are emitted even when
        # no variable dependency triggers them (e.g. target inside an
        # ``if`` block with no needed definitions).
        block_headers.update(self._enclosing_headers(target_stmt.lineno))

        # Queue: (var_name, use_line, depth) — look up each var's def before where it was used
        queue: list[tuple[str, int, int]] = [(v, target_stmt.lineno, 1) for v in self._extract_used_names(target_stmt)]
        processed: set[tuple[str, int]] = set()

        while queue:
            var, use_line, depth = queue.pop()
            if (var, use_line) in processed:
                continue
            processed.add((var, use_line))

            def_info = self._nearest_def_before(var, use_line)

            if def_info is None:
                if var in self.params:
                    external_inputs.add(f"{var} (param)")

                elif not hasattr(builtins, var):
                    external_inputs.add(var)
                continue

            if def_stmt := self._find_statement_containing(def_info.line):
                self._add_stmt_lines(def_stmt, needed_lines)

                # Attach every enclosing control-flow header, not just the
                # immediate one, so a def inside ``for`` inside ``if`` drags
                # both headers in.
                block_headers.update(self._enclosing_headers(def_stmt.lineno))

                # Only follow further dependencies if within depth limit
                if self.max_depth is None or depth < self.max_depth:
                    queue.extend((nv, def_stmt.lineno, depth + 1) for nv in self._extract_used_names(def_stmt))

        all_vars = {var for var, _ in processed}
        mutation_lines = self._find_relevant_mutations(all_vars, needed_lines)

        return _SliceResult(
            frozenset(needed_lines), frozenset(block_headers), frozenset(external_inputs), frozenset(mutation_lines)
        )


def find_enclosing_function(tree: ast.AST, line: int) -> _FuncDef | None:
    """Find the smallest function containing a line."""
    best: _FuncDef | None = None
    best_span: int = -1

    for node in ast.walk(tree):
        if isinstance(node, _FuncDef):
            start = node.lineno
            end = _end_line(node)
            if start <= line <= end:
                span = end - start
                if best_span < 0 or span < best_span:
                    best = node
                    best_span = span

    return best


def extract_minimal_snippet(
    file_path: str,
    target_line: int,
    *,
    label: str = "target",
    max_lines: int = 25,
    max_depth: int | None = None,
) -> CodeSnippet | None:
    """Extract minimal code snippet for a target line.

    Parses the file, finds the enclosing function, runs backward slicing,
    and formats the result.

    Parameters
    ----------
        file_path: Path to source file.
        target_line: Line number of target (1-indexed).
        label: Label for this snippet.
        max_lines: Maximum lines in output.
        max_depth: Maximum dependency traversal depth (``None`` = unlimited).

    Returns
    -------
        CodeSnippet or None if extraction fails.
    """
    source = read_source_text_if_exists(file_path)
    if source is None:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    source_lines = source.splitlines()

    func_node = find_enclosing_function(tree, target_line)
    if not func_node:
        # Module-level code - return a few lines around target
        start = max(1, target_line - 3)
        end = min(len(source_lines), target_line + 3)
        code_lines = source_lines[start - 1 : end]
        target_idx = target_line - start
        if 0 <= target_idx < len(code_lines):
            code_lines[target_idx] = f"{code_lines[target_idx].rstrip()}  # <<< TARGET"
        code = "\n".join(code_lines)
        return CodeSnippet(file_path, start, end, code, label, kind="window")

    slicer = BackwardSlicer(func_node, target_line, max_depth=max_depth)
    slice_result = slicer.compute_slice()

    code = format_snippet(source_lines, slice_result, func_node, target_line, max_lines)

    func_start = func_node.lineno
    func_end = _end_line(func_node)

    return CodeSnippet(file_path, func_start, func_end, code, label)
