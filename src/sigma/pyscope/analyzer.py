"""FileAnalyzer for parsing and analyzing Python source code."""

from __future__ import annotations

import logging
from pathlib import Path
from types import MappingProxyType

import libcst as cst
from libcst.metadata import MetadataWrapper

from sigma.pyscope.imports import (
    compute_module_path,
    extract_imports,
    imports_could_reference,
    parse_imports,
    resolve_import_names,
)
from sigma.pyscope.models import ClassContext, FileAnalysis, FunctionContext, _CallInfo
from sigma.pyscope.source import read_source_text_if_exists
from sigma.pyscope.visitor import CodeStructureVisitor

_SKIP_DIRS = frozenset({
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    ".eggs",
    ".cache",
    ".ruff_cache",
})

_log = logging.getLogger(__name__)


class FileAnalyzer:
    """Analyzes Python files and caches results.

    Provides methods for file-level code structure extraction, function lookup,
    and intra-file call graph resolution. Import parsing and cross-module
    resolution live in :mod:`sigma.pyscope.imports`; this class orchestrates
    them via :meth:`analyze_file` and :meth:`find_cross_module_callers`.
    """

    def __init__(self) -> None:
        self._cache: dict[str, FileAnalysis] = {}

    def analyze_file(self, file_path: str) -> FileAnalysis | None:
        """Parse and analyze a Python file.

        Parameters
        ----------
            file_path: Path to the Python file to analyze.

        Returns
        -------
            FileAnalysis with extracted code structure, or None if parsing fails.
        """
        if file_path in self._cache:
            return self._cache[file_path]

        source_code = read_source_text_if_exists(file_path)
        if source_code is None:
            return None

        try:
            module = cst.parse_module(source_code)
            wrapper = MetadataWrapper(module)

            visitor = CodeStructureVisitor(source_code)
            _ = wrapper.visit(visitor)

            imports = extract_imports(module)
            parsed_imports = parse_imports(module)

            analysis = FileAnalysis(
                file_path=file_path,
                imports=tuple(imports),
                functions=MappingProxyType(visitor.functions),
                classes=MappingProxyType(visitor.classes),
                calls=tuple(visitor.calls),
                parsed_imports=tuple(parsed_imports),
            )

            self._cache[file_path] = analysis
            return analysis

        except cst.ParserSyntaxError:
            _log.warning("Failed to parse %s", file_path, exc_info=True)
            return None

    def get_imports(self, file_path: str) -> tuple[str, ...]:
        """Get imports for a file."""
        analysis = self.analyze_file(file_path)
        return analysis.imports if analysis else ()

    def find_function_at_line(self, file_path: str, line: int) -> FunctionContext | None:
        """Find the innermost function/method containing a specific line.

        Parameters
        ----------
            file_path: Path to the Python file.
            line: Line number (1-indexed).

        Returns
        -------
            FunctionContext for the innermost function containing the line,
            or None if the line is not inside any function.
        """
        analysis = self.analyze_file(file_path)
        if not analysis:
            return None

        containing_func: FunctionContext | None = None
        for func in analysis.functions.values():
            if func.range.contains(line) and (containing_func is None or len(func.range) < len(containing_func.range)):
                containing_func = func

        return containing_func

    def find_class_for_method(self, file_path: str, func: FunctionContext) -> ClassContext | None:
        """Find the class containing a method.

        Parameters
        ----------
            file_path: Path to the Python file.
            func: FunctionContext of the method.

        Returns
        -------
            ClassContext if func is a method, None otherwise.
        """
        if not func.is_method or not func.class_name:
            return None

        analysis = self.analyze_file(file_path)
        if not analysis:
            return None

        # Prefer qualified-name lookup (unique for nested/duplicate class
        # names); fall back to the bare name so FunctionContexts serialized
        # before ``class_qualified_name`` was introduced still resolve.
        if func.class_qualified_name and func.class_qualified_name in analysis.classes:
            return analysis.classes[func.class_qualified_name]
        return next((cls for cls in analysis.classes.values() if cls.name == func.class_name), None)

    @staticmethod
    def _call_matches_function(call: _CallInfo, target: FunctionContext, caller: FunctionContext) -> bool:
        """Check if a call resolves to a target function.

        Uses call_type for matching:
        - self_method: exact match against same-class methods.
        - simple: exact match against module-level or same-class functions.
        - method/attribute: unresolved without receiver type info — return
          False to avoid false positives for common method names
          (``build``, ``run``, ``close``). Such call sites are surfaced by
          ``find_external_calls`` instead.
        """
        same_class = caller.class_name is not None and target.class_name == caller.class_name

        match call.call_type:
            case "self_method":
                return same_class and call.callee_name == target.name
            case "simple":
                if call.callee_name == target.name and (not target.is_method or same_class):
                    return True
                return call.callee_name == target.qualified_name
            case _:
                # method/attribute: obj.foo() with unknown receiver type.
                # Cannot resolve without type info; caller treats as external.
                return False

    def find_callers(self, file_path: str, func: FunctionContext) -> list[FunctionContext]:
        """Find functions in the same file that call this function.

        Parameters
        ----------
            file_path: Path to the Python file.
            func: FunctionContext to find callers for.

        Returns
        -------
            List of FunctionContext for functions that call func.
        """
        analysis = self.analyze_file(file_path)
        if not analysis:
            return []

        callers: list[FunctionContext] = []
        seen: set[str] = set()
        for call in analysis.calls:
            if call.caller_qualified_name not in analysis.functions or call.caller_qualified_name in seen:
                continue
            caller_func = analysis.functions[call.caller_qualified_name]
            if self._call_matches_function(call, func, caller_func):
                seen.add(call.caller_qualified_name)
                callers.append(caller_func)

        return callers

    def _resolved_callees(
        self, analysis: FileAnalysis, func: FunctionContext
    ) -> tuple[list[FunctionContext], list[str]]:
        """Return ``(resolved_callees, unresolved_externals)`` for *func* in one pass.

        Iterates once over the calls made by *func*. Each call is matched
        against the file's functions using ``_call_matches_function``; a
        resolved match produces a ``FunctionContext`` (deduped by
        qualified name), and any call that does not resolve to an
        in-file function is recorded as an external (``display_name``
        preferred, deduped in encounter order).
        """
        resolved: list[FunctionContext] = []
        resolved_seen: set[str] = set()
        externals: list[str] = []
        externals_seen: set[str] = set()

        for call in analysis.calls:
            if call.caller_qualified_name != func.qualified_name:
                continue

            matched = False
            for qname, callee_func in analysis.functions.items():
                if self._call_matches_function(call, callee_func, func):
                    matched = True
                    if qname not in resolved_seen:
                        resolved_seen.add(qname)
                        resolved.append(callee_func)

            if not matched:
                display = call.display_name or call.callee_name
                if display not in externals_seen:
                    externals_seen.add(display)
                    externals.append(display)

        return resolved, externals

    def find_callees(self, file_path: str, func: FunctionContext) -> list[FunctionContext]:
        """Find functions in the same file that are called by this function.

        Uses call_type for improved resolution:
        - self.foo() matches same-class methods
        - foo() matches module-level functions or same-class methods

        Parameters
        ----------
            file_path: Path to the Python file.
            func: FunctionContext to find callees for.

        Returns
        -------
            List of FunctionContext for functions called by func.
        """
        analysis = self.analyze_file(file_path)
        if not analysis:
            return []
        callees, _ = self._resolved_callees(analysis, func)
        return callees

    def find_external_calls(self, file_path: str, func: FunctionContext) -> list[str]:
        """Find calls that don't resolve to functions in the same file.

        Returns the call's ``display_name`` (full dotted rendering, e.g.
        ``"np.array"`` or ``"np.random.rand"``) so attribute-style calls
        keep their receiver in the output. Falls back to ``callee_name``
        when the visitor did not populate a display name (legacy
        ``_CallInfo`` instances).

        Parameters
        ----------
            file_path: Path to the Python file.
            func: FunctionContext to find external calls for.

        Returns
        -------
            List of unresolved call display names, deduped in encounter order.
        """
        analysis = self.analyze_file(file_path)
        if not analysis:
            return []
        _, externals = self._resolved_callees(analysis, func)
        return externals

    # --- Cross-module caller resolution ---

    @staticmethod
    def _find_search_root(target_file: str) -> Path:
        """Walk up from target file looking for project root markers."""
        p = Path(target_file).resolve().parent
        return next(
            (
                ancestor
                for ancestor in (p, *p.parents)
                if any((ancestor / marker).exists() for marker in ("pyproject.toml", "setup.py", "setup.cfg", ".git"))
            ),
            p,
        )

    def find_cross_module_callers(
        self,
        target_file: str,
        func: FunctionContext,
        search_root: str | None = None,
    ) -> list[tuple[str, _CallInfo]]:
        """Find callers of *func* from other Python files via import resolution.

        Parameters
        ----------
            target_file: Path to the file containing the target function.
            func: The function to find callers for.
            search_root: Directory to search from. Auto-detected if None.

        Returns
        -------
            List of ``(file_path, _CallInfo)`` for each cross-module call site.
        """
        target_path = Path(target_file).resolve()
        target_module_name = target_path.stem
        target_module_path = compute_module_path(target_file)

        root = Path(search_root) if search_root else self._find_search_root(target_file)

        results: list[tuple[str, _CallInfo]] = []

        for py_file in root.rglob("*.py"):
            if py_file.resolve() == target_path:
                continue
            # Skip excluded directories
            if any(part in _SKIP_DIRS for part in py_file.parts):
                continue

            # Parse the candidate and pre filter on structured imports. This
            # catches callers that import the target via re-export and never
            # mention the module basename in their text.
            analysis = self.analyze_file(str(py_file))
            if analysis is None:
                continue

            importer_module_path = compute_module_path(str(py_file))
            if not imports_could_reference(
                analysis.parsed_imports,
                target_module_name,
                target_module_path,
                importer_module_path,
            ):
                continue

            # Resolve what local names refer to the target function
            callee_names, module_receivers = resolve_import_names(
                analysis.parsed_imports,
                target_module_name,
                target_module_path,
                func.name,
                importer_module_path=importer_module_path,
            )
            if callee_names or module_receivers:
                # Match calls
                results.extend(
                    (str(py_file), call)
                    for call in analysis.calls
                    if call.callee_name in callee_names
                    or (module_receivers and call.callee_name == func.name and call.receiver in module_receivers)
                )

        return results

    def clear_cache(self) -> None:
        """Clear the file analysis cache."""
        self._cache.clear()
