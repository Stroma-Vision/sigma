"""Import parsing and cross-module resolution for pyscope.

Module-level helpers extracted from ``FileAnalyzer`` so the analyzer only
orchestrates the analysis pipeline.  ``extract_imports`` and
``parse_imports`` turn a ``libcst.Module`` into structured import data;
``resolve_import_names`` and ``imports_could_reference`` are the public
contract used by cross-module resolution.  The remaining ``_``-prefixed
helpers are private building blocks.
"""

from __future__ import annotations

from pathlib import Path

import libcst as cst

from sigma.pyscope.models import _ImportInfo
from sigma.pyscope.visitor import EMPTY_MODULE


def extract_imports(module: cst.Module) -> list[str]:
    """Extract import statements as source strings."""
    imports: list[str] = []
    for stmt in module.body:
        if isinstance(stmt, cst.SimpleStatementLine):
            for item in stmt.body:
                if isinstance(item, cst.Import | cst.ImportFrom):
                    imports.append(EMPTY_MODULE.code_for_node(stmt).strip())
                    break
    return imports


def _parse_from_import(item: cst.ImportFrom) -> list[_ImportInfo]:
    """Parse a single ``from X import ...`` into _ImportInfo objects.

    Captures the relative-import dot count from ``item.relative`` so
    ``from .foo import bar`` is distinguishable from ``from foo import bar``
    during cross-module resolution. For ``from . import x`` the module
    string is ``None`` and ``relative_level`` is the dot count.
    """
    mod_str = EMPTY_MODULE.code_for_node(item.module).strip() if item.module else None
    relative_level = len(item.relative) if item.relative else 0
    if isinstance(item.names, cst.ImportStar):
        return [_ImportInfo(module=mod_str, names=("*",), aliases=(), is_from=True, relative_level=relative_level)]
    names: list[str] = []
    aliases: list[tuple[str, str]] = []
    for alias in item.names:
        orig = EMPTY_MODULE.code_for_node(alias.name).strip()
        names.append(orig)
        if alias.asname and isinstance(alias.asname, cst.AsName):
            local = EMPTY_MODULE.code_for_node(alias.asname.name).strip()
            aliases.append((local, orig))
    return [
        _ImportInfo(
            module=mod_str, names=tuple(names), aliases=tuple(aliases), is_from=True, relative_level=relative_level
        )
    ]


def _parse_plain_import(item: cst.Import) -> list[_ImportInfo]:
    """Parse a single ``import X`` into _ImportInfo objects."""
    if not isinstance(item.names, list | tuple):
        return []
    result: list[_ImportInfo] = []
    for alias in item.names:
        mod_name = EMPTY_MODULE.code_for_node(alias.name).strip()
        aliases: list[tuple[str, str]] = []
        if alias.asname and isinstance(alias.asname, cst.AsName):
            local = EMPTY_MODULE.code_for_node(alias.asname.name).strip()
            aliases.append((local, mod_name))
        result.append(_ImportInfo(module=None, names=(mod_name,), aliases=tuple(aliases), is_from=False))
    return result


def parse_imports(module: cst.Module) -> list[_ImportInfo]:
    """Parse import statements into structured _ImportInfo objects."""
    result: list[_ImportInfo] = []
    for stmt in module.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for item in stmt.body:
            if isinstance(item, cst.ImportFrom):
                result.extend(_parse_from_import(item))
            elif isinstance(item, cst.Import):
                result.extend(_parse_plain_import(item))
    return result


def compute_module_path(file_path: str) -> str:
    """Compute dotted module path by walking up ``__init__.py`` chain."""
    p = Path(file_path).resolve()
    parts = [p.stem]
    parent = p.parent
    while (parent / "__init__.py").exists():
        parts.append(parent.name)
        parent = parent.parent
    parts.reverse()
    return ".".join(parts)


def _alias_for(aliases: tuple[tuple[str, str], ...], original: str, default: str) -> str:
    """Return the local alias for *original*, or *default* if none."""
    return next(
        (local for local, orig in aliases if orig == original),
        default,
    )


def _module_matches(module: str | None, name: str, path: str) -> bool:
    """Check if an import module string matches the target module."""
    return bool(module and (module in {name, path} or module.endswith(f".{name}")))


def _canonicalize_from_module(imp: _ImportInfo, importer_module_path: str) -> str | None:
    """Convert a from-import's module to an absolute dotted path.

    For absolute imports (``relative_level == 0``) this is ``imp.module``.
    For relative imports, walk up ``relative_level`` segments from
    ``importer_module_path`` and append ``imp.module`` if set. Returns
    ``None`` if the level overshoots the importer's package (invalid
    relative import — not resolvable).
    """
    if imp.relative_level == 0:
        return imp.module

    importer_parts = importer_module_path.split(".") if importer_module_path else []
    # `from .foo` inside pkg.sub.mod: drop `mod`, keep pkg.sub -> one segment up.
    # relative_level=1 walks up by 1, =2 walks up by 2, etc.
    keep = len(importer_parts) - imp.relative_level
    if keep < 0:
        return None
    base = importer_parts[:keep]
    if imp.module:
        base.append(imp.module)
    return ".".join(base) if base else None


def _resolve_from_import(
    imp: _ImportInfo,
    target_module_name: str,
    target_module_path: str,
    target_func_name: str,
    importer_module_path: str,
    callee_names: set[str],
    module_receivers: set[str],
) -> None:
    """Resolve a single from-import against the target function.

    Canonicalizes relative imports against ``importer_module_path``
    before matching so ``from .foo import bar`` inside ``pkg.sub.mod``
    is evaluated as if it were ``from pkg.sub.foo import bar``.
    """
    effective_module = _canonicalize_from_module(imp, importer_module_path)
    if "*" in imp.names and _module_matches(effective_module, target_module_name, target_module_path):
        callee_names.add(target_func_name)
    elif target_func_name in imp.names and _module_matches(effective_module, target_module_name, target_module_path):
        callee_names.add(_alias_for(imp.aliases, target_func_name, target_func_name))
    # from pkg import module_name — attribute call via receiver
    if effective_module and target_module_name in imp.names:
        module_receivers.add(_alias_for(imp.aliases, target_module_name, target_module_name))


def resolve_import_names(
    parsed_imports: tuple[_ImportInfo, ...],
    target_module_name: str,
    target_module_path: str,
    target_func_name: str,
    importer_module_path: str = "",
) -> tuple[set[str], set[str]]:
    """Return local names that could refer to the target function.

    Parameters
    ----------
    parsed_imports
        Structured imports of the importing file.
    target_module_name
        Bare module name of the file containing the target.
    target_module_path
        Dotted module path of the target (e.g. ``pkg.sub.mod``).
    target_func_name
        Bare name of the target function.
    importer_module_path
        Dotted module path of the file whose imports are being
        resolved. Required to canonicalize relative imports; pass
        ``""`` for absolute-only resolution (tests/legacy callers).

    Returns
    -------
        Tuple of ``(callee_names, module_receivers)``.
        ``callee_names``: names that match ``call.callee_name`` directly
        (e.g. ``"cll"`` for an aliased import, or ``"pkg.maths.func"``).
        ``module_receivers``: receiver names for attribute-style calls where
        ``call.callee_name == target_func_name`` and ``call.receiver`` is
        the module alias (e.g. ``"maths"`` from ``from pkg import maths``).
    """
    callee_names: set[str] = set()
    module_receivers: set[str] = set()
    for imp in parsed_imports:
        if imp.is_from:
            _resolve_from_import(
                imp,
                target_module_name,
                target_module_path,
                target_func_name,
                importer_module_path,
                callee_names,
                module_receivers,
            )
        else:
            # import X.Y.Z — attribute call with full dotted path
            for mod_name in imp.names:
                if _module_matches(mod_name, target_module_name, target_module_path):
                    local_mod = _alias_for(imp.aliases, mod_name, mod_name)
                    callee_names.add(f"{local_mod}.{target_func_name}")
    return callee_names, module_receivers


def imports_could_reference(
    parsed_imports: tuple[_ImportInfo, ...],
    target_module_name: str,
    target_module_path: str,
    importer_module_path: str,
) -> bool:
    """Return True if any import in ``parsed_imports`` could reach the target.

    Cheap structural pre filter that replaces the old raw-text substring
    check, which over-skipped files (module basename hidden behind
    aliases) and under-skipped files (basename appeared in an
    unrelated comment or string).
    """
    for imp in parsed_imports:
        if imp.is_from:
            effective = _canonicalize_from_module(imp, importer_module_path)
            if _module_matches(effective, target_module_name, target_module_path):
                return True
            # from pkg import module_name (target module imported by name)
            if effective and target_module_name in imp.names:
                return True
        else:
            for mod_name in imp.names:
                if _module_matches(mod_name, target_module_name, target_module_path):
                    return True
    return False
