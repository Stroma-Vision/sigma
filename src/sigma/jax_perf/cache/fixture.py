"""Fixture file loading -- the load-bearing UX component.

A fixture file is a small Python script that exports a ``fixture()`` function
returning ``(fn, args, kwargs)``.  Optionally it may also define ``tolerance``
and ``sample_inputs(rng_key)``.

The inline shorthand ``"module.py::func(arg1, arg2)"`` is supported as an
escape hatch for simple module-level functions with array arguments.
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import re
import sys
import sysconfig
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

_log = logging.getLogger(__name__)

_INLINE_RE = re.compile(r"^(.+?)::(.+)$")

# Paths considered "not user code" — imports under these are excluded from tracking.
_STDLIB_PATHS: tuple[str, ...] | None = None


def _stdlib_paths() -> tuple[str, ...]:
    """Return resolved stdlib/site-packages path prefixes (cached)."""
    global _STDLIB_PATHS  # noqa: PLW0603
    if _STDLIB_PATHS is None:
        paths_info = sysconfig.get_paths()
        candidates = {paths_info.get("stdlib", ""), paths_info.get("purelib", ""), paths_info.get("platlib", "")}
        # Also exclude anything under site-packages
        _STDLIB_PATHS = tuple(str(Path(p).resolve()) for p in candidates if p)
    return _STDLIB_PATHS


def _collect_import_paths(before_keys: set[str]) -> tuple[Path, ...]:
    """Identify local (user) module files imported since *before_keys* snapshot.

    Filters out stdlib, site-packages, and modules without a ``__file__``.
    Resolves ``.pyc`` back to ``.py`` when possible.
    """
    new_keys = set(sys.modules) - before_keys
    stdlib = _stdlib_paths()
    paths: list[Path] = []
    for key in sorted(new_keys):
        mod = sys.modules.get(key)
        if mod is None:
            continue
        fpath = getattr(mod, "__file__", None)
        if fpath is None:
            continue
        # Resolve .pyc → .py
        if fpath.endswith((".pyc", ".pyo")):
            with contextlib.suppress(ValueError):
                fpath = importlib.util.source_from_cache(fpath)
        resolved = str(Path(fpath).resolve())
        # Skip stdlib / site-packages
        if any(resolved.startswith(sp) for sp in stdlib) or "site-packages" in resolved:
            continue
        paths.append(Path(resolved))
    return tuple(sorted(set(paths)))


@dataclass(frozen=True, slots=True)
class Fixture:
    """Loaded fixture: a callable, its args, kwargs, and optional metadata."""

    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    name: str
    tolerance: dict[str, float] | None
    has_sample_inputs: bool
    path: Path | None = None
    import_paths: tuple[Path, ...] = ()
    _sample_inputs_fn: Callable[..., Any] | None = None
    static_argnums: tuple[int, ...] | None = None

    def sample_inputs(self, rng_key: Any) -> tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]:
        """Generate sample inputs, falling back to default (fn, args, kwargs)."""
        if self._sample_inputs_fn is None:
            return self.fn, self.args, self.kwargs
        result = self._sample_inputs_fn(rng_key)
        if len(result) == 2:  # noqa: PLR2004
            return result[0], result[1], {}
        return result[0], result[1], result[2]


def _load_module_from_path(path: Path) -> tuple[ModuleType, tuple[Path, ...]]:
    """Import a Python file as a module, returning it and its transitive import paths."""
    spec = importlib.util.spec_from_file_location(f"_jax_perf_fixture_{path.stem}", path)
    if spec is None or spec.loader is None:
        msg = f"Cannot load fixture file: {path}"
        raise ValueError(msg)
    module = importlib.util.module_from_spec(spec)
    # Ensure the fixture's directory is on sys.path so its imports resolve.
    fixture_dir = str(path.parent.resolve())
    added = False
    if fixture_dir not in sys.path:
        sys.path.insert(0, fixture_dir)
        added = True
    before_keys = set(sys.modules.keys())
    try:
        spec.loader.exec_module(module)
    finally:
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(fixture_dir)
    import_paths = _collect_import_paths(before_keys)
    return module, import_paths


def _load_file(path: str) -> Fixture:
    """Load a fixture from a Python file."""
    p = Path(path).resolve()
    if not p.exists():
        msg = f"Fixture file not found: {path}"
        raise FileNotFoundError(msg)
    if p.suffix != ".py":
        msg = f"Fixture file must be a .py file: {path}"
        raise ValueError(msg)

    module, import_paths = _load_module_from_path(p)

    if not hasattr(module, "fixture"):
        msg = f"Fixture file must define a fixture() function: {path}"
        raise ValueError(msg)

    result = module.fixture()
    if not isinstance(result, tuple) or len(result) < 2:  # noqa: PLR2004
        msg = f"fixture() must return (fn, args, kwargs) or (fn, args): {path}"
        raise ValueError(msg)

    fn = result[0]
    args = result[1]
    kwargs = result[2] if len(result) > 2 else {}  # noqa: PLR2004

    if not callable(fn):
        msg = f"First element of fixture() result must be callable: {path}"
        raise ValueError(msg)
    if not isinstance(args, tuple):
        msg = f"Second element of fixture() result must be a tuple: {path}"
        raise ValueError(msg)
    if not isinstance(kwargs, dict):
        msg = f"Third element of fixture() result must be a dict: {path}"
        raise ValueError(msg)

    tolerance = getattr(module, "tolerance", None)
    sample_inputs_fn = getattr(module, "sample_inputs", None)

    raw_static = getattr(module, "static_argnums", None)
    if raw_static is not None:
        if not isinstance(raw_static, (tuple, list)):
            msg = f"static_argnums must be a tuple or list of ints, got {type(raw_static).__name__}: {path}"
            raise ValueError(msg)
        static_argnums: tuple[int, ...] | None = tuple(raw_static)
    else:
        static_argnums = None

    raw_name: str = getattr(fn, "__name__", None) or getattr(fn, "__qualname__", None) or p.stem
    name: str = p.stem if raw_name.startswith("<") else raw_name

    return Fixture(
        fn=fn,
        args=args,
        kwargs=kwargs,
        name=name,
        tolerance=tolerance,
        has_sample_inputs=sample_inputs_fn is not None,
        path=p,
        import_paths=import_paths,
        _sample_inputs_fn=sample_inputs_fn,
        static_argnums=static_argnums,
    )


def _load_inline(spec: str) -> Fixture:
    """Load a fixture from inline shorthand: ``module.py::func(arg1, arg2)``.

    This uses ``eval()`` for the argument expression, which is inherently
    unsafe -- but the user is already running arbitrary code via fixture files,
    so the trust boundary is the same.
    """
    m = _INLINE_RE.match(spec)
    if m is None:
        msg = f"Invalid inline fixture spec: {spec}"
        raise ValueError(msg)

    module_path = m.group(1)
    call_expr = m.group(2)

    # Split "func(args...)" into name and argument string
    paren_idx = call_expr.index("(")
    func_name = call_expr[:paren_idx].strip()
    args_str = call_expr[paren_idx:]  # "(arg1, arg2)"

    p = Path(module_path).resolve()
    if not p.exists():
        msg = f"Module file not found: {module_path}"
        raise FileNotFoundError(msg)

    module, import_paths = _load_module_from_path(p)

    fn = getattr(module, func_name, None)
    if fn is None:
        msg = f"Function {func_name!r} not found in {module_path}"
        raise ValueError(msg)

    # Evaluate arguments in a namespace with common JAX imports
    eval_ns: dict[str, Any] = {"__builtins__": __builtins__}
    with contextlib.suppress(ImportError):
        import jax.numpy as jnp  # noqa: PLC0415

        eval_ns["jnp"] = jnp
    with contextlib.suppress(ImportError):
        import numpy as np  # noqa: PLC0415

        eval_ns["np"] = np
    # Wrap in tuple to evaluate: (arg1, arg2)
    args_tuple_expr = args_str  # already "(arg1, arg2)"
    # Ensure trailing comma for single-arg tuples
    inner = args_tuple_expr[1:-1].strip()
    if inner and "," not in inner:
        args_tuple_expr = f"({inner},)"

    try:
        args = eval(args_tuple_expr, eval_ns)
    except Exception as e:
        msg = f"Failed to evaluate inline arguments {args_str!r}: {e}"
        raise ValueError(msg) from e

    if not isinstance(args, tuple):
        args = (args,)

    return Fixture(
        fn=fn,
        args=args,
        kwargs={},
        name=func_name,
        tolerance=None,
        has_sample_inputs=False,
        path=p,
        import_paths=import_paths,
    )


def _resolve_fixture_path(path: str) -> str:
    """Resolve a fixture name to a file path.

    If *path* already points to an existing file it is returned as-is.
    Otherwise we check ``perf_fixtures/<name>.py`` relative to CWD as a
    convenience fallback so users can say ``jax-perf bench train_step``
    instead of ``jax-perf bench perf_fixtures/train_step.py``.
    """
    p = Path(path)
    if p.exists():
        return path

    # Strip .py if provided so both "train_step" and "train_step.py" work.
    name = p.stem if p.suffix == ".py" else p.name
    candidate = Path.cwd() / "perf_fixtures" / f"{name}.py"
    if candidate.exists():
        _log.debug("Auto-discovered fixture: %s -> %s", path, candidate)
        return str(candidate)

    return path  # fall through — _load_file will raise FileNotFoundError


def load_fixture(path: str) -> Fixture:
    """Load a fixture from a file path, name, or inline shorthand.

    **File path** (primary): expects a Python file with a ``fixture()`` function
    returning ``(fn, args, kwargs)``.

    **Name shorthand**: if *path* is not an existing file, looks for
    ``perf_fixtures/<path>.py`` relative to CWD.

    **Inline shorthand** (escape hatch)::

        "mymodule.py::matmul(jnp.ones((64,128)), jnp.ones((128,256)))"

    Raises
    ------
        FileNotFoundError: If the fixture file does not exist.
        ValueError: If the fixture file is malformed.
    """
    inline_match = _INLINE_RE.match(path)
    if inline_match and "(" in inline_match.group(2):
        return _load_inline(path)
    return _load_file(_resolve_fixture_path(path))
