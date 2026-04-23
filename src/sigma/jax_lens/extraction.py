"""Extract HLO text from JAX JIT-compiled functions.

This module bridges live JAX runtime to hlo-grammar.  It JIT-compiles,
lowers, and compiles JAX functions, then parses the resulting HLO/MLIR
text via hlo-grammar's public API.

JAX is imported lazily inside each public function so that the rest of
jax-lens remains importable without the heavy JAX runtime.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sigma.hlo_analysis._types import ExtractionResult
from sigma.hlo_grammar import HloMod, parse_hlo, parse_mlir

_log = logging.getLogger(__name__)


def safe_parse(
    text: str,
    parser: Callable[[str], HloMod],
    label: str,
) -> tuple[HloMod | None, str | None]:
    """Run *parser* on *text*, returning ``(module, error_message)``.

    On success the error is ``None``; on failure the module is ``None``
    and the error string describes what went wrong.
    """
    try:
        return parser(text), None
    except Exception as exc:
        _log.debug("%s parse failed", label, exc_info=True)
        line_attr = getattr(exc, "line", None)
        line_info = f" at line {line_attr}" if line_attr is not None else ""
        msg = f"{label} parse failed{line_info}: {exc}"
        return None, msg


def _function_name(fn: Callable[..., Any]) -> str:
    """Best-effort function name (__qualname__ includes class context)."""
    for attr in ("__qualname__", "__name__"):
        if (name := getattr(fn, attr, None)) is not None:
            return str(name)
    return repr(fn)


@dataclass(frozen=True, slots=True)
class _CompileResult:
    """Intermediate result from lowering + compiling a JAX function."""

    pre_text: str
    pre_mod: HloMod | None
    post_text: str | None = None
    post_mod: HloMod | None = None
    pre_parse_error: str | None = None
    post_parse_error: str | None = None

    def to_result(self, name: str) -> ExtractionResult:
        """Convert to the public :class:`ExtractionResult`."""
        return ExtractionResult(
            function_name=name,
            pre_opt_text=self.pre_text,
            post_opt_text=self.post_text,
            pre_opt_module=self.pre_mod,
            post_opt_module=self.post_mod,
            pre_opt_parse_error=self.pre_parse_error,
            post_opt_parse_error=self.post_parse_error,
        )


def _lower_and_compile(lowered: Any, name: str) -> _CompileResult:
    """Lower and compile, returning pre/post text and parsed modules.

    Shared by both extraction paths to avoid duplicated compile logic.
    """
    pre_text: str = lowered.as_text()
    pre_mod, pre_err = safe_parse(pre_text, parse_mlir, "MLIR")

    post_text: str | None = None
    post_mod: HloMod | None = None
    post_err: str | None = None
    try:
        compiled = lowered.compile()
        post_text = compiled.as_text()
        # compiled.as_text() is typed `str | None` in JAX stubs; the None case is handled
        # by the surrounding try/except and the subsequent None-check on post_text.
        post_mod, post_err = safe_parse(post_text, parse_hlo, "HLO")  # pyright: ignore[reportArgumentType]
    except Exception:
        _log.debug("Compilation failed for %s", name, exc_info=True)

    return _CompileResult(pre_text, pre_mod, post_text, post_mod, pre_err, post_err)


def _empty_result(name: str) -> ExtractionResult:
    """Return an empty extraction result (all fields ``None``)."""
    return ExtractionResult(function_name=name)


def extract_hlo(
    fn: Callable[..., Any],
    *args: Any,
    static_argnums: tuple[int, ...] | None = None,
    **kwargs: Any,
) -> ExtractionResult:
    """Extract HLO from a JAX function by JIT-compiling and lowering.

    The function is wrapped with ``jax.jit`` if it does not already have
    a ``.lower`` method.  Both pre-optimization (StableHLO/MLIR) and
    post-optimization (compiled HLO) text are captured and parsed via
    hlo-grammar.

    Parameters
    ----------
        fn: The JAX function to analyze.
        *args: Example arguments for tracing.
        static_argnums: Positional argument indices to treat as static
            (passed through to ``jax.jit``).
        **kwargs: Example keyword arguments.

    Returns
    -------
        An :class:`ExtractionResult` with text and parsed modules.
    """
    import jax  # noqa: PLC0415

    name = _function_name(fn)
    # Check for JAX's Traced/Staged types rather than a generic hasattr
    # to avoid false positives (e.g. strings have .lower()).
    if isinstance(fn, jax.stages.Wrapped):
        jitted = fn
    elif static_argnums is not None:
        jitted = jax.jit(fn, static_argnums=static_argnums)
    else:
        jitted = jax.jit(fn)

    lowered = jitted.lower(*args, **kwargs)
    return _lower_and_compile(lowered, name).to_result(name)


def extract_hlo_from_jaxpr(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> ExtractionResult:
    """Extract HLO by first tracing via ``jax.make_jaxpr``.

    This approach is more robust for functions with complex argument types
    (e.g. lists of arrays, PyTrees) because ``make_jaxpr`` handles tree
    flattening before JIT tracing.

    Parameters
    ----------
        fn: The JAX function to analyze.
        *args: Example arguments for tracing.
        **kwargs: Example keyword arguments.

    Returns
    -------
        An :class:`ExtractionResult` with text and parsed modules.
    """
    import jax  # noqa: PLC0415
    import jax.core  # noqa: PLC0415

    name = _function_name(fn)

    try:
        jaxpr = jax.make_jaxpr(fn)(*args, **kwargs)
    except Exception:
        _log.debug("make_jaxpr failed for %s", name, exc_info=True)
        return _empty_result(name)

    @jax.jit
    def _jaxpr_wrapper(*flat_args: Any) -> Any:
        return jax.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, *flat_args)

    flat_args, _ = jax.tree.flatten((args, kwargs))

    lowered = _jaxpr_wrapper.lower(*flat_args)
    return _lower_and_compile(lowered, name).to_result(name)
