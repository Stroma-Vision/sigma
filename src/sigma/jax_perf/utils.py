"""Shared utilities for jax-perf commands."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from sigma.hlo_analysis.perf.roofline import LineRooflineBound

if TYPE_CHECKING:
    from sigma.hlo_analysis._types import ExtractionResult
    from sigma.hlo_analysis.perf import HardwareSpec
    from sigma.jax_perf.cache import Fixture, PerfCache


def block_until_ready(result: Any) -> None:
    """Block until all JAX arrays in *result* are materialized."""
    import jax  # noqa: PLC0415

    if hasattr(result, "block_until_ready"):
        result.block_until_ready()
    else:
        jax.tree.map(
            lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
            result,
        )


def resolve_hw(hw_str: str | None) -> HardwareSpec | None:
    """Resolve a hardware spec string to a ``HardwareSpec`` or ``None``.

    Accepts:
    - ``None`` -> ``None``
    - A preset name: ``"A100_SXM"``, ``"H100_SXM"``, ``"M3_MAX_CPU"``, etc.
    - A path to a JSON file: ``"my-device.json"`` -> ``HardwareSpec.from_json(path)``
    """
    if hw_str is None:
        return None

    from pathlib import Path  # noqa: PLC0415

    from sigma.hlo_analysis.perf import HardwareSpec  # noqa: PLC0415

    if Path(hw_str).suffix == ".json" and Path(hw_str).exists():
        return HardwareSpec.from_json(hw_str)

    import sigma.hlo_analysis.perf.hardware as hw_mod  # noqa: PLC0415

    preset = getattr(hw_mod, hw_str, None)
    if preset is not None and isinstance(preset, HardwareSpec):
        return preset

    import typer  # noqa: PLC0415

    typer.echo(
        f"Error: Unknown hardware spec '{hw_str}'. "
        "Use a preset name (A100_SXM, A100_PCIE, H100_SXM, H100_PCIE, TPU_V4, TPU_V5E, M3_MAX_CPU) "
        "or a path to a JSON file.",
        err=True,
    )
    raise typer.Exit(1)


def get_extraction(
    fx: Fixture,
    cache: PerfCache,
    fixture: str,
    *,
    require_cached: bool = False,
    no_cache: bool = False,
    quiet: bool = False,
) -> ExtractionResult:
    """Load or create an ``ExtractionResult`` from cache or live extraction.

    Parameters
    ----------
    fx:
        Loaded fixture (has ``.name``, ``.path``, ``.fn``, ``.args``, ``.kwargs``).
    cache:
        ``PerfCache`` instance.
    fixture:
        Fixture path string (for error messages).
    require_cached:
        If ``True``, error out when no cached HLO/profile exists (used by ``costs``).
    no_cache:
        If ``True``, bypass cache and force live extraction.
    quiet:
        If ``True``, suppress status messages (for ``--json`` mode).
    """
    import typer  # noqa: PLC0415

    from sigma.jax_perf.cache import format_cache_status  # noqa: PLC0415

    if no_cache:
        if not quiet:
            typer.echo("Compiling fresh HLO... (--no-cache)", err=True)
    else:
        cached_hlo, status = cache.load_hlo_with_status(fx.name, fixture_path=fx.path, import_paths=fx.import_paths)
        if not quiet:
            typer.echo(format_cache_status(status), err=True)

        if cached_hlo is None and require_cached and not cache.has_recent_profile(fx.name):
            typer.echo(
                f"Error: No cached HLO data found for '{fx.name}'.\n"
                "\n"
                "The 'costs' command needs compiled HLO to attribute FLOPs to source lines.\n"
                "Run one of these first:\n"
                f"  jax-perf profile {fixture}\n"
                f"  jax-perf hlo {fixture}\n"
                "\n"
                "Or pass --no-cache to compile on the fly.",
                err=True,
            )
            raise typer.Exit(1)

    try:
        from sigma.hlo_analysis import ExtractionResult  # noqa: PLC0415
        from sigma.jax_lens.extraction import extract_hlo  # noqa: PLC0415
    except ImportError as e:
        typer.echo("Error: jax-lens or JAX not installed.", err=True)
        raise typer.Exit(1) from e

    if not no_cache and cached_hlo and cached_hlo.get("post_opt_text"):
        from sigma.hlo_grammar import parse_hlo, parse_mlir  # noqa: PLC0415
        from sigma.jax_lens.extraction import safe_parse  # noqa: PLC0415

        post_text: str | None = cached_hlo.get("post_opt_text")
        pre_text: str | None = cached_hlo.get("pre_opt_text")
        post_mod, post_err = safe_parse(post_text, parse_hlo, "HLO") if post_text else (None, None)
        pre_mod, pre_err = safe_parse(pre_text, parse_mlir, "MLIR") if pre_text else (None, None)
        return ExtractionResult(
            function_name=fx.name,
            pre_opt_text=pre_text,
            post_opt_text=post_text,
            pre_opt_module=pre_mod,
            post_opt_module=post_mod,
            pre_opt_parse_error=pre_err,
            post_opt_parse_error=post_err,
        )
    return extract_hlo(fx.fn, *fx.args, static_argnums=fx.static_argnums, **fx.kwargs)


def aggregate_bound(bounds: list[str]) -> LineRooflineBound:
    """Aggregate multiple roofline bound classifications.

    All same -> that value; mix of compute/memory -> ``"mixed"``; all unknown -> ``"unknown"``.
    """
    if unique := set(bounds) - {"unknown"}:
        # unique.pop() returns str; the input contract guarantees only "compute"/"memory" values
        return cast(LineRooflineBound, unique.pop()) if len(unique) == 1 else "mixed"
    return "unknown"
