"""Command registration for jax-perf CLI.

Each command lives in its own module and is registered with the typer app
via :func:`register_commands`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import typer


def register_commands(app: typer.Typer) -> None:  # noqa: RUF067
    """Register all command functions with the typer *app*."""
    from sigma.jax_perf.commands.bench import bench, compare, costs  # noqa: PLC0415
    from sigma.jax_perf.commands.focus import focus  # noqa: PLC0415
    from sigma.jax_perf.commands.hlo import diff, hlo, inspect, profile, slice_cmd  # noqa: PLC0415
    from sigma.jax_perf.commands.init import init  # noqa: PLC0415
    from sigma.jax_perf.commands.verify import verify  # noqa: PLC0415

    app.command()(profile)
    app.command()(hlo)
    app.command()(costs)
    app.command()(diff)
    app.command()(focus)
    app.command(name="inspect")(inspect)
    app.command(name="slice")(slice_cmd)
    app.command()(bench)
    app.command()(compare)
    app.command()(verify)
    app.command()(init)
