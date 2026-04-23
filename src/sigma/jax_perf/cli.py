"""Main CLI app for jax-perf."""

from __future__ import annotations

import typer

app = typer.Typer(
    name="jax-perf",
    help="AI-native performance tooling for JAX.",
    no_args_is_help=True,
    add_completion=False,
)


def _register() -> None:
    """Lazy-register all commands."""
    from sigma.jax_perf.commands import register_commands  # noqa: PLC0415

    register_commands(app)


_register()
