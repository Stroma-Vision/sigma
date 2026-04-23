"""CLI for hlo-analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer

from sigma.jax_lens import benchmark_hardware

_LOG_FORMAT = "%(name)s | %(levelname)s | %(message)s"
_LOG_PKG = "sigma.hlo_analysis"


def _configure_logging(level: int = logging.INFO) -> None:
    """Configure logging for the hlo_analysis package.

    Safe to call multiple times — only adds a handler on the first call.
    """
    pkg_logger = logging.getLogger(_LOG_PKG)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        pkg_logger.addHandler(handler)
    pkg_logger.setLevel(level)


app = typer.Typer(help="HLO analysis tools.", invoke_without_command=True)


@app.callback()
def _main() -> None:
    """HLO analysis tools."""


@app.command()
def benchmark(
    out: Annotated[Path, typer.Option(help="Output JSON file path.")],
    warmup: Annotated[int, typer.Option(help="Warmup iterations per benchmark.")] = 3,
    repeats: Annotated[int, typer.Option(help="Timed iterations per benchmark.")] = 5,
) -> None:
    """Benchmark the current device and save a HardwareSpec profile."""
    _configure_logging()
    spec = benchmark_hardware(warmup=warmup, repeats=repeats)
    spec.to_json(out)
    typer.echo(f"Saved hardware profile to {out}")


if __name__ == "__main__":
    app()
