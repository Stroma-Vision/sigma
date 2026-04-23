"""CLI interface for sigma."""

from typing import Annotated

import typer

from sigma import __version__
from sigma.hlo_analysis.cli import app as hlo_analysis_app
from sigma.hlo_grammar._codegen.cli import app as hlo_grammar_app
from sigma.jax_perf.cli import app as jax_perf_app

app = typer.Typer(
    name="sigma",
    help="ML Perf Optimization Helpers",
    add_completion=True,
    no_args_is_help=True,
)
app.add_typer(hlo_grammar_app, name="hlo-grammar")
app.add_typer(hlo_analysis_app, name="hlo-analysis")
app.add_typer(jax_perf_app, name="jax-perf")


@app.callback(invoke_without_command=True)
def main(
    version: Annotated[
        bool,
        typer.Option("--version", "-V", help="Show version and exit."),
    ] = False,
) -> None:
    """ML Perf Optimization Helpers."""
    if version:
        typer.echo(f"sigma {__version__}")
        raise typer.Exit
