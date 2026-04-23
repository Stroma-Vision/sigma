"""CLI for canonical HLO EBNF generator."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from sigma.hlo_grammar._logging import configure as configure_logging

# Defaults duplicated here so this module can be imported without the optional
# `codegen` extras (dulwich, proto-schema-parser) installed. The heavy imports
# are deferred to inside `generate()`.
_PARSING_DIR = Path(__file__).resolve().parents[1] / "_parsing"
DEFAULT_HLO_EBNF_PATH = _PARSING_DIR / "hlo.ebnf"
DEFAULT_MLIR_EBNF_PATH = _PARSING_DIR / "mlir.ebnf"
DEFAULT_LOCAL_XLA = Path(".cache/openxla_xla")
DEFAULT_LOCAL_STABLEHLO = Path(".cache/openxla_stablehlo")

app = typer.Typer(help="Generate canonical HLO EBNF grammar from XLA sources.")


@app.command()
def generate(
    out: Annotated[Path, typer.Option(help="Output HLO .ebnf file path.")] = DEFAULT_HLO_EBNF_PATH,
    mlir_out: Annotated[Path, typer.Option(help="Output MLIR .ebnf file path.")] = DEFAULT_MLIR_EBNF_PATH,
    xla_repo_dir: Annotated[Path, typer.Option(help="Local cache directory for XLA repo.")] = DEFAULT_LOCAL_XLA,
    stablehlo_repo_dir: Annotated[
        Path, typer.Option(help="Local cache directory for StableHLO repo.")
    ] = DEFAULT_LOCAL_STABLEHLO,
    git_ref: Annotated[str, typer.Option(help="Git branch/tag/ref to use.")] = "main",
    update: Annotated[bool, typer.Option(help="Fetch latest from remote (skip if cached).")] = False,
) -> None:
    """Generate the EBNF grammar files."""
    try:
        from sigma.hlo_grammar._codegen._generator import HloGrammarGenerator  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        typer.secho(
            f"codegen dependency missing: {exc.name}\n"
            "Install the optional 'codegen' extras:\n"
            "    uv sync --extra codegen",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    configure_logging()
    generator = HloGrammarGenerator(
        xla_repo_dir=xla_repo_dir, git_ref=git_ref, stablehlo_repo_dir=stablehlo_repo_dir, update=update
    )
    generator.write(hlo_out=out, mlir_out=mlir_out)


if __name__ == "__main__":
    app()
