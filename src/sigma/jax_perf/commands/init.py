"""``jax-perf init`` -- Scaffold perf_fixtures/ directory with templates."""

from __future__ import annotations

from pathlib import Path

import typer

from sigma.jax_perf.schema import InitResult

_TEMPLATE = '''\
"""Performance fixture for {name}.

Returns (fn, args, kwargs) for jax-perf commands.
"""

import jax.numpy as jnp


def fixture():
    """Return (callable, args, kwargs) for benchmarking.

    Example:
        from myproject import my_function
        x = jnp.ones((64, 128))
        return my_function, (x,), {{}}
    """
    # TODO: Replace with your function and arguments.
    fn = lambda x: x + 1  # noqa: E731
    args = (jnp.ones((64, 128)),)
    kwargs = {{}}
    return fn, args, kwargs


# Optional: tolerance for `jax-perf verify` (defaults to atol=1e-5, rtol=1e-5)
# tolerance = {{"atol": 1e-5, "rtol": 1e-5}}

# Optional: generate random inputs for `jax-perf verify --samples N`
# def sample_inputs(rng_key):
#     import jax
#     x = jax.random.normal(rng_key, (64, 128))
#     return fn, (x,), {{}}
'''


def init(
    directory: str = typer.Option("perf_fixtures", "--dir", help="Directory to create"),
) -> None:
    """Scaffold perf_fixtures/ directory with a template fixture file."""
    d = Path(directory)
    if d.exists():
        typer.echo(f"Directory already exists: {d}")
        if existing := list(d.glob("*.py")):
            typer.echo(f"  Found {len(existing)} existing fixture file(s):")
            for f in existing:
                typer.echo(f"    {f.name}")
            # Build result even for early return
            InitResult(
                directory=str(d),
                created=False,
                existing_files=tuple(f.name for f in existing),
            )
            return
    else:
        d.mkdir(parents=True)
        typer.echo(f"Created: {d}/")

    template_path = d / "example_fixture.py"
    template_path.write_text(_TEMPLATE.format(name="example"))
    typer.echo(f"Created: {template_path}")
    typer.echo("")
    typer.echo("Next steps:")
    typer.echo(f"  1. Edit {template_path} with your function and arguments")
    typer.echo(f"  2. Run: jax-perf profile {template_path}")

    InitResult(
        directory=str(d),
        created=True,
        files=(str(template_path),),
    )
