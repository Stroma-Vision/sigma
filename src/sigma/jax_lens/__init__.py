"""jax-lens -- Bridge between live JAX runtime and hlo-grammar.

Extracts HLO from JAX functions and parses via hlo-grammar.  Cost
attribution, source mapping, and formatting live in
:mod:`sigma.hlo_analysis`; this package only covers the JAX-specific
extraction step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sigma.jax_lens.models import ProfilerHotspotDict

if TYPE_CHECKING:
    from sigma.jax_lens.benchmark import benchmark_hardware as benchmark_hardware
    from sigma.jax_lens.extraction import (
        extract_hlo as extract_hlo,
    )
    from sigma.jax_lens.extraction import (
        extract_hlo_from_jaxpr as extract_hlo_from_jaxpr,
    )

__all__ = [
    "ProfilerHotspotDict",
    "benchmark_hardware",
    "extract_hlo",
    "extract_hlo_from_jaxpr",
]


# Lazy imports: ``benchmark_hardware``, ``extract_hlo`` and
# ``extract_hlo_from_jaxpr`` live in modules that pull in JAX at import time.
# By deferring the import to first access we keep the rest of jax-lens usable
# without JAX.
def __getattr__(name: str) -> Any:
    if name == "benchmark_hardware":
        from sigma.jax_lens import benchmark as _bm  # noqa: PLC0415

        return _bm.benchmark_hardware
    if name in {"extract_hlo", "extract_hlo_from_jaxpr"}:
        from sigma.jax_lens import extraction as _ext  # noqa: PLC0415

        return getattr(_ext, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
