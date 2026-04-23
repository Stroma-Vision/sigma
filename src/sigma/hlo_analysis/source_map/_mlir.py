"""MLIR ``loc()`` annotation extraction strategy."""

from __future__ import annotations

import re

from sigma.hlo_analysis._types import SourceLocation, SourceLocationMap
from sigma.hlo_grammar import HloMod

# ---------------------------------------------------------------------------
# StableHLO / MLIR: loc("file.py":line:col) at end of lines
# ---------------------------------------------------------------------------

# Matches ``%N = stablehlo.op ... loc("file.py":line:col)``.
# Also handles callsite forms like ``loc("name"("file":line:col))``.
_MLIR_LOC_RE: re.Pattern[str] = re.compile(
    r"%([\w.$]+)\s*="  # result name
    r'.*?loc\("([^"]+\.py)"[:\s]*(\d+)'  # loc("file.py":line  (col optional)
)


def extract_from_mlir(raw_text: str) -> SourceLocationMap:
    """Extract source locations from MLIR ``loc()`` annotations.

    Matches ``%name = stablehlo.op ... loc("file.py":line:col)`` patterns and
    callsite variants.

    Parameters
    ----------
    raw_text : str
        Raw StableHLO / MLIR text containing ``loc()`` annotations.

    Returns
    -------
    SourceLocationMap
        Mapping from instruction name to :class:`~sigma.hlo_analysis._types.SourceLocation`.
        Empty when no ``loc()`` annotations are present.
    """
    return {m.group(1): SourceLocation(file=m.group(2), line=int(m.group(3))) for m in _MLIR_LOC_RE.finditer(raw_text)}


class MlirExtractor:
    """Strategy: regex over MLIR loc(...) annotations."""

    @staticmethod
    def try_extract(module: HloMod, raw_text: str) -> SourceLocationMap:
        """Extract source locations from MLIR loc() annotations.

        Returns an empty map when the text starts with ``HloModule`` (compiled
        HLO format — handled by :class:`_CompiledHloExtractor` instead).
        Filters results to only include instructions present in *module*.
        """
        if raw_text.lstrip().startswith("HloModule"):
            return {}
        locations = extract_from_mlir(raw_text)
        known_names = {inst.name for inst in module.all_instructions}
        return {name: loc for name, loc in locations.items() if name in known_names}
