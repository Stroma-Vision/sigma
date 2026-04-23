"""Model-field extraction strategy.

Reads ``source_file`` / ``source_line`` directly from parsed
:class:`~sigma.hlo_grammar.HloInstr` objects.
"""

from __future__ import annotations

from sigma.hlo_analysis._types import SourceLocation, SourceLocationMap
from sigma.hlo_grammar import HloMod


def extract_from_model(module: HloMod) -> SourceLocationMap:
    """Extract source locations from parsed model fields.

    Reads ``source_file`` and ``source_line`` directly from each
    :class:`HloInstr`.  Returns only entries where ``source_file`` is set.

    Parameters
    ----------
    module : HloMod
        Parsed HLO module whose instructions may carry ``source_file`` /
        ``source_line`` fields (populated from ``metadata={...}`` by the parser).

    Returns
    -------
    SourceLocationMap
        Mapping from instruction name to :class:`~sigma.hlo_analysis._types.SourceLocation`.
        Instructions without a ``source_file`` value are omitted.
    """
    return {
        inst.name: SourceLocation(
            file=inst.source_file,
            line=inst.source_line or 0,
        )
        for inst in module.all_instructions
        if inst.source_file is not None
    }


class ModelFieldsExtractor:
    """Strategy: read source_file / source_line from parsed HloInstr fields."""

    @staticmethod
    def try_extract(module: HloMod, raw_text: str) -> SourceLocationMap:
        """Extract source locations from parsed HloInstr model fields.

        Returns all instructions that carry a non-``None`` ``source_file``.
        The *raw_text* parameter is accepted but unused — model fields take
        precedence over any text-level extraction.
        """
        return extract_from_model(module)
