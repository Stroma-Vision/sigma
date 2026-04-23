"""Shared data models for HLO analysis.

Contains pure-HLO types used across hlo_analysis submodules: source
location mapping, computation/instruction lookup maps, and the parsed
HLO extraction container.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from sigma.hlo_grammar import HloComp, HloInstr

if TYPE_CHECKING:
    from sigma.hlo_grammar import HloMod


@dataclass(frozen=True, slots=True)
class SourceLocation:
    """A source file + line extracted from HLO metadata."""

    file: str
    line: int
    column: int | None = None
    function: str | None = None

    @override
    def __str__(self) -> str:
        base = f"{self.file}:{self.line}"
        if self.column is not None:
            base += f":{self.column}"
        if self.function:
            base = f"{self.function}@{base}"
        return base


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Result of extracting HLO from an upstream compiler (e.g. JAX).

    Holds pre-optimization (StableHLO/MLIR) and post-optimization
    (compiled HLO) text plus their parsed modules.  The fields are
    optional because a given extraction path may only produce one of
    the two, and parsing may fail independently for each.
    """

    function_name: str
    pre_opt_text: str | None = None
    post_opt_text: str | None = None
    pre_opt_module: HloMod | None = None
    post_opt_module: HloMod | None = None
    pre_opt_parse_error: str | None = None
    post_opt_parse_error: str | None = None

    def best_module_and_text(self) -> tuple[HloMod, str] | None:
        """Return ``(module, raw_text)`` preferring post-opt over pre-opt.

        Selects the post-optimization module when it parsed successfully,
        falling back to pre-optimization.  Returns ``None`` when neither
        module is available or when the selected module has no corresponding
        raw text (which would make source-location extraction impossible).

        Returns
        -------
        tuple[HloMod, str] | None
            ``(module, raw_text)`` pair, or ``None`` if no usable module
            exists.
        """
        if self.post_opt_module is not None:
            text = self.post_opt_text
            if text is not None:
                return self.post_opt_module, text
        if self.pre_opt_module is not None:
            text = self.pre_opt_text
            if text is not None:
                return self.pre_opt_module, text
        return None


#: Instruction name → source location mapping.
type SourceLocationMap = dict[str, SourceLocation]

#: Instruction name → the ``instruction_map`` of its parent computation.
type InstrCompMap = dict[str, dict[str, HloInstr]]

#: Computation name → computation object.
type CompMap = dict[str, HloComp]
