"""Shared type for metadata extracted from HLO text before grammar parsing.

This module exists to break a circular dependency: ``_parse.py`` builds
``PreExtracted`` during text preparation and ``_hlo.py`` consumes it during
tree-to-model conversion.  Neither module owns it — it lives here so both
can import it without importing each other.
"""

from __future__ import annotations

import types
from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from sigma.hlo_grammar._models._attrs import InputOutputAlias, OperandAlias

# Immutable empty mappings used as NamedTuple defaults so no mutable dict
# is shared across instances.
_EMPTY_STR_TUPLE_MAP: Mapping[str, tuple[str, ...]] = types.MappingProxyType({})
_EMPTY_ALIAS_MAP: Mapping[str, tuple[OperandAlias, ...]] = types.MappingProxyType({})
_EMPTY_SOURCE_LOC_MAP: Mapping[str, tuple[str, int]] = types.MappingProxyType({})


class PreExtracted(NamedTuple):
    """Metadata extracted from HLO text before parsing (threaded to the model)."""

    is_scheduled: bool = False
    input_output_alias: tuple[InputOutputAlias, ...] = ()
    control_predecessors: Mapping[str, tuple[str, ...]] = _EMPTY_STR_TUPLE_MAP
    operand_aliasing: Mapping[str, tuple[OperandAlias, ...]] = _EMPTY_ALIAS_MAP
    source_locations: Mapping[str, tuple[str, int]] = _EMPTY_SOURCE_LOC_MAP
