"""Cached Lark parsers for HLO and MLIR grammars."""

from __future__ import annotations

import importlib.resources
from functools import cache

from lark import Lark


def _load_grammar(filename: str) -> str:
    """Load grammar text from package data."""
    ref = importlib.resources.files("sigma.hlo_grammar._parsing") / filename
    return ref.read_text(encoding="utf-8")


@cache
def hlo_parser() -> Lark:
    """Return a compiled Lark parser for HLO text format (cached after first call)."""
    return Lark(_load_grammar("hlo.ebnf"), parser="earley")


@cache
def mlir_parser() -> Lark:
    """Return a compiled Lark parser for StableHLO/MLIR text format (cached after first call)."""
    return Lark(_load_grammar("mlir.ebnf"), parser="earley")
