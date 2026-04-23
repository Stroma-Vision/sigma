"""Parsing subpackage — grammar loading, tree conversion, and public parse API."""

from __future__ import annotations

from sigma.hlo_grammar._parsing._hlo import hlo_tree_to_module
from sigma.hlo_grammar._parsing._mlir import mlir_tree_to_module
from sigma.hlo_grammar._parsing._parse import parse_hlo, parse_mlir

__all__ = ["hlo_tree_to_module", "mlir_tree_to_module", "parse_hlo", "parse_mlir"]
