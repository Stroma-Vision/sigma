"""Generate Opcode enum and typed instruction subclasses from opcode_attrs.toml."""

from __future__ import annotations

import tomllib
from itertools import starmap
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

# Mapping from TOML type names to Python type annotations and defaults.
_TYPE_MAP: dict[str, tuple[str, str, str]] = {
    # required_type, required_default, optional_type
    "int": ("int", "0", "int | None"),
    "bool": ("bool", "False", "bool | None"),
    "string": ("str", '""', "str | None"),
    "int_tuple": ("tuple[int, ...]", "()", "tuple[int, ...] | None"),
    "computation_ref": ("str", '""', "str | None"),
    "float": ("float", "0.0", "float | None"),
    # Structured types from _attrs.py
    "CompareDirection": ("CompareDirection", "CompareDirection.EQ", "CompareDirection | None"),
    "CompareType": ("CompareType", "CompareType.SIGNED", "CompareType | None"),
    "FftType": ("FftType", "FftType.FFT", "FftType | None"),
    "FusionKind": ("FusionKind", "FusionKind.K_LOOP", "FusionKind | None"),
    "RngDistribution": (
        "RngDistribution",
        "RngDistribution.RNG_UNIFORM",
        "RngDistribution | None",
    ),
    "RngAlgorithm": ("RngAlgorithm", "RngAlgorithm.DEFAULT", "RngAlgorithm | None"),
    "Transpose": ("Transpose", "Transpose.NO_TRANSPOSE", "Transpose | None"),
    "PaddingConfig": ("PaddingConfig", "PaddingConfig(dims=())", "PaddingConfig | None"),
    "ConvDimNumbers": (
        "ConvDimNumbers",
        "ConvDimNumbers(0, 0, (), 0, 0, (), 0, 0, ())",
        "ConvDimNumbers | None",
    ),
    "WindowConfig": ("WindowConfig", "WindowConfig(dims=())", "WindowConfig | None"),
}


def _to_class_field(attr_name: str, attr_spec: dict[str, str]) -> str:
    """Return one dataclass field line for an attribute."""
    type_key = attr_spec["type"]
    optional = attr_spec.get("optional", False)

    if type_key not in _TYPE_MAP:
        msg = f"Unknown type {type_key!r} for attribute {attr_name!r}"
        raise ValueError(msg)

    req_type, req_default, opt_type = _TYPE_MAP[type_key]

    if optional:
        return f"    {attr_name}: {opt_type} = None"
    return f"    {attr_name}: {req_type} = {req_default}"


def _opcode_to_enum_name(opcode_key: str) -> str:
    """Convert a kebab-case opcode key to UPPER_SNAKE enum member name.

    E.g., ``"get-tuple-element"`` -> ``"GET_TUPLE_ELEMENT"``.
    """
    return opcode_key.replace("-", "_").upper()


def generate_opcode_enum(toml_path: Path) -> str:
    """Read *toml_path* and return generated Python source for the Opcode enum."""
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))

    lines: list[str] = [
        '"""Generated Opcode enum -- DO NOT EDIT."""',
        "",
        "from sigma.hlo_grammar._models._compat import KebabCaseStrEnum, auto",
        "",
        "",
        "class Opcode(KebabCaseStrEnum):",
        '    """HLO opcode enum."""',
        "",
        "    __slots__: tuple[()] = ()",
        "",
    ]

    for opcode_key in data:
        if opcode_key.startswith("_"):
            continue
        enum_name = _opcode_to_enum_name(opcode_key)
        lines.append(f"    {enum_name} = auto()")

    lines.append("")

    return "\n".join(lines)


def _emit_leaf_class(
    lines: list[str],
    opcode_key: str,
    opcode_spec: dict,
    cat_class_lookup: dict[str, str],
) -> None:
    """Emit a single leaf class definition into *lines*."""
    class_name: str = opcode_spec["class"]
    attrs: dict[str, dict[str, str]] = opcode_spec.get("attrs", {})
    category_key: str | None = opcode_spec.get("category")

    parent_class = cat_class_lookup.get(category_key, "HloInstr") if category_key else "HloInstr"

    lines.extend((
        "",
        "",
        "@dataclass(frozen=True, slots=True)",
        f"class {class_name}({parent_class}):",
        f'    """Instruction for ``{opcode_key}`` opcode."""',
    ))

    if not attrs:
        return

    lines.append("")
    required = [(n, s) for n, s in attrs.items() if not s.get("optional", False)]
    optional = [(n, s) for n, s in attrs.items() if s.get("optional", False)]
    lines.extend(starmap(_to_class_field, required))
    lines.extend(starmap(_to_class_field, optional))


def _emit_overloads(lines: list[str], class_entries: list[tuple[str, str]]) -> None:
    """Emit OPCODE_CLASS_MAP and overloaded ``opcode_to_instr``."""
    lines.extend((
        "",
        "",
        "OPCODE_CLASS_MAP: Final[dict[Opcode, type[HloInstr]]] = {",
    ))
    for opcode_key, class_name in class_entries:
        enum_name = _opcode_to_enum_name(opcode_key)
        lines.append(f"    Opcode.{enum_name}: {class_name},")
    lines.extend(("}", "", ""))

    for opcode_key, class_name in class_entries:
        enum_name = _opcode_to_enum_name(opcode_key)
        lines.extend((
            "@overload",
            f"def opcode_to_instr(opcode: Literal[Opcode.{enum_name}]) -> type[{class_name}]: ...",
        ))

    lines.extend((
        "@overload",
        "def opcode_to_instr(opcode: Opcode) -> type[HloInstr]: ...",
        "def opcode_to_instr(opcode: Opcode) -> type[HloInstr]:",
        '    """Return the subclass for an opcode, or base HloInstr if unknown."""',
        "    return OPCODE_CLASS_MAP.get(opcode, HloInstr)",
        "",
    ))


def generate_instruction_types(toml_path: Path) -> str:
    """Read *toml_path* and return generated Python source with typed subclasses."""
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))

    categories: dict[str, str] = data.get("_categories", {})

    lines: list[str] = [
        '"""Generated typed instruction subclasses -- DO NOT EDIT.',
        "",
        "Generated from opcode_attrs.toml by extract_attrs.py.",
        '"""',
        "",
        "from dataclasses import dataclass",
        "from typing import Final, Literal, overload",
        "",
        "from sigma.hlo_grammar._models._base import HloInstr",
        "from sigma.hlo_grammar._models._opcode import Opcode",
    ]

    # Detect structured types used across all opcodes and emit import if needed.
    primitive_type_keys = {"int", "bool", "string", "int_tuple", "computation_ref", "float"}
    used_structured: set[str] = set()
    for opcode_key, opcode_spec in data.items():
        if opcode_key.startswith("_"):
            continue
        for attr_spec in opcode_spec.get("attrs", {}).values():
            type_key = attr_spec.get("type", "")
            if type_key in _TYPE_MAP and type_key not in primitive_type_keys:
                used_structured.add(type_key)

    if used_structured:
        sorted_types = sorted(used_structured)
        lines.extend(("", "from sigma.hlo_grammar._models._attrs import ("))
        lines.extend(f"    {t}," for t in sorted_types)
        lines.append(")")

    cat_class_names: list[str] = []
    for cat_key, cat_class_name in categories.items():
        cat_class_names.append(cat_class_name)
        lines.extend((
            "",
            "",
            "@dataclass(frozen=True, slots=True)",
            f"class {cat_class_name}(HloInstr):",
            f'    """Category base class for {cat_key.replace("_", " ")} instructions."""',
        ))

    cat_class_lookup: dict[str, str] = dict(categories)
    class_entries: list[tuple[str, str]] = []

    for opcode_key, opcode_spec in data.items():
        if opcode_key.startswith("_"):
            continue
        class_entries.append((opcode_key, opcode_spec["class"]))
        _emit_leaf_class(lines, opcode_key, opcode_spec, cat_class_lookup)

    _emit_overloads(lines, class_entries)

    # Emit __all__ so `from ... import *` exports only public names.
    all_names = sorted(cat_class_names + [cn for _, cn in class_entries] + ["OPCODE_CLASS_MAP", "opcode_to_instr"])
    lines.extend(("", "__all__ = ["))
    lines.extend(f'    "{name}",' for name in all_names)
    lines.extend(("]", ""))

    return "\n".join(lines)
