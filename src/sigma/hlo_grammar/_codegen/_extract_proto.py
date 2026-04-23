"""Extract PrimitiveType enum values from xla_data.proto."""

from __future__ import annotations

from pathlib import Path

from proto_schema_parser import Parser as ProtoParser
from proto_schema_parser.ast import Enum, EnumValue

# Enum values to exclude from the extracted primitive types.
_EXCLUDED: frozenset[str] = frozenset({
    "PRIMITIVE_TYPE_INVALID",
    "TUPLE",
    "OPAQUE_TYPE",
})

# Relative path from the XLA repo root to the proto file.
_PROTO_REL_PATH = Path("xla") / "xla_data.proto"


def extract_primitives(repo_dir: Path) -> list[str]:
    """Parse xla_data.proto and return sorted, lowercased PrimitiveType names.

    Args:
        repo_dir: Path to the root of the openxla/xla repository clone.

    Returns
    -------
        A sorted list of unique, lowercased primitive type name strings,
        excluding PRIMITIVE_TYPE_INVALID, TUPLE, and OPAQUE_TYPE.

    Raises
    ------
        ValueError: If PrimitiveType enum is not found, no types are
            extracted, or duplicate types are detected.
    """
    proto_path = repo_dir / _PROTO_REL_PATH
    proto_text = proto_path.read_text(encoding="utf-8")

    parser = ProtoParser()
    proto_ast = parser.parse(proto_text)

    primitive_enum: Enum | None = next(
        (
            element
            for element in proto_ast.file_elements
            if isinstance(element, Enum) and element.name == "PrimitiveType"
        ),
        None,
    )
    if primitive_enum is None:
        msg = "PrimitiveType enum not found in proto file"
        raise ValueError(msg)

    # Collect enum value names, filtering exclusions and lowercasing.
    names: list[str] = []
    for entry in primitive_enum.elements:
        if not isinstance(entry, EnumValue):
            continue
        if entry.name in _EXCLUDED:
            continue
        names.append(entry.name.lower())

    if not names:
        msg = "No primitive types extracted"
        raise ValueError(msg)

    names.sort()

    seen: set[str] = set()
    for name in names:
        if name in seen:
            msg = f"Duplicate primitive type: {name}"
            raise ValueError(msg)
        seen.add(name)

    return names
