"""Extract HLO opcode tokens from hlo_opcode.h via X-macro parsing."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


_V_ENTRY_RE = re.compile(r'V\(\s*k\w+\s*,\s*"([^"]+)"')
_TOKEN_RE = re.compile(r"^[a-z][a-z0-9-]*$")


def _find_macro_block(text: str) -> str:
    """Locate the HLO_OPCODE_LIST #define block and return its full body."""
    lines = text.splitlines()
    block_lines: list[str] = []
    in_block = False

    for line in lines:
        if not in_block:
            if line.lstrip().startswith("#define") and "HLO_OPCODE_LIST" in line:
                in_block = True
                block_lines.append(line)
                if not line.rstrip().endswith("\\"):
                    break
        else:
            block_lines.append(line)
            if not line.rstrip().endswith("\\"):
                break

    if not block_lines:
        msg = "Could not find HLO_OPCODE_LIST macro in hlo_opcode.h"
        raise ValueError(msg)

    return "\n".join(block_lines)


def extract_opcodes(repo_dir: Path) -> list[str]:
    """Extract opcode text tokens from hlo_opcode.h.

    Raises
    ------
        ValueError: If the header file is missing, no opcodes are found,
            or token validation fails.
    """
    header_path = repo_dir / "xla" / "hlo" / "ir" / "hlo_opcode.h"
    if not header_path.exists():
        msg = f"Header file not found: {header_path}"
        raise ValueError(msg)

    text = header_path.read_text(encoding="utf-8")
    macro_block = _find_macro_block(text)
    tokens = _V_ENTRY_RE.findall(macro_block)

    if not tokens:
        msg = "No opcodes extracted from macro block"
        raise ValueError(msg)

    for tok in tokens:
        if not _TOKEN_RE.match(tok):
            msg = f"Invalid opcode token format: {tok}"
            raise ValueError(msg)

    if len(tokens) != len(set(tokens)):
        msg = "Duplicate opcode tokens"
        raise ValueError(msg)

    return sorted(tokens)
