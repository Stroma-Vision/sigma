"""Extract StableHLO operation names from tablegen definitions."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

# Matches: StableHLO_Op<"name"  or  StableHLO_UnaryElementwiseOp<"name"  etc.
_OP_NAME_RE = re.compile(r'StableHLO_\w*Op\w*<"([^"]+)"')


def extract_stablehlo_ops(repo_dir: Path) -> list[str]:
    """Extract StableHLO op names from the ODS tablegen file.

    Args:
        repo_dir: Path to the openxla/stablehlo repo clone.

    Returns
    -------
        Sorted list of op name strings (e.g. ``["abs", "add", "after_all", ...]``).

    Raises
    ------
        ValueError: If the tablegen file is missing or no ops are found.
    """
    td_path = repo_dir / "stablehlo" / "dialect" / "StablehloOps.td"
    if not td_path.exists():
        msg = f"StablehloOps.td not found: {td_path}"
        raise ValueError(msg)

    text = td_path.read_text(encoding="utf-8")
    ops = sorted(set(_OP_NAME_RE.findall(text)))

    if not ops:
        msg = "No StableHLO ops extracted from tablegen"
        raise ValueError(msg)

    return ops
