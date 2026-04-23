"""Shared primitives for the jax-perf focus command."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sigma.jax_perf.schema import ShapeDict

if TYPE_CHECKING:
    from sigma.hlo_analysis import SourceLocationMap
    from sigma.hlo_analysis.perf import InstructionProfile
    from sigma.hlo_grammar import HloInstr, HloShape

TRIVIAL_FLOP_PCT = 0.01


def shape_str_from_dict(shape: ShapeDict) -> str:
    """Compact shape string from a dict representation."""
    dtype = shape.get("dtype", "?")
    dims = shape.get("dims", [])
    return f"{dtype}[{','.join(str(d) for d in dims)}]" if dims else dtype


def shape_to_dict(shape: HloShape) -> ShapeDict:
    """Convert an HloShape to a simple dict."""
    d: ShapeDict = {"dtype": shape.dtype, "dims": list(shape.dims)}
    if shape.layout is not None:
        d["layout"] = list(shape.layout)
    if shape.memory_space is not None:
        d["memory_space"] = shape.memory_space
    return d


def get_source_loc(
    inst_name: str,
    locations: SourceLocationMap,
    inst: HloInstr,
) -> tuple[str | None, int | None]:
    """Get (source_file, source_line) for an instruction."""
    loc = locations.get(inst_name)
    return (loc.file if loc else inst.source_file, loc.line if loc else inst.source_line)


def ip_cost(
    ip_map: dict[str, InstructionProfile],
    name: str,
) -> tuple[int, int, int]:
    """Return (flops, read_bytes, written_bytes) for name from the profile map."""
    ip = ip_map.get(name)
    if ip is None:
        return 0, 0, 0
    return ip.flops.flops, ip.memory.read_bytes, ip.memory.written_bytes
