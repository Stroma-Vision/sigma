"""Mechanical fact extraction from HLO subgraphs for jax-perf focus."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from sigma.jax_perf.schema import FocusFact, FocusNeighbor

if TYPE_CHECKING:
    from sigma.hlo_grammar import HloInstr

_MIN_LAYOUT_OPERANDS = 2
_MIN_RANK_FOR_ROW_COL = 2
_MIN_TRANSPOSE_SWAP = 2

_FactAdder = Callable[[FocusFact], None]


def _facts_copy_before_dot(target_instrs: list[HloInstr], upstream: list[FocusNeighbor], add: _FactAdder) -> None:
    """Check for copy ops in upstream that feed into dots."""
    dot_names = {i.name for i in target_instrs if str(i.opcode) == "dot"}
    for nb in upstream:
        if nb.opcode == "copy" and nb.feeds_into and nb.feeds_into in dot_names:
            add(
                FocusFact(
                    kind="copy_before_dot",
                    instruction=nb.name,
                    note="copy with identical shape before dot -- may be eliminable",
                )
            )


def _facts_dtype(target_instrs: list[HloInstr], add: _FactAdder) -> None:
    """Check dtype uniformity."""
    dtypes = {i.shape.dtype for i in target_instrs if not i.shape.is_tuple and not i.shape.is_token}
    if dtypes == {"f32"}:
        add(FocusFact(kind="dtype", value="f32", note="f32 throughout (bf16 would halve compute on GPU)"))
    elif dtypes == {"bf16"}:
        add(FocusFact(kind="dtype", value="bf16", note="bf16 throughout -- efficient for GPU tensor cores"))
    elif len(dtypes) > 1:
        joined = ", ".join(sorted(dtypes))
        add(FocusFact(kind="dtype", value=joined, note=f"mixed dtypes: {joined} -- implicit casts may occur"))


def _layout_human_readable(layout: tuple[int, ...]) -> str:
    """Return a human-readable interpretation of a layout tuple."""
    if len(layout) == _MIN_RANK_FOR_ROW_COL:
        if layout[-1] == len(layout) - 1:
            return "row-major"
        if layout[-1] == 0:
            return "column-major"
    minor = layout[-1] if layout else None
    return f"dim {minor} is contiguous" if minor is not None else "unknown"


def _is_dim_contiguous(layout: tuple[int, ...] | None, dim: int) -> bool | None:
    """Check whether *dim* is the minor (contiguous) dimension in *layout*.

    Returns ``None`` when layout information is unavailable.
    """
    return None if layout is None or not layout else layout[-1] == dim


def _check_contraction_axis(
    inst_name: str,
    side: str,
    contracting_dims: tuple[int, ...],
    operand_layout: tuple[int, ...],
    add: _FactAdder,
) -> None:
    """Emit contraction axis facts for one operand side (LHS or RHS)."""
    for cdim in contracting_dims:
        contiguous = _is_dim_contiguous(operand_layout, cdim)
        if contiguous is True:
            add(
                FocusFact(
                    kind="contraction_on_minor_axis",
                    instruction=inst_name,
                    note=f"{side} contraction dim {cdim} is contiguous (minor axis) -- efficient streaming",
                    value=f"{side.lower()}_dim={cdim}",
                )
            )
        elif contiguous is False:
            add(
                FocusFact(
                    kind="contraction_on_major_axis",
                    instruction=inst_name,
                    note=f"{side} contraction dim {cdim} is strided (major axis) -- may waste cache lines",
                    value=f"{side.lower()}_dim={cdim}",
                )
            )


def _facts_layout_dot(inst: HloInstr, imap: dict[str, HloInstr], add: _FactAdder) -> None:
    """Layout facts for a single dot instruction."""
    # Operand layout match/mismatch
    layouts: list[tuple[int, ...] | None] = [inst.shape.layout]
    for op_name in inst.operand_names:
        op = imap.get(op_name)
        if op is not None:
            layouts.append(op.shape.layout)
    non_none = [la for la in layouts if la is not None]
    if len(non_none) >= _MIN_LAYOUT_OPERANDS:
        if len(set(non_none)) == 1:
            layout_str = str(list(non_none[0]))
            add(
                FocusFact(
                    kind="layout_match",
                    instruction=inst.name,
                    note=f"all operands share layout {layout_str} -- no layout conversion overhead",
                )
            )
        else:
            add(
                FocusFact(
                    kind="layout_mismatch",
                    instruction=inst.name,
                    note="dot operands have different layouts -- layout conversion may add overhead",
                )
            )

    # Contraction axis analysis
    lhs_contracting = inst.get_int_tuple("lhs_contracting_dims")
    rhs_contracting = inst.get_int_tuple("rhs_contracting_dims")
    if lhs_contracting and inst.operand_names:
        lhs_op = imap.get(inst.operand_names[0])
        if lhs_op is not None and lhs_op.shape.layout is not None:
            _check_contraction_axis(inst.name, "LHS", lhs_contracting, lhs_op.shape.layout, add)
    if rhs_contracting and len(inst.operand_names) >= 2:  # noqa: PLR2004
        rhs_op = imap.get(inst.operand_names[1])
        if rhs_op is not None and rhs_op.shape.layout is not None:
            _check_contraction_axis(inst.name, "RHS", rhs_contracting, rhs_op.shape.layout, add)


def _facts_layout_convolution(inst: HloInstr, imap: dict[str, HloInstr], add: _FactAdder) -> None:
    """Layout facts for a convolution instruction."""
    from sigma import hlo_grammar  # noqa: PLC0415

    if not isinstance(inst, hlo_grammar.ConvolutionInstr):
        return

    dn = inst.dim_numbers
    if dn is None:
        return

    # Report layout info for input, kernel, output
    parts: list[str] = []
    if len(inst.operand_names) >= 1:
        inp = imap.get(inst.operand_names[0])
        if inp is not None and inp.shape.layout is not None:
            parts.append(f"input layout {list(inp.shape.layout)}")
            # Check if spatial dims are contiguous (occupy the lowest/rightmost layout positions)
            spatial_dims = set(dn.input_spatial)
            minor = inp.shape.layout[-1]
            if minor in spatial_dims:
                parts.append("spatial contiguous")
            else:
                add(
                    FocusFact(
                        kind="non_contiguous_spatial",
                        instruction=inst.name,
                        note="input spatial dimensions are not contiguous in memory -- may cause strided access",
                    )
                )
    if len(inst.operand_names) >= _MIN_LAYOUT_OPERANDS:
        kernel = imap.get(inst.operand_names[1])
        if kernel is not None and kernel.shape.layout is not None:
            parts.append(f"kernel layout {list(kernel.shape.layout)}")
    if inst.shape.layout is not None:
        parts.append(f"output layout {list(inst.shape.layout)}")

    if parts:
        add(
            FocusFact(
                kind="conv_layout",
                instruction=inst.name,
                note=f"convolution: {'; '.join(parts)}",
            )
        )


def _facts_layout_gather(inst: HloInstr, imap: dict[str, HloInstr], add: _FactAdder) -> None:
    """Layout facts for a gather instruction."""
    from sigma import hlo_grammar  # noqa: PLC0415

    if not isinstance(inst, hlo_grammar.GatherInstr):
        return

    # Check if start_index_map produces non-contiguous access
    sim = inst.start_index_map
    if not sim:
        return

    if len(inst.operand_names) >= 1:
        src = imap.get(inst.operand_names[0])
        if src is not None and src.shape.layout is not None:
            minor = src.shape.layout[-1]
            # If none of the indexed dims are the minor dim, access is non-contiguous
            if minor not in sim:
                add(
                    FocusFact(
                        kind="non_contiguous_gather",
                        instruction=inst.name,
                        note=(
                            f"gather indexes dims {list(sim)} but contiguous dim is {minor} "
                            "-- non-contiguous memory access pattern"
                        ),
                    )
                )


def _facts_layout_transpose(inst: HloInstr, add: _FactAdder) -> None:
    """Layout facts for a transpose instruction."""
    from sigma import hlo_grammar  # noqa: PLC0415

    if not isinstance(inst, hlo_grammar.TransposeInstr):
        return

    perm = inst.dimensions
    if not perm:
        return

    identity = tuple(range(len(perm)))
    if perm == identity:
        add(
            FocusFact(
                kind="transpose_noop",
                instruction=inst.name,
                note=f"transpose permutation {list(perm)} is identity -- logical reinterpretation only, no data movement",
            )
        )
    else:
        # Check if it's just swapping two dims (common case)
        swapped = sum(p != i for i, p in enumerate(perm))
        note = f"transpose permutation {list(perm)} -- requires physical data movement"
        if swapped == _MIN_TRANSPOSE_SWAP:
            a, b = (i for i, p in enumerate(perm) if p != i)
            note = f"transpose swaps dims {a} and {b} (permutation {list(perm)}) -- requires physical data movement"
        add(
            FocusFact(
                kind="transpose_data_movement",
                instruction=inst.name,
                note=note,
            )
        )


def _facts_layout_copy(inst: HloInstr, imap: dict[str, HloInstr], add: _FactAdder) -> None:
    """Layout facts for a copy instruction — detect layout conversion copies."""
    if str(inst.opcode) != "copy":
        return

    if not inst.operand_names:
        return

    src = imap.get(inst.operand_names[0])
    if src is None:
        return

    src_layout = src.shape.layout
    dst_layout = inst.shape.layout
    if src_layout is not None and dst_layout is not None and src_layout != dst_layout:
        add(
            FocusFact(
                kind="layout_conversion_copy",
                instruction=inst.name,
                note=(
                    f"copy converts layout {list(src_layout)} ({_layout_human_readable(src_layout)}) "
                    f"to {list(dst_layout)} ({_layout_human_readable(dst_layout)}) "
                    "-- XLA layout conversion"
                ),
                value=f"{list(src_layout)} -> {list(dst_layout)}",
            )
        )
    elif src_layout is not None and dst_layout is not None:
        add(
            FocusFact(
                kind="copy_same_layout",
                instruction=inst.name,
                note=f"copy with identical layout {list(src_layout)} -- may be eliminable",
            )
        )


def _facts_layout_reduce(inst: HloInstr, imap: dict[str, HloInstr], add: _FactAdder) -> None:
    """Layout facts for a reduce instruction."""
    from sigma import hlo_grammar  # noqa: PLC0415

    if not isinstance(inst, hlo_grammar.ReduceInstr):
        return

    reduce_dims = inst.dimensions
    if not reduce_dims:
        return

    if not inst.operand_names:
        return

    src = imap.get(inst.operand_names[0])
    if src is None or src.shape.layout is None:
        return

    minor = src.shape.layout[-1]
    for rdim in reduce_dims:
        if rdim == minor:
            add(
                FocusFact(
                    kind="contiguous_reduction",
                    instruction=inst.name,
                    note=f"reduction along dim {rdim} which is contiguous (minor axis) -- efficient sequential access",
                    value=f"dim={rdim}",
                )
            )
        else:
            add(
                FocusFact(
                    kind="strided_reduction",
                    instruction=inst.name,
                    note=f"reduction along dim {rdim} which is strided (not minor axis {minor}) -- poor cache utilization",
                    value=f"dim={rdim}",
                )
            )


def _facts_layout(target_instrs: list[HloInstr], imap: dict[str, HloInstr], add: _FactAdder) -> None:
    """Layout analysis for memory-bound ops: dot, convolution, gather, transpose, copy, reduce."""
    for inst in target_instrs:
        opcode = str(inst.opcode)
        if opcode == "convolution":
            _facts_layout_convolution(inst, imap, add)
        elif opcode == "copy":
            _facts_layout_copy(inst, imap, add)
        elif opcode == "dot":
            _facts_layout_dot(inst, imap, add)
        elif opcode == "gather":
            _facts_layout_gather(inst, imap, add)
        elif opcode == "reduce":
            _facts_layout_reduce(inst, imap, add)
        elif opcode == "transpose":
            _facts_layout_transpose(inst, add)
    # Per-operand layout display for all target instructions with layout info
    for inst in target_instrs:
        if inst.shape.layout is not None:
            add(
                FocusFact(
                    kind="operand_layout",
                    instruction=inst.name,
                    note=f"layout {list(inst.shape.layout)} ({_layout_human_readable(inst.shape.layout)})",
                    value=str(list(inst.shape.layout)),
                )
            )


def _facts_downstream_fusion(downstream: list[FocusNeighbor], add: _FactAdder) -> None:
    """Check for fusion kinds on downstream."""
    for nb in downstream:
        if nb.kind is not None:
            note_parts = [f"{nb.name} is a {nb.kind} fusion"]
            if nb.inner_op_count is not None:
                note_parts.append(f"with {nb.inner_op_count} inner ops")
            add(FocusFact(kind="downstream_fusion", instruction=nb.name, note=" ".join(note_parts)))


def extract_facts(
    target_instrs: list[HloInstr],
    upstream: list[FocusNeighbor],
    downstream: list[FocusNeighbor],
    imap: dict[str, HloInstr],
) -> list[FocusFact]:
    """Extract mechanical observations about the HLO subgraph (deduplicated)."""
    facts: list[FocusFact] = []
    seen: set[tuple[str, str]] = set()

    def add(fact: FocusFact) -> None:
        key = (fact.kind, fact.note)
        if key not in seen:
            seen.add(key)
            facts.append(fact)

    _facts_copy_before_dot(target_instrs, upstream, add)
    _facts_dtype(target_instrs, add)
    _facts_layout(target_instrs, imap, add)
    _facts_downstream_fusion(downstream, add)
    return facts
