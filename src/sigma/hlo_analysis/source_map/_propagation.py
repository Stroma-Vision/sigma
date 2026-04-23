"""Convergence helpers for propagating source locations across the HLO graph.

Provides fixpoint iteration to infer locations from operands and propagate
them from caller instructions into called computations.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from sigma.hlo_analysis._types import CompMap, SourceLocation, SourceLocationMap
from sigma.hlo_grammar import HloMod


def _fixpoint(step: Callable[[], bool], max_iters: int) -> int:
    """Run *step* until it returns False (no change) or *max_iters* reached.

    Returns the number of iterations executed.
    """
    return next((i for i in range(max_iters) if not step()), max_iters)


def infer_from_operands(module: HloMod, locations: SourceLocationMap) -> SourceLocationMap:
    """Infer source locations for unmapped instructions from their mapped operands.

    When an instruction has no source location but at least one operand does,
    assign the location of the operand that contributes the most occurrences
    (majority vote).  Particularly useful for fusion callers whose metadata
    was dropped by the XLA optimizer.

    Returns a new :class:`SourceLocationMap` with inferred entries added.
    Iterates until convergence with a guard of ``max(100, instruction_count)``
    rounds to prevent pathological loops.
    """
    all_instructions = list(module.all_instructions)
    max_iters = max(100, len(all_instructions))
    loc: SourceLocationMap = dict(locations)

    def step() -> bool:
        changed = False
        for inst in all_instructions:
            if inst.name in loc:
                continue
            votes: Counter[tuple[str, int]] = Counter()
            loc_by_key: dict[tuple[str, int], SourceLocation] = {}
            for op_name in inst.operand_names:
                if (entry := loc.get(op_name)) is not None:
                    key = (entry.file, entry.line)
                    votes[key] += 1
                    loc_by_key[key] = entry
            if votes:
                winner_key = votes.most_common(1)[0][0]
                loc[inst.name] = loc_by_key[winner_key]
                changed = True
        return changed

    _ = _fixpoint(step, max_iters)
    return loc


def propagate_to_called_computations(module: HloMod, locations: SourceLocationMap) -> SourceLocationMap:
    """Propagate source locations from caller instructions into called computations.

    When a ``fusion``, ``reduce``, ``reduce-window``, ``scatter``, ``while``,
    or similar instruction has a source location, all instructions inside the
    called computation(s) that lack their own location inherit the caller's.

    This is sound because the body computation was generated from the same
    user-level source expression as the caller instruction.

    Returns a new :class:`SourceLocationMap` with propagated entries added.
    Iterates until convergence with a guard of ``max(50, number_of_computations)``
    rounds to prevent pathological loops.
    """
    comp_map: CompMap = module.computation_map
    max_iters = max(50, len(comp_map))
    loc: SourceLocationMap = dict(locations)

    def step() -> bool:
        changed = False
        for inst in module.all_instructions:
            caller_loc = loc.get(inst.name)
            if caller_loc is None:
                continue
            for comp_name in inst.computation_refs.values():
                comp = comp_map.get(comp_name)
                if comp is None:
                    continue
                for inner in comp.instructions:
                    if inner.name not in loc:
                        loc[inner.name] = caller_loc
                        changed = True
        return changed

    _ = _fixpoint(step, max_iters)
    return loc
