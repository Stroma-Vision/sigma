"""Cross-cutting graph-walk utilities for HLO pattern detection.

These helpers probe the HLO dependency graph for structural properties
and are used by multiple pattern-family detector modules.
"""

from __future__ import annotations

from collections import deque

from sigma.hlo_analysis.graph import DependencyGraph
from sigma.hlo_grammar import (
    ElementwiseBinaryInstr,
    ElementwiseTernaryInstr,
    ElementwiseUnaryInstr,
    HloInstr,
    Opcode,
)

# Opcodes that pass data through without meaningful compute — allowed to
# intervene between pattern stages without breaking the match.
PASSTHROUGH_OPCODES: frozenset[Opcode] = frozenset({
    Opcode.RESHAPE,
    Opcode.TRANSPOSE,
    Opcode.BITCAST,
    Opcode.BROADCAST,
    Opcode.COPY,
    Opcode.CONVERT,
    Opcode.GET_TUPLE_ELEMENT,
})

# Opcodes considered "compute" — if unclaimed, they appear in
# unmatched_compute_ops.
COMPUTE_OPCODES: frozenset[Opcode] = frozenset({
    Opcode.DOT,
    Opcode.CONVOLUTION,
    Opcode.REDUCE,
    Opcode.REDUCE_WINDOW,
    Opcode.ADD,
    Opcode.SUBTRACT,
    Opcode.MULTIPLY,
    Opcode.DIVIDE,
    Opcode.EXPONENTIAL,
    Opcode.TANH,
    Opcode.ERF,
    Opcode.LOGISTIC,
    Opcode.RSQRT,
    Opcode.SQRT,
    Opcode.POWER,
    Opcode.MAXIMUM,
    Opcode.MINIMUM,
    Opcode.NEGATE,
    Opcode.LOG,
    Opcode.COMPARE,
    Opcode.SELECT,
    Opcode.CLAMP,
    Opcode.ABS,
    Opcode.FUSION,
    Opcode.CUSTOM_CALL,
})


def is_elementwise(instr: HloInstr) -> bool:
    return isinstance(instr, (ElementwiseUnaryInstr, ElementwiseBinaryInstr, ElementwiseTernaryInstr))


def skip_passthrough(
    name: str,
    adjacency: dict[str, tuple[str, ...]],
    instr_map: dict[str, HloInstr],
    max_hops: int = 3,
) -> list[tuple[str, int]]:
    """Walk *adjacency* from *name*, skipping passthrough ops. Returns (name, hops) pairs."""
    results: list[tuple[str, int]] = []
    frontier: list[tuple[str, int]] = [(name, 0)]
    visited: set[str] = set()
    while frontier:
        cur, hops = frontier.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for neighbor in adjacency.get(cur, ()):
            inst = instr_map.get(neighbor)
            if inst is None:
                continue
            if inst.opcode in PASSTHROUGH_OPCODES and hops + 1 < max_hops:
                frontier.append((neighbor, hops + 1))
            results.append((neighbor, hops + 1))
    return results


def _bfs_passthrough(
    queue: deque[str], parent: dict[str, str | None], end: str, graph: DependencyGraph, instr_map: dict[str, HloInstr]
) -> bool:
    """BFS forward from *queue* through passthrough nodes looking for *end*."""
    visited: set[str] = set()
    while queue:
        cur = queue.popleft()
        if cur == end:
            return True
        if cur in visited:
            continue
        visited.add(cur)
        for consumer in graph.consumers.get(cur, ()):
            if consumer in parent:
                continue
            if consumer == end:
                parent[consumer] = cur
                return True
            inst = instr_map.get(consumer)
            if inst is not None and inst.opcode in PASSTHROUGH_OPCODES:
                parent[consumer] = cur
                queue.append(consumer)
    return False


def _trace_intermediates(parent: dict[str, str | None], start: str, end: str) -> list[str]:
    """Trace back through *parent* and collect intermediate nodes between *start* and *end*."""
    intermediates: list[str] = []
    cur_node: str | None = end
    while cur_node is not None and cur_node != start:
        prev = parent.get(cur_node)
        if prev is not None and cur_node != end:
            intermediates.append(cur_node)
        cur_node = prev
    return intermediates


def collect_passthrough_between(
    start: str, end: str, graph: DependencyGraph, instr_map: dict[str, HloInstr]
) -> list[str]:
    """Collect passthrough instruction names on any path from *start* to *end*."""
    parent: dict[str, str | None] = {start: None}
    queue: deque[str] = deque([start])
    found = _bfs_passthrough(queue, parent, end, graph, instr_map)
    return _trace_intermediates(parent, start, end) if found else []
