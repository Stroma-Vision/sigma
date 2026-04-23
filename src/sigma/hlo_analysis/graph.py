"""Dependency graph analysis for HLO computations.

Provides structural queries: topological ordering, critical path,
subgraph extraction, fan-in/fan-out, and use-def chains.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from sigma.hlo_grammar import HloComp, HloMod


@dataclass(frozen=True, slots=True)
class DependencyGraph:
    """Immutable dependency graph built from an ``HloComp``.

    *producers* maps each instruction name to the names it reads from
    (its operands).  *consumers* is the reverse: for each instruction,
    who reads it.
    """

    producers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    consumers: dict[str, tuple[str, ...]] = field(default_factory=dict)

    # -- properties ----------------------------------------------------------

    @property
    def roots(self) -> tuple[str, ...]:
        """Instructions with no consumers (graph sinks)."""
        return tuple(n for n, c in self.consumers.items() if not c)

    @property
    def sources(self) -> tuple[str, ...]:
        """Instructions with no producers (parameters, constants)."""
        return tuple(n for n, p in self.producers.items() if not p)

    @property
    def instruction_count(self) -> int:
        """Total number of instructions in the graph."""
        return len(self.producers)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def build_graph(computation: HloComp) -> DependencyGraph:
    """Build a :class:`DependencyGraph` from an ``HloComp``."""
    all_names: set[str] = {inst.name for inst in computation.instructions}

    producers: dict[str, tuple[str, ...]] = {}
    consumers_lists: dict[str, list[str]] = {inst.name: [] for inst in computation.instructions}

    for inst in computation.instructions:
        # Only include operands that actually exist in this computation.
        ops = tuple(op for op in inst.operand_names if op in all_names)
        producers[inst.name] = ops
        for op in ops:
            consumers_lists[op].append(inst.name)

    consumers = {name: tuple(cs) for name, cs in consumers_lists.items()}
    return DependencyGraph(producers=producers, consumers=consumers)


def build_module_graphs(module: HloMod) -> dict[str, DependencyGraph]:
    """Build one :class:`DependencyGraph` per computation in *module*."""
    return {comp.name: build_graph(comp) for comp in module.computations}


# ---------------------------------------------------------------------------
# Topological sort
# ---------------------------------------------------------------------------


def topological_sort(graph: DependencyGraph) -> tuple[str, ...]:
    """Return instruction names in topological (dependency) order.

    Uses Kahn's algorithm.  Parameters/constants appear first, root last.
    """
    in_degree: dict[str, int] = {name: len(preds) for name, preds in graph.producers.items()}
    queue: deque[str] = deque(name for name, deg in in_degree.items() if deg == 0)
    result: list[str] = []

    while queue:
        name = queue.popleft()
        result.append(name)
        for consumer in graph.consumers.get(name, ()):
            in_degree[consumer] -= 1
            if in_degree[consumer] == 0:
                queue.append(consumer)

    return tuple(result)


# ---------------------------------------------------------------------------
# Critical path
# ---------------------------------------------------------------------------


def critical_path(
    graph: DependencyGraph,
    weights: dict[str, float],
) -> tuple[str, ...]:
    """Longest weighted path from any source to any root.

    *weights* maps instruction name to a cost (e.g. FLOPs).  Missing
    entries default to ``0``.  Returns the chain of instruction names
    on the critical path.
    """
    order = topological_sort(graph)

    # dist[n] = longest distance ending at n (inclusive of n's weight).
    dist: dict[str, float] = {}
    pred: dict[str, str | None] = {}

    for name in order:
        w = weights.get(name, 0.0)
        best_dist = -1.0
        best_pred: str | None = None
        for p in graph.producers.get(name, ()):
            d = dist.get(p, 0.0)
            if d > best_dist:
                best_dist = d
                best_pred = p
        dist[name] = max(best_dist, 0.0) + w
        pred[name] = best_pred

    # Find the root (sink) with the largest distance.  If no roots exist
    # (degenerate graph), fall back to any node with the max distance.
    if not dist:
        return ()
    roots = [n for n, c in graph.consumers.items() if not c]
    candidates = roots or list(dist)
    end = max(candidates, key=lambda n: dist.get(n, 0.0))

    # Trace back.
    chain: list[str] = []
    cur: str | None = end
    while cur is not None:
        chain.append(cur)
        cur = pred[cur]
    chain.reverse()
    return tuple(chain)


# ---------------------------------------------------------------------------
# Subgraph extraction
# ---------------------------------------------------------------------------


def extract_subgraph(
    graph: DependencyGraph,
    target: str,
    direction: Literal["backward", "forward", "both"] = "backward",
) -> frozenset[str]:
    """Return transitive dependencies or dependents of *target*.

    * ``"backward"``: all producers (what *target* depends on)
    * ``"forward"``: all consumers (what depends on *target*)
    * ``"both"``: union of both directions

    The *target* itself is always included.
    """
    if target not in graph.producers:
        return frozenset()

    def _walk(start: str, adjacency: dict[str, tuple[str, ...]]) -> frozenset[str]:
        visited: set[str] = set()
        queue: deque[str] = deque([start])
        while queue:
            name = queue.popleft()
            if name in visited:
                continue
            visited.add(name)
            for neighbor in adjacency.get(name, ()):
                if neighbor not in visited:
                    queue.append(neighbor)
        return frozenset(visited)

    if direction == "backward":
        return _walk(target, graph.producers)
    if direction == "forward":
        return _walk(target, graph.consumers)
    # both
    return _walk(target, graph.producers) | _walk(target, graph.consumers)


# ---------------------------------------------------------------------------
# Fan-in / fan-out
# ---------------------------------------------------------------------------


def fan_in(graph: DependencyGraph, name: str) -> int:
    """Return the number of direct producers (operands) of *name*."""
    return len(graph.producers.get(name, ()))


def fan_out(graph: DependencyGraph, name: str) -> int:
    """Return the number of direct consumers of *name*."""
    return len(graph.consumers.get(name, ()))


# ---------------------------------------------------------------------------
# Use-def chain
# ---------------------------------------------------------------------------


def use_def_chain(graph: DependencyGraph, name: str) -> tuple[str, ...]:
    """Trace backward from *name* through its operands recursively.

    Returns names in dependency order (sources first, *name* last).
    """
    visited: set[str] = set()
    order: list[str] = []

    def _dfs(n: str) -> None:
        if n in visited:
            return
        visited.add(n)
        for p in graph.producers.get(n, ()):
            _dfs(p)
        order.append(n)

    _dfs(name)
    return tuple(order)
