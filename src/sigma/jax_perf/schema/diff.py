"""Diff command result models."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Required, TypedDict, cast

__all__ = [
    "DiffChangedEntry",
    "DiffChangedEntryDict",
    "DiffEntry",
    "DiffEntryDict",
    "DiffFusionAddedDict",
    "DiffFusionRemovedDict",
    "DiffFusionSummary",
    "DiffFusionSummaryDict",
    "DiffLineDelta",
    "DiffLineDeltaDict",
    "DiffResult",
    "DiffResultData",
]


class DiffFusionRemovedDict(TypedDict):
    """Shape of each entry in ``DiffFusionSummary.removed_details``.

    Constructed in :func:`sigma.jax_perf.commands.diff._compute_fusion_diff`
    when a fusion fingerprint exists more in the ``before`` module than
    in the ``after`` module.
    """

    kind: str
    bucket: str
    count: int


class DiffFusionAddedDict(TypedDict):
    """Shape of each entry in ``DiffFusionSummary.added_details``.

    Constructed in :func:`sigma.jax_perf.commands.diff._compute_fusion_diff`
    when a fusion fingerprint exists more in the ``after`` module than
    in the ``before`` module. Carries the largest inner-op count from
    the matching fingerprint group.
    """

    kind: str
    bucket: str
    count: int
    max_inner_ops: int


class DiffEntryDict(TypedDict):
    """Shape of ``dataclasses.asdict(DiffEntry)`` output.

    All fields are always emitted; ``tuple`` fields are serialised to ``list``
    by ``dataclasses.asdict``.
    """

    opcode: str
    shape_dims: list[int | str]
    count: int
    total_flops: int
    source_lines: list[int]
    significant: bool


class DiffChangedEntryDict(TypedDict):
    """Shape of ``dataclasses.asdict(DiffChangedEntry)`` output."""

    opcode: str
    shape_dims: list[int | str]
    before_count: int
    after_count: int
    before_flops: int
    after_flops: int
    significant: bool


class DiffLineDeltaDict(TypedDict, total=False):
    """Shape of ``DiffLineDelta.to_dict()`` output.

    Required keys are always present; optional keys (``before_bound``,
    ``after_bound``) are only emitted when the value is not ``None``.
    """

    file: Required[str]
    line: Required[int]
    source_text: Required[str]
    before_flops: Required[int]
    after_flops: Required[int]
    before_bound: str
    after_bound: str


class DiffFusionSummaryDict(TypedDict):
    """Shape of ``dataclasses.asdict(DiffFusionSummary)`` output."""

    before_count: int
    after_count: int
    matched: int
    removed_details: list[DiffFusionRemovedDict]
    added_details: list[DiffFusionAddedDict]


class DiffResultData(TypedDict, total=False):
    """Shape of ``DiffResult.to_dict()`` output.

    The 19 scalar fields and the list fields are always emitted; optional
    keys (``infrastructure_opcodes_removed``, ``infrastructure_opcodes_added``,
    ``fusion_diff``) are only emitted when non-empty / not-None.
    """

    before_fixture: Required[str]
    after_fixture: Required[str]
    before_ops: Required[int]
    after_ops: Required[int]
    before_flops: Required[int]
    after_flops: Required[int]
    before_read_bytes: Required[int]
    after_read_bytes: Required[int]
    before_written_bytes: Required[int]
    after_written_bytes: Required[int]
    before_fusions: Required[int]
    after_fusions: Required[int]
    removed: Required[list[DiffEntryDict]]
    added: Required[list[DiffEntryDict]]
    changed: Required[list[DiffChangedEntryDict]]
    cost_changes: Required[list[DiffLineDeltaDict]]
    hw_name: Required[str | None]
    net_instruction_flops: Required[int | None]
    identical_hlo: Required[bool]
    infrastructure_removed: Required[int]
    infrastructure_added: Required[int]
    infrastructure_opcodes_removed: list[str]
    infrastructure_opcodes_added: list[str]
    fusion_diff: DiffFusionSummaryDict


@dataclass(frozen=True, slots=True)
class DiffEntry:
    """A group of added or removed instructions with the same fingerprint."""

    opcode: str
    shape_dims: tuple[int | str, ...]
    count: int
    total_flops: int
    source_lines: tuple[int, ...] = ()
    significant: bool = True

    def to_dict(self) -> DiffEntryDict:
        """Serialize to a JSON-compatible dict."""
        return cast(DiffEntryDict, dataclasses.asdict(self))


@dataclass(frozen=True, slots=True)
class DiffChangedEntry:
    """A fingerprint that exists in both versions but with different counts."""

    opcode: str
    shape_dims: tuple[int | str, ...]
    before_count: int
    after_count: int
    before_flops: int
    after_flops: int
    significant: bool = True

    def to_dict(self) -> DiffChangedEntryDict:
        """Serialize to a JSON-compatible dict."""
        return cast(DiffChangedEntryDict, dataclasses.asdict(self))


@dataclass(frozen=True, slots=True)
class DiffLineDelta:
    """Per-source-line FLOP change between two compilations."""

    file: str
    line: int
    source_text: str
    before_flops: int
    after_flops: int
    before_bound: str | None = None
    after_bound: str | None = None

    def to_dict(self) -> DiffLineDeltaDict:
        """Serialize to a JSON-compatible dict."""
        d: DiffLineDeltaDict = {
            "file": self.file,
            "line": self.line,
            "source_text": self.source_text,
            "before_flops": self.before_flops,
            "after_flops": self.after_flops,
        }
        if self.before_bound is not None:
            d["before_bound"] = self.before_bound
        if self.after_bound is not None:
            d["after_bound"] = self.after_bound
        return d


@dataclass(frozen=True, slots=True)
class DiffFusionSummary:
    """Fusion diff summary between two compilations."""

    before_count: int
    after_count: int
    matched: int = 0
    removed_details: tuple[DiffFusionRemovedDict, ...] = ()
    added_details: tuple[DiffFusionAddedDict, ...] = ()

    def to_dict(self) -> DiffFusionSummaryDict:
        """Serialize to a JSON-compatible dict."""
        return cast(DiffFusionSummaryDict, dataclasses.asdict(self))


@dataclass(frozen=True, slots=True)
class DiffResult:
    """Result of ``jax-perf diff``."""

    before_fixture: str
    after_fixture: str
    before_ops: int
    after_ops: int
    before_flops: int
    after_flops: int
    before_read_bytes: int
    after_read_bytes: int
    before_written_bytes: int
    after_written_bytes: int
    before_fusions: int
    after_fusions: int
    removed: tuple[DiffEntry, ...] = ()
    added: tuple[DiffEntry, ...] = ()
    changed: tuple[DiffChangedEntry, ...] = ()
    cost_changes: tuple[DiffLineDelta, ...] = ()
    hw_name: str | None = None
    net_instruction_flops: int | None = None
    fusion_diff: DiffFusionSummary | None = None
    infrastructure_removed: int = 0
    infrastructure_added: int = 0
    infrastructure_opcodes_removed: tuple[str, ...] = ()
    infrastructure_opcodes_added: tuple[str, ...] = ()

    def to_dict(self) -> DiffResultData:
        """Serialize to a JSON-compatible dict."""
        d: DiffResultData = {
            "before_fixture": self.before_fixture,
            "after_fixture": self.after_fixture,
            "before_ops": self.before_ops,
            "after_ops": self.after_ops,
            "before_flops": self.before_flops,
            "after_flops": self.after_flops,
            "before_read_bytes": self.before_read_bytes,
            "after_read_bytes": self.after_read_bytes,
            "before_written_bytes": self.before_written_bytes,
            "after_written_bytes": self.after_written_bytes,
            "before_fusions": self.before_fusions,
            "after_fusions": self.after_fusions,
            "removed": [e.to_dict() for e in self.removed],
            "added": [e.to_dict() for e in self.added],
            "changed": [c.to_dict() for c in self.changed],
            "cost_changes": [c.to_dict() for c in self.cost_changes],
            "hw_name": self.hw_name,
            "net_instruction_flops": self.net_instruction_flops,
            "identical_hlo": self.identical_hlo,
            "infrastructure_removed": self.infrastructure_removed,
            "infrastructure_added": self.infrastructure_added,
        }
        if self.infrastructure_opcodes_removed:
            d["infrastructure_opcodes_removed"] = list(self.infrastructure_opcodes_removed)
        if self.infrastructure_opcodes_added:
            d["infrastructure_opcodes_added"] = list(self.infrastructure_opcodes_added)
        if self.fusion_diff is not None:
            d["fusion_diff"] = self.fusion_diff.to_dict()
        return d

    @property
    def identical_hlo(self) -> bool:
        """Return True when before and after HLO are functionally identical.

        All of ops, FLOPs, read bytes, and written bytes must match.
        """
        return (
            self.before_ops == self.after_ops
            and self.before_flops == self.after_flops
            and self.before_read_bytes == self.after_read_bytes
            and self.before_written_bytes == self.after_written_bytes
        )
