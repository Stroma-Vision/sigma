"""Manage the ``.jax-perf/`` directory for cached results.

All saved JSON gets ``"schema_version": SCHEMA_VERSION`` stamped automatically.
Load functions check version compatibility and return ``None`` for stale data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from sigma.hlo_analysis.perf import FunctionCostProfile, LineCost
from sigma.hlo_analysis.perf.roofline import LineRooflineBound
from sigma.jax_perf.schema import (
    BenchResultData,
    CostsResultData,
    ProfileResultData,
)

_log = logging.getLogger(__name__)


def _costs_data_to_profile(costs_data: CostsResultData) -> FunctionCostProfile:
    """Reconstruct a :class:`FunctionCostProfile` from a serialised ``CostsResultData``.

    This is the inverse of the ``CostsResult.to_dict()`` serialisation path.
    Fields not stored in the cache (``OpCost.ops``, ``FusionGroup`` details,
    ``dtypes``) are left at their dataclass defaults.

    Parameters
    ----------
    costs_data : CostsResultData
        The raw TypedDict loaded from the JSON cache.

    Returns
    -------
    FunctionCostProfile
        An in-memory profile usable by :func:`~sigma.hlo_analysis.perf.cost.merge_unified`.
    """
    summary = costs_data["summary"]
    total_flops: int = summary["total_flops_raw"]
    source_mapped_pct: float = summary["source_mapped_pct"]
    flops_mapped_pct: float = summary["flops_mapped_pct"]
    unmapped_op_count: int = summary.get("unmapped_op_count", 0)
    unmapped_read_bytes: int = summary.get("unmapped_read_bytes", 0)
    unmapped_written_bytes: int = summary.get("unmapped_written_bytes", 0)
    function_name: str = costs_data["fixture_name"]

    line_costs: list[LineCost] = []
    for file_group in costs_data["files"]:
        file_path: str = file_group["file"]
        for entry in file_group["lines"]:
            line_num: int = entry["line"]
            if line_num <= 0:
                continue
            ridge: float | None = entry.get("ridge_ratio")
            utilization_pct: float | None = min(ridge * 100.0, 100.0) if ridge is not None else None
            line_costs.append(
                LineCost(
                    file=file_path,
                    line=line_num,
                    source_text=entry["source_text"],
                    total_flops=entry.get("flops_raw", 0),
                    flops_pct=entry["flops_pct"],
                    read_bytes=entry["read_bytes"],
                    written_bytes=entry["written_bytes"],
                    compute_flops=entry["compute_flops"],
                    movement_ops=entry["movement_ops"],
                    effective_read_bytes=entry.get("effective_read_bytes"),
                    effective_written_bytes=entry.get("effective_written_bytes"),
                    roofline=cast(LineRooflineBound | None, entry["bound"]),  # bound comes from cached JSON
                    arithmetic_intensity=entry["arithmetic_intensity"],
                    utilization_pct=utilization_pct,
                )
            )

    # Preserve the flops-descending sort from the original profile
    line_costs.sort(key=lambda lc: lc.total_flops, reverse=True)

    return FunctionCostProfile(
        function_name=function_name,
        total_flops=total_flops,
        measured_time_ms=None,
        line_costs=tuple(line_costs),
        source_mapped_pct=source_mapped_pct,
        flops_mapped_pct=flops_mapped_pct,
        unmapped_op_count=unmapped_op_count,
        unmapped_read_bytes=unmapped_read_bytes,
        unmapped_written_bytes=unmapped_written_bytes,
    )


def _content_hash(path: Path) -> str:
    """Return a 16-char SHA256 hex digest of *path*'s content."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _imports_hash(paths: tuple[Path, ...]) -> str:
    """Return a 16-char SHA256 hex digest over concatenated contents of *paths*.

    Falls back to hashing sorted path strings if any file is unreadable.
    """
    h = hashlib.sha256()
    for p in paths:
        try:
            h.update(p.read_bytes())
        except OSError:
            h.update(str(p).encode())
    return h.hexdigest()[:16]


def _format_age(seconds: float) -> str:
    """Format *seconds* as a human-readable relative time string."""
    if seconds < 60:  # noqa: PLR2004
        return f"{int(seconds)}s ago"
    if seconds < 3600:  # noqa: PLR2004
        return f"{int(seconds // 60)}m ago"
    if seconds < 86400:  # noqa: PLR2004
        return f"{int(seconds // 3600)}h ago"
    return f"{int(seconds // 86400)}d ago"


@dataclass(frozen=True, slots=True)
class CacheStatus:
    """Describes the result of a cache lookup for status reporting."""

    hit: bool
    age_seconds: float | None = None
    git_dirty: bool | None = None
    stale_reason: str | None = None  # "fixture changed", "import changed", "schema", "missing"


def format_cache_status(status: CacheStatus) -> str:
    """Format a one-line cache status message for stderr output."""
    if not status.hit:
        reason = f" ({status.stale_reason})" if status.stale_reason else ""
        return f"Compiling fresh HLO...{reason}"
    age_str = _format_age(status.age_seconds) if status.age_seconds is not None else "unknown age"
    dirty_str = ", git dirty" if status.git_dirty else ""
    return f"Using cached HLO (compiled {age_str}{dirty_str})"


SCHEMA_VERSION = 1


class PerfCache:
    """Manages ``.jax-perf/`` directory for cached results."""

    root: Path

    def __init__(self, project_root: Path | None = None) -> None:
        # Resolution order: explicit arg > $JAX_PERF_ROOT > cwd. The env var
        # lets test runs and CI point the cache at a scratch directory
        # without having to chdir.
        if project_root is None:
            env_root = os.environ.get("JAX_PERF_ROOT")
            project_root = Path(env_root) if env_root else Path.cwd()
        self.root = project_root / ".jax-perf"

    def _ensure_dir(self, *parts: str) -> Path:
        """Create and return *subdir* under the cache root."""
        d = self.root.joinpath(*parts)
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ------------------------------------------------------------------
    # Low-level save / load
    # ------------------------------------------------------------------

    def _save(self, subdir: str, key: str, data: dict[str, Any]) -> Path:
        """Write *data* as versioned JSON under ``<root>/<subdir>/<key>.json``."""
        d = self._ensure_dir(subdir)
        stamped = {**data, "schema_version": SCHEMA_VERSION, "timestamp": time.time()}
        p = d / f"{key}.json"
        _ = p.write_text(json.dumps(stamped, indent=2, default=str), encoding="utf-8")
        _log.debug("Saved %s", p)
        return p

    def _load(self, subdir: str, key: str) -> dict[str, Any] | None:
        """Read versioned JSON, returning ``None`` on missing/corrupt/stale."""
        p = self.root / subdir / f"{key}.json"
        if not p.exists():
            return None
        try:
            data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            _log.warning("Corrupt cache file: %s", p)
            return None
        if data.get("schema_version") != SCHEMA_VERSION:
            _log.warning(
                "Schema version mismatch in %s: expected %d, got %s",
                p,
                SCHEMA_VERSION,
                data.get("schema_version"),
            )
            return None
        return data

    def _has_recent(self, subdir: str, key: str, max_age_seconds: int) -> bool:
        """Return ``True`` if a cached entry exists and is younger than *max_age_seconds*."""
        data = self._load(subdir, key)
        if data is None:
            return False
        ts: float = data.get("timestamp", 0)
        return (time.time() - ts) < max_age_seconds

    # ------------------------------------------------------------------
    # Profile results
    # ------------------------------------------------------------------

    def save_profile(
        self,
        fixture_name: str,
        data: ProfileResultData,
        *,
        fixture_path: Path | None = None,
        import_paths: tuple[Path, ...] | None = None,
    ) -> Path:
        """Save profiling results for a fixture.

        When *fixture_path* is provided, stores its content hash so that
        ``load_profile`` can detect stale caches after the fixture changes.
        When *import_paths* is provided, stores an imports hash for transitive
        import invalidation.
        """
        envelope: dict[str, Any] = dict(data)
        if fixture_path is not None:
            envelope["content_hash"] = _content_hash(fixture_path)
        if import_paths:
            envelope["imports_hash"] = _imports_hash(import_paths)
        return self._save("profiles", fixture_name, envelope)

    def load_profile(
        self,
        fixture_name: str,
        *,
        fixture_path: Path | None = None,
        import_paths: tuple[Path, ...] | None = None,
    ) -> ProfileResultData | None:
        """Load cached profiling results.

        When *fixture_path* is provided the stored ``content_hash`` is compared
        against the current file.  Returns ``None`` on mismatch (stale cache).
        Same for *import_paths* and ``imports_hash``.
        """
        data = self._load("profiles", fixture_name)
        if data is None:
            return None
        if fixture_path is not None and "content_hash" in data and _content_hash(fixture_path) != data["content_hash"]:
            _log.debug("Content hash mismatch for profile %s — cache stale", fixture_name)
            return None
        if import_paths and "imports_hash" in data and _imports_hash(import_paths) != data["imports_hash"]:
            _log.debug("Imports hash mismatch for profile %s — cache stale", fixture_name)
            return None
        return cast("ProfileResultData", data)  # JSON boundary

    def has_recent_profile(self, fixture_name: str, max_age_seconds: int = 3600) -> bool:
        """Check if a recent profile exists."""
        return self._has_recent("profiles", fixture_name, max_age_seconds)

    # ------------------------------------------------------------------
    # HLO modules
    # ------------------------------------------------------------------

    def save_hlo(
        self,
        fixture_name: str,
        data: dict[str, Any],
        *,
        fixture_path: Path | None = None,
        import_paths: tuple[Path, ...] | None = None,
    ) -> Path:
        """Save extracted HLO data for a fixture.

        When *fixture_path* is provided, stores its content hash so that
        ``load_hlo`` can detect stale caches after the fixture changes.
        When *import_paths* is provided, stores an imports hash for transitive
        import invalidation.
        """
        if fixture_path is not None:
            data = {**data, "content_hash": _content_hash(fixture_path)}
        if import_paths:
            data = {**data, "imports_hash": _imports_hash(import_paths)}
        return self._save("hlo", fixture_name, data)

    def load_hlo(
        self,
        fixture_name: str,
        *,
        fixture_path: Path | None = None,
        import_paths: tuple[Path, ...] | None = None,
    ) -> dict[str, Any] | None:
        """Load cached HLO data.

        When *fixture_path* is provided the stored ``content_hash`` is compared
        against the current file.  Returns ``None`` on mismatch (stale cache).
        Same for *import_paths* and ``imports_hash``.
        """
        data = self._load("hlo", fixture_name)
        if data is None:
            return None
        if fixture_path is not None and "content_hash" in data and _content_hash(fixture_path) != data["content_hash"]:
            _log.debug("Content hash mismatch for hlo %s — cache stale", fixture_name)
            return None
        if import_paths and "imports_hash" in data and _imports_hash(import_paths) != data["imports_hash"]:
            _log.debug("Imports hash mismatch for hlo %s — cache stale", fixture_name)
            return None
        return data

    def load_hlo_with_status(
        self,
        fixture_name: str,
        *,
        fixture_path: Path | None = None,
        import_paths: tuple[Path, ...] | None = None,
    ) -> tuple[dict[str, Any] | None, CacheStatus]:
        """Load cached HLO data and return a ``CacheStatus`` for status reporting.

        Unlike ``load_hlo`` this inspects the raw data to determine *why* the
        cache missed so the caller can print an informative status message.
        """
        raw = self._load("hlo", fixture_name)
        if raw is None:
            return None, CacheStatus(hit=False, stale_reason="missing")

        ts: float = raw.get("timestamp", 0)
        age = time.time() - ts
        git_dirty = raw.get("dirty")  # may not be present

        if fixture_path is not None and "content_hash" in raw and _content_hash(fixture_path) != raw["content_hash"]:
            return None, CacheStatus(hit=False, age_seconds=age, git_dirty=git_dirty, stale_reason="fixture changed")

        if import_paths and "imports_hash" in raw and _imports_hash(import_paths) != raw["imports_hash"]:
            return None, CacheStatus(hit=False, age_seconds=age, git_dirty=git_dirty, stale_reason="import changed")

        return raw, CacheStatus(hit=True, age_seconds=age, git_dirty=git_dirty)

    # ------------------------------------------------------------------
    # Costs results
    # ------------------------------------------------------------------

    def save_costs(
        self,
        fixture_name: str,
        data: CostsResultData,
        *,
        fixture_path: Path | None = None,
        import_paths: tuple[Path, ...] | None = None,
    ) -> Path:
        """Save cost attribution results for a fixture.

        When *fixture_path* is provided, stores its content hash so that
        ``load_costs`` can detect stale caches after the fixture changes.
        When *import_paths* is provided, stores an imports hash for transitive
        import invalidation.
        """
        envelope: dict[str, Any] = dict(data)
        if fixture_path is not None:
            envelope["content_hash"] = _content_hash(fixture_path)
        if import_paths:
            envelope["imports_hash"] = _imports_hash(import_paths)
        return self._save("costs", fixture_name, envelope)

    def load_costs(
        self,
        fixture_name: str,
        *,
        fixture_path: Path | None = None,
        import_paths: tuple[Path, ...] | None = None,
    ) -> CostsResultData | None:
        """Load cached cost attribution results.

        When *fixture_path* is provided the stored ``content_hash`` is compared
        against the current file.  Returns ``None`` on mismatch (stale cache).
        Same for *import_paths* and ``imports_hash``.
        """
        raw = self._load("costs", fixture_name)
        if raw is None:
            return None
        if fixture_path is not None and "content_hash" in raw and _content_hash(fixture_path) != raw["content_hash"]:
            _log.debug("Content hash mismatch for costs %s — cache stale", fixture_name)
            return None
        if import_paths and "imports_hash" in raw and _imports_hash(import_paths) != raw["imports_hash"]:
            _log.debug("Imports hash mismatch for costs %s — cache stale", fixture_name)
            return None
        return cast("CostsResultData", raw)  # JSON boundary

    def load_cost_profile(
        self,
        fixture_name: str,
        *,
        fixture_path: Path | None = None,
        import_paths: tuple[Path, ...] | None = None,
    ) -> FunctionCostProfile | None:
        """Load cached cost attribution results as an in-memory :class:`FunctionCostProfile`.

        Reads the ``CostsDataDict`` from the cache and reconstructs a
        :class:`FunctionCostProfile` so callers never need to touch the
        TypedDict serialisation schema.  Fields absent from the cache format
        (e.g. ``OpCost.ops``, ``FusionGroup`` details, ``dtypes``) are left
        at their defaults.

        When *fixture_path* is provided the stored ``content_hash`` is compared
        against the current file.  Returns ``None`` on mismatch (stale cache).
        Same for *import_paths* and ``imports_hash``.

        Parameters
        ----------
        fixture_name : str
            Key under which the costs were saved.
        fixture_path : Path | None
            When given, the cached content hash is validated against this file.
        import_paths : tuple[Path, ...] | None
            When given, the cached imports hash is validated against these files.

        Returns
        -------
        FunctionCostProfile | None
            The reconstructed profile, or ``None`` if the cache is missing or
            stale.
        """
        costs_data = self.load_costs(fixture_name, fixture_path=fixture_path, import_paths=import_paths)
        return None if costs_data is None else _costs_data_to_profile(costs_data)

    # ------------------------------------------------------------------
    # Benchmark results (fixture-scoped)
    #
    # Benchmarks are stored as:
    #   .jax-perf/benchmarks/<fixture_stem>/<label>.json
    #
    # The fixture_stem is derived from the fixture file path (e.g.
    # ``perf_fixtures/fpi_large.py`` -> ``fpi_large``).  This ensures
    # that ``--label baseline`` for different fixtures never collides.
    #
    # Scoped labels use the format ``fixture_stem/label`` in the API.
    # ------------------------------------------------------------------

    @staticmethod
    def _fixture_stem_from_data(data: dict[str, Any]) -> str:
        """Derive the fixture directory name from saved benchmark data.

        Uses ``fixture_file`` path stem when available, falling back to
        ``fixture_name``, then ``"_unknown"``.
        """
        if ff := data.get("fixture_file", ""):
            return Path(ff).stem
        return data.get("fixture_name", "_unknown") or "_unknown"

    def save_bench(self, label: str, data: BenchResultData) -> Path:
        """Save benchmark results under the fixture-scoped directory.

        The *label* should be the bare user-provided label (e.g. ``baseline``).
        The fixture scope is derived automatically from ``data["fixture_file"]``.
        """
        envelope: dict[str, Any] = dict(data)
        fixture_stem = self._fixture_stem_from_data(envelope)
        subdir = f"benchmarks/{fixture_stem}"
        return self._save(subdir, label, envelope)

    def load_bench(self, scoped_label: str) -> BenchResultData | None:
        """Load cached benchmark results.

        *scoped_label* may be ``fixture_stem/label`` (explicit scope) or a
        bare ``label`` which is searched across all fixture directories.
        """
        if "/" in scoped_label:
            fixture_stem, label = scoped_label.split("/", 1)
            raw = self._load(f"benchmarks/{fixture_stem}", label)
            return cast("BenchResultData", raw) if raw is not None else None
        # Bare label — search all fixture subdirs
        d = self.root / "benchmarks"
        if not d.exists():
            return None
        for fixture_dir in sorted(d.iterdir()):
            if fixture_dir.is_dir():
                raw = self._load(f"benchmarks/{fixture_dir.name}", scoped_label)
                if raw is not None:
                    return cast("BenchResultData", raw)
        return None

    def _iter_bench_files(self) -> list[tuple[str, str, Path]]:
        """Yield ``(fixture_stem, label, path)`` for all saved benchmarks."""
        d = self.root / "benchmarks"
        if not d.exists():
            return []
        results: list[tuple[str, str, Path]] = []
        for fixture_dir in sorted(d.iterdir()):
            if fixture_dir.is_dir():
                results.extend((fixture_dir.name, p.stem, p) for p in sorted(fixture_dir.glob("*.json")))
        return results

    def list_benchmarks(self) -> list[str]:
        """List available benchmark labels as ``fixture_stem/label`` strings."""
        return [f"{fs}/{lbl}" for fs, lbl, _p in self._iter_bench_files()]

    def list_benchmarks_for_fixture(self, fixture_stem: str) -> list[str]:
        """List benchmark labels for a specific fixture (bare labels, not scoped)."""
        d = self.root / "benchmarks" / fixture_stem
        return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []

    def delete_bench(self, scoped_label: str) -> bool:
        """Delete a saved benchmark. Returns ``True`` if the file existed.

        *scoped_label* may be ``fixture_stem/label`` or a bare ``label``.
        """
        if "/" in scoped_label:
            fixture_stem, label = scoped_label.split("/", 1)
            p = self.root / "benchmarks" / fixture_stem / f"{label}.json"
            if p.exists():
                p.unlink()
                return True
            return False
        # Bare label — delete from all fixture dirs where it exists
        deleted = False
        d = self.root / "benchmarks"
        if d.exists():
            for fixture_dir in d.iterdir():
                if fixture_dir.is_dir():
                    p = fixture_dir / f"{scoped_label}.json"
                    if p.exists():
                        p.unlink()
                        deleted = True
        return deleted

    def _resolve_within_fixture(self, prefix: str, fixture: str) -> str | None:
        """Resolve *prefix* within a single fixture scope."""
        labels = self.list_benchmarks_for_fixture(fixture)
        if prefix in labels:
            return f"{fixture}/{prefix}"
        if matches := [b for b in labels if b.startswith(prefix)]:
            return f"{fixture}/{matches[-1]}"
        return None

    def _resolve_global(self, prefix: str) -> str | None:
        """Resolve *prefix* across all fixtures."""
        all_scoped = self.list_benchmarks()

        # Try exact match on bare label
        exact = [s for s in all_scoped if s.split("/", 1)[1] == prefix]
        if len(exact) == 1:
            return exact[0]

        # Try scoped exact match (user typed fixture/label)
        if prefix in all_scoped:
            return prefix
        # Try prefix match on scoped labels
        if matches := [s for s in all_scoped if s.startswith(prefix)]:
            return matches[-1]
        # Try prefix match on bare labels
        if bare_matches := [s for s in all_scoped if s.split("/", 1)[1].startswith(prefix)]:
            return bare_matches[-1]

        return None

    def resolve_bench_label(self, prefix: str, *, fixture: str | None = None) -> str | None:
        """Resolve a prefix to the most recent matching scoped benchmark label.

        When *fixture* is provided, only labels within that fixture scope are
        searched and the returned label is scoped (``fixture/label``).

        When *fixture* is ``None``, searches all fixtures.  An exact bare
        match within any single fixture is returned scoped.  Prefix matches
        are also supported.

        Returns ``None`` if no match is found.
        """
        if fixture:
            return self._resolve_within_fixture(prefix, fixture)
        return self._resolve_global(prefix)

    def latest_benchmarks(self, n: int = 2) -> list[str]:
        """Return the N most recent scoped benchmark labels by file modification time."""
        entries = self._iter_bench_files()
        entries.sort(key=lambda e: e[2].stat().st_mtime, reverse=True)
        return [f"{fs}/{lbl}" for fs, lbl, _p in entries[:n]]

    # ------------------------------------------------------------------
    # Verify tokens
    # ------------------------------------------------------------------

    def save_verify_token(
        self,
        before_hash: str,
        after_hash: str,
        device: str,
        result: dict[str, Any],
    ) -> None:
        """Save a verify pass token keyed on (before, after, device)."""
        key = f"{before_hash}_{after_hash}_{device}"
        self._save("verify", key, result)

    def check_verify_token(
        self,
        before_hash: str,
        after_hash: str,
        device: str,
    ) -> dict[str, Any] | None:
        """Check for a verify pass token."""
        key = f"{before_hash}_{after_hash}_{device}"
        return self._load("verify", key)

    # ------------------------------------------------------------------
    # Git stamping
    # ------------------------------------------------------------------

    @staticmethod
    def git_stamp() -> dict[str, str | bool]:
        """Return ``{"commit": "abc123", "dirty": True/False}`` or empty on failure."""
        try:
            commit = (
                subprocess
                .check_output(
                    ["git", "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL,
                )
                .decode()
                .strip()
            )
            dirty = (
                subprocess.call(
                    ["git", "diff", "--quiet", "HEAD"],
                    stderr=subprocess.DEVNULL,
                )
                != 0
            )
            return {"commit": commit, "dirty": dirty}
        except (FileNotFoundError, subprocess.SubprocessError):
            return {}
