"""Source-text reading with path-fallback and stat-keyed file caching."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

# Maximum number of distinct (path, mtime_ns, size) tuples cached at once.
# Each entry is keyed by identity plus file metadata, so modifying a file
# produces a fresh key rather than stale text.
_MAX_SOURCE_CACHE = 32


@lru_cache(maxsize=_MAX_SOURCE_CACHE)
def _read_with_key(file_path: str, mtime_ns: int, size: int) -> str:
    """Read ``file_path``'s text. ``mtime_ns`` and ``size`` participate in the cache key.

    Callers must pass the current ``stat`` values so mutated files miss the
    cache and reread fresh content. The parameters are otherwise unused.
    """
    del mtime_ns, size  # cache-key-only arguments
    return Path(file_path).read_text(encoding="utf-8")


def _read_file_cached(file_path: str) -> str:
    """Read a file's full text, caching by (path, mtime_ns, size).

    Including the file's stat in the cache key means a fresh read after an
    on-disk modification returns the new content automatically -- the old
    entry is still in the cache but will never be hit again (and will be
    evicted under LRU pressure).
    """
    st = Path(file_path).stat()
    return _read_with_key(file_path, st.st_mtime_ns, st.st_size)


def _resolve(path: str, fallback_paths: tuple[str, ...] = ()) -> str | None:
    """Try ``path`` then each entry in ``fallback_paths`` and return the first that exists.

    Each candidate is tried as-is and then as ``Path(candidate).resolve()``.
    No basename guessing: a bare filename must match an actual path on
    disk or be passed explicitly as a fallback.
    """
    if not path:
        return None
    candidates: list[str] = []
    for raw in (path, *fallback_paths):
        if not raw:
            continue
        candidates.extend((raw, str(Path(raw).resolve())))
    return next((c for c in candidates if Path(c).is_file()), None)


def read_source_line(path: str, line: int, *, fallback_paths: tuple[str, ...] = ()) -> str:
    """Return line ``line`` (1-indexed) of ``path`` with the trailing newline stripped.

    When ``path`` does not resolve to an existing file, each entry in
    ``fallback_paths`` is tried in order. Returns ``""`` when no candidate
    resolves, the read fails, or ``line`` is out of range.
    """
    resolved = _resolve(path, fallback_paths)
    if resolved is None or line < 1:
        return ""
    try:
        text = _read_file_cached(resolved)
    except OSError:
        return ""
    lines = text.splitlines()
    return "" if line > len(lines) else lines[line - 1]


def read_source_text(path: str, *, fallback_paths: tuple[str, ...] = ()) -> str:
    """Return the full text of ``path`` or ``""`` if it cannot be read.

    ``fallback_paths`` are tried when ``path`` itself does not resolve.
    """
    resolved = _resolve(path, fallback_paths)
    if resolved is None:
        return ""
    try:
        return _read_file_cached(resolved)
    except OSError:
        return ""


def read_source_text_if_exists(path: str, *, fallback_paths: tuple[str, ...] = ()) -> str | None:
    """Return the full text of ``path`` or ``None`` if it cannot be read.

    Distinct from :func:`read_source_text` in that a missing or unreadable
    file returns ``None`` rather than ``""``, letting callers distinguish
    "empty file" from "no file". ``fallback_paths`` are tried when the
    primary ``path`` does not resolve.
    """
    resolved = _resolve(path, fallback_paths)
    if resolved is None:
        return None
    try:
        return _read_file_cached(resolved)
    except OSError:
        return None


def clear_source_cache() -> None:
    """Invalidate the cached file contents."""
    _read_with_key.cache_clear()
