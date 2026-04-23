"""Shared content hashing for jax-perf fixture verification."""

from __future__ import annotations

import hashlib
from pathlib import Path


def hash_file_content(path: Path | None, fallback_label: str) -> str:
    """SHA-256 content hash (16-char hex), falling back to hashing *fallback_label*."""
    if path is not None:
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        except OSError:
            pass
    return hashlib.sha256(fallback_label.encode()).hexdigest()[:16]
