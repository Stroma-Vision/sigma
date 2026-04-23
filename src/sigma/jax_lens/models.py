"""Data models specific to the jax-lens (JAX extraction) bridge."""

from __future__ import annotations

from sigma.pyscope.types import HotspotDict


class ProfilerHotspotDict(HotspotDict, total=False):
    """Shape of profiler hotspot dicts (``Hotspot.to_dict()`` output).

    Extends :class:`~sigma.pyscope.types.HotspotDict` with an optional
    ``source_text`` field used by the cost-merge pipeline.
    """

    source_text: str
