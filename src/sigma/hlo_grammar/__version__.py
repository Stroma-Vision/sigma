"""Version of the hlo-grammar package, read from installed package metadata."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("hlo-grammar")
except PackageNotFoundError:
    __version__ = "0.0.0-dev"
