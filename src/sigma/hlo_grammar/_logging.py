"""Centralized logging for hlo_grammar."""

from __future__ import annotations

import logging

_FORMAT = "%(name)s | %(levelname)s | %(message)s"
_PKG = "sigma.hlo_grammar"


def configure(level: int = logging.INFO) -> None:
    """Configure logging for the hlo_grammar package.

    Safe to call multiple times — only adds a handler on the first call.
    Call from CLI entry points or test fixtures.
    """
    pkg_logger = logging.getLogger(_PKG)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        pkg_logger.addHandler(handler)
    pkg_logger.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Get a logger under the hlo_grammar namespace.

    Callers should pass ``__name__`` to stay within the ``hlo_grammar.*`` hierarchy.
    """
    return logging.getLogger(name)
