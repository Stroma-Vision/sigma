"""Shared formatting utilities for jax-perf commands."""

from __future__ import annotations


def format_flops_short(n: int) -> str:
    """Format a FLOP count compactly (e.g. ``101.0 MFLOP``).

    Drops the decimal when the value is an exact multiple of the unit.
    """
    units = ((1e15, "PFLOP"), (1e12, "TFLOP"), (1e9, "GFLOP"), (1e6, "MFLOP"), (1e3, "KFLOP"))
    for threshold, unit in units:
        if n >= threshold:
            value = n / threshold
            if n % int(threshold) == 0:
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
    return f"{n} FLOP"


def format_bytes(n: int) -> str:
    """Format byte count as human-readable string (KB/MB/GB)."""
    if n >= 1 << 30:
        return f"{n / (1 << 30):.1f}GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f}MB"
    return f"{n / (1 << 10):.0f}KB" if n >= 1 << 10 else f"{n}B"


def format_pct_change(before: float, after: float) -> str:
    """Format percentage change like ``+12%`` or ``-27%``."""
    if before == 0:
        return "0%" if after == 0 else "+inf%"
    change = (after - before) / before * 100
    sign = "+" if change > 0 else ""
    return f"{sign}{change:.0f}%"


def truncate_text(text: str, max_len: int = 60) -> str:
    """Truncate text at a word boundary with ``...`` suffix."""
    if len(text) <= max_len:
        return text
    cut = text[:max_len].rfind(" ")
    if cut < max_len // 2:
        cut = max_len
    return f"{text[:cut]}..."
