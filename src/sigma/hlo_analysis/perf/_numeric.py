"""Finiteness-safe numeric helpers for perf analysis.

Ratio computations in perf (roofline intensity, bandwidth utilization,
cost percentages) can produce NaN or Inf from zero denominators or
degenerate inputs. This module centralizes the discipline: callers
that want a ratio call safe_div, and callers constructing a result
type with a ratio field validate finiteness at construction via
check_finite.
"""

from __future__ import annotations

import math


def safe_div[T](num: float, den: float, *, on_zero: T) -> float | T:
    """Divide `num` by `den`, returning `on_zero` when `den` is zero.

    Raises ValueError if either input is non-finite — degenerate inputs
    should not reach arithmetic silently.
    """
    if not math.isfinite(num):
        msg = f"numerator is not finite: {num}"
        raise ValueError(msg)
    if not math.isfinite(den):
        msg = f"denominator is not finite: {den}"
        raise ValueError(msg)
    if not den:  # exact zero check; den is guaranteed finite at this point
        return on_zero
    return num / den


def pct(part: float, total: float) -> float:
    """Percentage of `part` within `total`, returning 0.0 when total is zero.

    Thin wrapper over safe_div: handles the common case where callers
    want a percentage with zero-denominator falling to 0.0.
    """
    return safe_div(part * 100.0, total, on_zero=0.0)


def check_finite(value: float, *, field: str) -> None:
    """Raise ValueError if `value` is NaN or Inf.

    Intended for use in dataclass `__post_init__` to reject non-finite
    values at result-type construction.
    """
    if not math.isfinite(value):
        msg = f"{field} is not finite: {value}"
        raise ValueError(msg)
