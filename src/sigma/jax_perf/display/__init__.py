"""Terminal output and human-facing formatting helpers for jax_perf."""

from __future__ import annotations

from sigma.jax_perf.display.formatting import (
    format_bytes,
    format_flops_short,
    format_pct_change,
    truncate_text,
)
from sigma.jax_perf.display.output import (
    JSON_SCHEMA_VERSION,
    enable_json_mode,
    output,
    print_table,
)
from sigma.jax_perf.display.profile import format_grouped_section

__all__ = [
    "JSON_SCHEMA_VERSION",
    "enable_json_mode",
    "format_bytes",
    "format_flops_short",
    "format_grouped_section",
    "format_pct_change",
    "output",
    "print_table",
    "truncate_text",
]
