"""jax-perf HLO analysis commands: profile, hlo, diff, inspect, slice."""

from __future__ import annotations

from sigma.jax_perf.commands.hlo.diff import diff
from sigma.jax_perf.commands.hlo.hlo import hlo
from sigma.jax_perf.commands.hlo.inspect_cmd import inspect
from sigma.jax_perf.commands.hlo.profile import profile
from sigma.jax_perf.commands.hlo.slice_cmd import slice_cmd

__all__ = [
    "diff",
    "hlo",
    "inspect",
    "profile",
    "slice_cmd",
]
