"""Data model for performance profiling results."""

from __future__ import annotations

from dataclasses import dataclass

from sigma.hlo_analysis.perf._numeric import safe_div
from sigma.hlo_grammar import HloInstr


@dataclass(frozen=True, slots=True)
class FlopCount:
    """Known FLOP count for an instruction."""

    flops: int


@dataclass(frozen=True, slots=True)
class Unsupported:
    """Instruction whose FLOPs cannot be determined."""

    reason: str

    @property
    def flops(self) -> int:
        """Return 0 so callers can use .flops uniformly."""
        return 0


FlopResult = FlopCount | Unsupported


@dataclass(frozen=True, slots=True)
class MemoryBytes:
    """Bytes read and written by an instruction."""

    read_bytes: int
    written_bytes: int

    @property
    def total_bytes(self) -> int:
        """Total bytes transferred."""
        return self.read_bytes + self.written_bytes


@dataclass(frozen=True, slots=True)
class InstructionProfile:
    """Complete performance profile for a single instruction."""

    instruction: HloInstr
    flops: FlopResult
    memory: MemoryBytes
    effective_memory: MemoryBytes | None = (
        None  # None when instruction is not a fusion (non-fusions have no internal cache traffic to discount)
    )

    @property
    def active_memory(self) -> MemoryBytes:
        """Return effective memory if available, otherwise naive memory."""
        return self.effective_memory if self.effective_memory is not None else self.memory

    @property
    def arithmetic_intensity(self) -> float | None:
        """FLOPs / total bytes. None if unsupported or zero memory.

        Uses effective (fusion-discounted) memory when available.
        """
        if isinstance(self.flops, Unsupported):
            return None
        total = self.active_memory.total_bytes
        return safe_div(float(self.flops.flops), float(total), on_zero=None)

    @property
    def naive_arithmetic_intensity(self) -> float | None:
        """FLOPs / total naive bytes. None if unsupported or zero memory.

        Always uses naive (non-discounted) memory regardless of fusion analysis.
        """
        if isinstance(self.flops, Unsupported):
            return None
        total = self.memory.total_bytes
        return safe_div(float(self.flops.flops), float(total), on_zero=None)


@dataclass(frozen=True, slots=True)
class ComputationProfile:
    """Performance profile for a single computation."""

    computation_name: str
    is_entry: bool
    instruction_profiles: tuple[InstructionProfile, ...]

    @property
    def total_flops(self) -> int:
        """Sum of all FLOPs (unsupported counted as 0)."""
        return sum(p.flops.flops for p in self.instruction_profiles)

    @property
    def total_read_bytes(self) -> int:
        """Sum of bytes read."""
        return sum(p.memory.read_bytes for p in self.instruction_profiles)

    @property
    def total_written_bytes(self) -> int:
        """Sum of bytes written."""
        return sum(p.memory.written_bytes for p in self.instruction_profiles)


@dataclass(frozen=True, slots=True)
class ModuleProfile:
    """Aggregated performance profile for an entire module."""

    computation_profiles: tuple[ComputationProfile, ...]
    dtype_warnings: tuple[str, ...]

    @property
    def instruction_profiles(self) -> tuple[InstructionProfile, ...]:
        """Flattened instruction profiles across all computations."""
        return tuple(ip for cp in self.computation_profiles for ip in cp.instruction_profiles)

    @property
    def total_flops(self) -> int:
        """Sum of all FLOPs (unsupported counted as 0)."""
        return sum(cp.total_flops for cp in self.computation_profiles)

    @property
    def total_supported_flops(self) -> int:
        """Sum of FLOPs from supported instructions only."""
        return sum(p.flops.flops for p in self.instruction_profiles if isinstance(p.flops, FlopCount))

    @property
    def total_read_bytes(self) -> int:
        """Sum of bytes read."""
        return sum(cp.total_read_bytes for cp in self.computation_profiles)

    @property
    def total_written_bytes(self) -> int:
        """Sum of bytes written."""
        return sum(cp.total_written_bytes for cp in self.computation_profiles)

    @property
    def unsupported_ops(self) -> tuple[str, ...]:
        """Opcodes that could not be profiled."""
        return tuple(p.instruction.opcode for p in self.instruction_profiles if isinstance(p.flops, Unsupported))
