"""Hardware specifications for roofline analysis."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from sigma.hlo_analysis.perf._numeric import safe_div


@dataclasses.dataclass(frozen=True, slots=True)
class HardwareSpec:
    """Hardware performance characteristics for roofline modeling."""

    name: str
    peak_flops: float
    peak_bandwidth: float

    def to_json(self, path: str | Path) -> None:
        """Save hardware spec to a JSON file."""
        _ = Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> HardwareSpec:
        """Load hardware spec from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=data["name"],
            peak_flops=float(data["peak_flops"]),
            peak_bandwidth=float(data["peak_bandwidth"]),
        )

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity where compute = memory bound (FLOPs/byte)."""
        ridge: float = safe_div(self.peak_flops, self.peak_bandwidth, on_zero=0.0)
        return ridge


# ── Built-in presets (bf16/fp16 tensor core FLOP/s, HBM bandwidth) ──

A100_SXM = HardwareSpec("A100 SXM 80GB", peak_flops=312e12, peak_bandwidth=2.0e12)
A100_PCIE = HardwareSpec("A100 PCIe 80GB", peak_flops=312e12, peak_bandwidth=2.0e12)

H100_SXM = HardwareSpec("H100 SXM 80GB", peak_flops=1979e12, peak_bandwidth=3.35e12)
H100_PCIE = HardwareSpec("H100 PCIe 80GB", peak_flops=1500e12, peak_bandwidth=2.0e12)

TPU_V4 = HardwareSpec("TPU v4", peak_flops=275e12, peak_bandwidth=1.2e12)
TPU_V5E = HardwareSpec("TPU v5e", peak_flops=197e12, peak_bandwidth=0.8e12)

M3_MAX_CPU = HardwareSpec("Apple M3 Max CPU", peak_flops=1.282e12, peak_bandwidth=0.231e12)
