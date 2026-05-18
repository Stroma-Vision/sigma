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
        _ = Path(path).write_text(
            json.dumps(dataclasses.asdict(self), indent=2), encoding="utf-8"
        )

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

A100_SXM = HardwareSpec("A100 SXM 80GB", peak_flops=19.5e12, peak_bandwidth=2.039e12)
A100_PCIE = HardwareSpec("A100 PCIe 80GB", peak_flops=19.5e12, peak_bandwidth=1.935e12)

H100_SXM = HardwareSpec("H100 SXM 80GB", peak_flops=67e12, peak_bandwidth=3.35e12)
H100_PCIE = HardwareSpec("H100 PCIe 80GB", peak_flops=51e12, peak_bandwidth=2.0e12)

RTX_A6000 = HardwareSpec("RTX A6000", peak_flops=38.7e12, peak_bandwidth=768e9)

TPU_V4 = HardwareSpec("TPU v4", peak_flops=137e12, peak_bandwidth=1.2e12)
TPU_V5E = HardwareSpec("TPU v5e", peak_flops=98e12, peak_bandwidth=0.8e12)

JETSON_NANO = HardwareSpec(
    "Jetson Nano (Maxwell)", peak_flops=0.472e12, peak_bandwidth=25.6e9
)
JETSON_ORIN_NANO = HardwareSpec(
    "Jetson Orin Nano", peak_flops=5e12, peak_bandwidth=102e9
)
JETSON_ORIN_NX_16GB = HardwareSpec(
    "Jetson Orin NX 16GB", peak_flops=10e12, peak_bandwidth=102.4e9
)
JETSON_ORIN_NX_8GB = HardwareSpec(
    "Jetson Orin NX 8GB", peak_flops=7e12, peak_bandwidth=102.4e9
)

M3_MAX_CPU = HardwareSpec(
    "Apple M3 Max CPU", peak_flops=1.282e12, peak_bandwidth=0.231e12
)
