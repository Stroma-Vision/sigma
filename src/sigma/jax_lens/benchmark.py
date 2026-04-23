"""Hardware benchmarking via JAX microbenchmarks."""

from __future__ import annotations

import ctypes
import ctypes.util
import pathlib
import platform
import time
from collections.abc import Callable
from typing import Protocol

from sigma.hlo_analysis.perf import HardwareSpec

_DEFAULT_MATMUL_SIZES = (1024, 2048, 4096, 8192)
_DEFAULT_BW_SIZES = (1_000_000, 4_000_000, 16_000_000, 64_000_000)


class _DeviceLike(Protocol):
    """Minimal interface required by :func:`_device_name`."""

    platform: str
    device_kind: str


def _best_time(fn: Callable[[], object], warmup: int, repeats: int) -> float:
    """Warmup then return the shortest wall-clock time across *repeats* calls."""
    for _ in range(warmup):
        fn().block_until_ready()  # type: ignore[attr-defined]  # JAX arrays always have block_until_ready
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn().block_until_ready()  # type: ignore[attr-defined]  # JAX arrays always have block_until_ready
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
    return best


def _bench_matmul(n: int, warmup: int, repeats: int) -> float:
    """Benchmark square matmul, return best FLOP/s."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    a = jnp.ones((n, n), dtype=jnp.float32)
    b = jnp.ones((n, n), dtype=jnp.float32)
    elapsed = _best_time(jax.jit(lambda: a @ b), warmup, repeats)
    return 2.0 * n * n * n / elapsed


def _bench_bandwidth(n: int, warmup: int, repeats: int) -> float:
    """Benchmark elementwise add, return best bytes/s."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    a = jnp.ones(n, dtype=jnp.float32)
    elapsed = _best_time(jax.jit(lambda: a + a), warmup, repeats)
    # 2 reads + 1 write, 4 bytes each (f32)
    return 3.0 * n * 4 / elapsed


def _cpu_brand() -> str | None:
    """Detect CPU brand string from the OS."""
    system = platform.system()
    try:
        if system == "Darwin":
            libc_name = ctypes.util.find_library("c")
            if libc_name is None:
                return None
            libc = ctypes.CDLL(libc_name)
            buf = ctypes.create_string_buffer(256)
            size = ctypes.c_size_t(256)
            ret = libc.sysctlbyname(
                b"machdep.cpu.brand_string",
                buf,
                ctypes.byref(size),
                None,
                ctypes.c_size_t(0),
            )
            if ret == 0:
                return buf.value.decode()
        if system == "Linux":
            with pathlib.Path("/proc/cpuinfo").open(encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _device_name(device: _DeviceLike) -> str:
    """Build a descriptive device name."""
    if device.platform != "cpu" or device.device_kind != "cpu":
        return f"{device.platform}:{device.device_kind}"
    if brand := _cpu_brand():
        return brand
    return f"{device.platform}:{device.device_kind}"


def benchmark_hardware(
    warmup: int = 3,
    repeats: int = 5,
    matmul_sizes: tuple[int, ...] = _DEFAULT_MATMUL_SIZES,
    bandwidth_sizes: tuple[int, ...] = _DEFAULT_BW_SIZES,
) -> HardwareSpec:
    """Measure peak FLOP/s and memory bandwidth via JAX microbenchmarks.

    Runs size sweeps and takes the best result across sizes.

    Parameters
    ----------
        warmup: Number of warmup iterations per benchmark.
        repeats: Number of timed iterations per benchmark.
        matmul_sizes: Square matmul sizes to sweep for FLOP/s.
        bandwidth_sizes: Array sizes to sweep for bandwidth.

    Returns
    -------
        HardwareSpec with measured peak performance.
    """
    import jax  # noqa: PLC0415

    device = jax.devices()[0]
    name = _device_name(device)

    peak_flops = max(_bench_matmul(n, warmup, repeats) for n in matmul_sizes)
    peak_bw = max(_bench_bandwidth(n, warmup, repeats) for n in bandwidth_sizes)

    return HardwareSpec(name=name, peak_flops=peak_flops, peak_bandwidth=peak_bw)
