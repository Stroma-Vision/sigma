"""``jax-perf verify`` -- Check numerical equivalence before/after a change."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import typer

from sigma.jax_perf.cache import Fixture, PerfCache, load_fixture
from sigma.jax_perf.display import enable_json_mode, output
from sigma.jax_perf.schema import VerifyResult, VerifySampleDict


def _format_verify_summary(data: dict[str, Any]) -> str:
    """Build the one-line summary for verify output."""
    result = data.get("result", "?")
    samples = data.get("samples", [])
    n_samples = data.get("n_samples", "?")
    max_diffs = [s["max_diff"] for s in samples if isinstance(s.get("max_diff"), float)]
    overall = max(max_diffs, default=None)

    if result == "STRUCTURE_MISMATCH":
        return "MISMATCH -- output structure mismatch"
    if result == "CRASH":
        n_crashed = sum(1 for s in samples if s.get("status") == "crash")
        exc_types = {s.get("exception_type", "Exception") for s in samples if s.get("status") == "crash"}
        return f"CRASH -- {n_crashed}/{n_samples} samples crashed: {', '.join(sorted(exc_types))}"
    diff_part = f", max_diff={overall:.2e}" if overall is not None else ""
    if result == "MISMATCH":
        n_failed = sum(1 for s in samples if not s.get("passed", False))
        return f"MISMATCH -- {n_failed}/{n_samples} samples failed{diff_part} (atol={data.get('atol', '?')}, rtol={data.get('rtol', '?')})"
    if result == "PASS":
        return f"PASS -- {n_samples}/{n_samples} samples{diff_part} (atol={data.get('atol', '?')}, rtol={data.get('rtol', '?')})"
    return f"{result}"


def _format_sample_line(sample: dict[str, Any]) -> str:
    """Format a single sample line for human-readable verify output."""
    idx = sample.get("index", "?")
    status = sample.get("status", "pass" if sample.get("passed") else "mismatch")
    max_diff = sample.get("max_diff")

    if status == "crash":
        return f"  Sample {idx}:  CRASH: {sample.get('exception_type', 'Exception')}"
    if status == "pass":
        if isinstance(max_diff, float):
            return f"  Sample {idx}:  +  max_diff={max_diff:.2e}"
        return f"  Sample {idx}:  +"
    if isinstance(max_diff, float):
        return f"  Sample {idx}:  MISMATCH: max_diff={max_diff:.2e}"
    return f"  Sample {idx}:  MISMATCH"


def _format_verify_human(data: dict[str, Any]) -> str:
    """Human-readable verify output."""
    lines = [f"  {_format_verify_summary(data)}"]
    lines.extend(_format_sample_line(s) for s in data.get("samples", []))
    return "\n".join(lines)


def _load_git_fixture(fixture_path: str, git_ref: str, git_tmpdirs: list[str]) -> tuple[Fixture, str]:
    """Extract a fixture file at a git revision and load it.

    Returns (Fixture, content_hash) where content_hash is the SHA-256 of the file
    content at that revision (for verify token keying).
    """
    p = Path(fixture_path).resolve()

    # Compute the repo-relative path
    try:
        repo_root = (
            subprocess
            .check_output(
                ["git", "rev-parse", "--show-toplevel"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
        rel_path = str(p.relative_to(repo_root))
    except (subprocess.SubprocessError, FileNotFoundError, ValueError):
        typer.echo(
            f"Error: Cannot determine repo-relative path for {fixture_path}. Is the file inside a git repository?",
            err=True,
        )
        raise typer.Exit(1) from None

    # Extract file content at the given revision
    try:
        content = subprocess.check_output(
            ["git", "show", f"{git_ref}:{rel_path}"],
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        stderr_msg = exc.stderr.decode().strip() if exc.stderr else ""
        typer.echo(
            f"Error: Cannot extract {rel_path} at git ref '{git_ref}'.\n  {stderr_msg}",
            err=True,
        )
        raise typer.Exit(1) from None
    except FileNotFoundError:
        typer.echo("Error: git is not available on this system.", err=True)
        raise typer.Exit(1) from None

    content_hash = hashlib.sha256(content).hexdigest()[:16]

    # Write to a temp file and load as fixture
    tmpdir = tempfile.mkdtemp(prefix="jaxperf_verify_")
    git_tmpdirs.append(tmpdir)
    tmp_file = Path(tmpdir) / p.name
    tmp_file.write_bytes(content)

    return load_fixture(str(tmp_file)), content_hash


def _get_fixture_inputs(fx: Fixture, rng_key: Any) -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
    """Get inputs from a fixture, using sample_inputs if available."""
    if fx.has_sample_inputs:
        return fx.sample_inputs(rng_key)
    return fx.fn, fx.args, fx.kwargs


def _compare_leaves(
    before_leaves: list[Any], after_leaves: list[Any], atol: float, rtol: float, jnp: Any
) -> tuple[bool, float]:
    """Compare flattened PyTree leaves. Returns (passed, max_diff)."""
    max_diff = 0.0
    passed = True
    for b_leaf, a_leaf in zip(before_leaves, after_leaves, strict=True):
        if hasattr(b_leaf, "dtype") and hasattr(a_leaf, "dtype"):
            if not jnp.allclose(b_leaf, a_leaf, atol=atol, rtol=rtol):
                passed = False
            max_diff = max(max_diff, float(jnp.max(jnp.abs(b_leaf - a_leaf))))
        elif b_leaf != a_leaf:
            passed = False
    return passed, max_diff


def _run_fixture(fx: Fixture, rng_key: Any, jax: Any) -> Any:
    """Get inputs from a fixture and run through JIT."""
    fn, args, kwargs = _get_fixture_inputs(fx, rng_key)
    jit_kw: dict[str, Any] = {}
    if fx.static_argnums is not None:
        jit_kw["static_argnums"] = fx.static_argnums
    return jax.jit(fn, **jit_kw)(*args, **kwargs)


def _compare_sample(
    before_fx: Fixture, after_fx: Fixture, rng_key: Any, jax: Any, jnp: Any, atol: float, rtol: float
) -> dict[str, Any]:
    """Compare a single sample between before and after fixtures."""
    before_leaves, before_treedef = jax.tree.flatten(_run_fixture(before_fx, rng_key, jax))
    after_leaves, after_treedef = jax.tree.flatten(_run_fixture(after_fx, rng_key, jax))

    if str(before_treedef) != str(after_treedef):
        return {
            "passed": False,
            "status": "mismatch",
            "error": "Output structure mismatch",
            "before_structure": str(before_treedef),
            "after_structure": str(after_treedef),
        }

    passed, max_diff = _compare_leaves(before_leaves, after_leaves, atol, rtol, jnp)
    status = "pass" if passed else "mismatch"
    return {"passed": passed, "status": status, "max_diff": max_diff}


def _run_verify_samples(
    before_fx: Fixture,
    after_fx: Fixture,
    samples: int,
    atol: float,
    rtol: float,
    jax: Any,
    jnp: Any,
) -> tuple[list[VerifySampleDict], bool]:
    """Run sample comparisons between before and after fixtures.

    Returns (sample_results, all_passed).
    """
    sample_results: list[VerifySampleDict] = []
    all_passed = True

    for i in range(samples):
        rng_key = jax.random.key(i)

        try:
            result = _compare_sample(before_fx, after_fx, rng_key, jax, jnp, atol, rtol)
        except Exception as e:
            sample_entry: VerifySampleDict = {
                "index": i + 1,
                "passed": False,
                "status": "crash",
                "error": str(e),
                "exception_type": type(e).__name__,
            }
            sample_results.append(sample_entry)
            all_passed = False
            continue

        sample_entry = VerifySampleDict(
            index=i + 1,
            passed=result["passed"],
            status=result["status"],
        )
        if "max_diff" in result:
            sample_entry["max_diff"] = result["max_diff"]
        if "error" in result:
            sample_entry["error"] = result["error"]
        if "before_structure" in result:
            sample_entry["before_structure"] = result["before_structure"]
        if "after_structure" in result:
            sample_entry["after_structure"] = result["after_structure"]
        if not sample_entry["passed"]:
            all_passed = False
        sample_results.append(sample_entry)

    return sample_results, all_passed


def _save_verify_token(
    fixture: str,
    before_hash: str,
    after_hash: str,
    device: str,
    samples: int,
    atol: float,
    rtol: float,
) -> None:
    """Write a verify pass token to the cache."""
    cache = PerfCache()
    cache.save_verify_token(
        before_hash,
        after_hash,
        device,
        {
            "fixture": fixture,
            "result": "PASS",
            "n_samples": samples,
            "atol": atol,
            "rtol": rtol,
            "device": device,
        },
    )


def _hash_fixture_content(fx: Fixture) -> str:
    """Compute a content hash for a fixture."""
    from sigma.jax_perf.cache import hash_file_content  # noqa: PLC0415

    return hash_file_content(fx.path, fx.name)


def _load_ref_fixture(fixture: str, ref: str, git_tmpdirs: list[str]) -> tuple[Fixture, str | None]:
    """Load a fixture from a ref string. Returns (Fixture, content_hash_or_None)."""
    if ref.startswith("git:"):
        git_ref = ref[4:]  # strip "git:" prefix
        fx, content_hash = _load_git_fixture(fixture, git_ref, git_tmpdirs)
        return fx, content_hash
    path = fixture if ref == "working-tree" else ref
    return load_fixture(path), None


def _resolve_tolerance(atol: float | None, rtol: float | None, before_fx: Fixture) -> tuple[float, float]:
    """Resolve tolerance values, using fixture defaults when CLI values are None."""
    if atol is None:
        atol = before_fx.tolerance.get("atol", 1e-5) if before_fx.tolerance else 1e-5
    if rtol is None:
        rtol = before_fx.tolerance.get("rtol", 1e-5) if before_fx.tolerance else 1e-5
    return atol, rtol


def _classify_result(sample_results: list[VerifySampleDict], all_passed: bool) -> str:
    """Determine the overall result string from sample results.

    Returns one of: ``"PASS"``, ``"CRASH"``, ``"STRUCTURE_MISMATCH"``, ``"MISMATCH"``.
    ``"CRASH"`` takes priority over ``"MISMATCH"`` when both occur.
    """
    if all_passed:
        return "PASS"
    if any(s.get("error", "").startswith("Output structure") for s in sample_results):
        return "STRUCTURE_MISMATCH"
    if any(s.get("status") == "crash" for s in sample_results):
        return "CRASH"
    return "MISMATCH"


def verify(
    fixture: str = typer.Argument(..., help="Path to fixture file"),
    before_ref: str = typer.Option("working-tree", "--before", help="Before reference (fixture path or git:REF)"),
    after_ref: str = typer.Option("working-tree", "--after", help="After reference (fixture path or git:REF)"),
    atol: float | None = typer.Option(None, "--atol", help="Absolute tolerance"),
    rtol: float | None = typer.Option(None, "--rtol", help="Relative tolerance"),
    samples: int = typer.Option(5, "--samples", help="Number of samples to run"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Check numerical equivalence before/after a change."""
    if json_output:
        enable_json_mode()
    try:
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415
    except ImportError:
        typer.echo("Error: JAX is not installed.", err=True)
        raise typer.Exit(1) from None

    git_tmpdirs: list[str] = []

    try:
        before_fx, before_content_hash = _load_ref_fixture(fixture, before_ref, git_tmpdirs)
        after_fx, after_content_hash = _load_ref_fixture(fixture, after_ref, git_tmpdirs)

        resolved_atol, resolved_rtol = _resolve_tolerance(atol, rtol, before_fx)

        sample_results, all_passed = _run_verify_samples(
            before_fx, after_fx, samples, resolved_atol, resolved_rtol, jax, jnp
        )

        result_str = _classify_result(sample_results, all_passed)

        before_hash = before_content_hash or _hash_fixture_content(before_fx)
        after_hash = after_content_hash or _hash_fixture_content(after_fx)

        try:
            device = str(jax.devices()[0])
        except Exception:
            device = "unknown"

        verify_result = VerifyResult(
            fixture_name=before_fx.name,
            n_samples=samples,
            atol=resolved_atol,
            rtol=resolved_rtol,
            samples=tuple(sample_results),
            result=result_str,
            device=device,
        )

        if all_passed:
            _save_verify_token(fixture, before_hash, after_hash, device, samples, resolved_atol, resolved_rtol)

        output(verify_result.to_dict(), json_output, _format_verify_human, command="verify")

        if not all_passed:
            raise typer.Exit(1)

    finally:
        for tmpdir in git_tmpdirs:
            shutil.rmtree(tmpdir, ignore_errors=True)
