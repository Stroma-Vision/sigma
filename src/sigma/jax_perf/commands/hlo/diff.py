"""``jax-perf diff`` -- Semantic HLO comparison between two compilations."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from sigma.jax_perf.cache import Fixture, load_fixture
from sigma.pyscope.source import read_source_line

if TYPE_CHECKING:
    from collections.abc import Callable

    from sigma.hlo_analysis import ExtractionResult
    from sigma.hlo_analysis.perf import HardwareSpec, InstructionProfile, ModuleProfile, RooflinePoint
    from sigma.hlo_grammar import HloComp, HloInstr, HloMod

from sigma.hlo_analysis import SourceLocationMap
from sigma.jax_perf.display import (
    enable_json_mode,
    format_bytes,
    format_pct_change,
    output,
    truncate_text,
)
from sigma.jax_perf.schema import (
    DiffChangedEntry,
    DiffEntry,
    DiffFusionAddedDict,
    DiffFusionRemovedDict,
    DiffFusionSummary,
    DiffLineDelta,
    DiffResult,
)
from sigma.jax_perf.utils import resolve_hw

_format_bytes = format_bytes
_truncate = truncate_text

# ---------------------------------------------------------------------------
# Fingerprinting (#7 finer fingerprint)
# ---------------------------------------------------------------------------

_FP = tuple[str, tuple[int | str, ...], tuple[tuple[int | str, ...], ...]]
_COARSE_FP = tuple[str, tuple[int | str, ...]]


def _fingerprint(inst: HloInstr, comp: HloComp | None = None) -> _FP:
    """Create a fine fingerprint: ``(opcode, output_dims, operand_shapes)``."""
    output_dims = tuple(inst.shape.dims)
    if comp is not None:
        operand_shapes = tuple(
            tuple(comp.instruction_map[name].shape.dims) for name in inst.operand_names if name in comp.instruction_map
        )
        return (str(inst.opcode), output_dims, operand_shapes)
    return (str(inst.opcode), output_dims, ())


def _coarse_fp(fp: _FP) -> _COARSE_FP:
    return (fp[0], fp[1])


def _build_comp_map(module: HloMod) -> dict[str, HloComp]:
    """Map instruction name -> its containing computation."""
    return {inst.name: comp for comp in module.computations for inst in comp.instructions}


# ---------------------------------------------------------------------------
# HLO extraction helpers
# ---------------------------------------------------------------------------


def _extract_hlo_live(fx: Fixture) -> ExtractionResult:
    """Extract HLO from a loaded fixture by JIT-compiling."""
    try:
        from sigma.jax_lens.extraction import extract_hlo  # noqa: PLC0415
    except ImportError as e:
        typer.echo("Error: jax-lens or JAX not installed.", err=True)
        raise typer.Exit(1) from e

    return extract_hlo(fx.fn, *fx.args, static_argnums=fx.static_argnums, **fx.kwargs)


def _load_git_fixture(fixture_path: str, git_ref: str) -> tuple[Fixture, str]:
    """Extract a fixture file at a git revision and load it.

    Returns ``(Fixture, tmpdir)`` -- caller must clean up tmpdir.
    """
    p = Path(fixture_path).resolve()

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
    except (subprocess.SubprocessError, FileNotFoundError, ValueError) as e:
        typer.echo(
            f"Error: Cannot determine repo-relative path for {fixture_path}. Is the file inside a git repository?",
            err=True,
        )
        raise typer.Exit(1) from e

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
        raise typer.Exit(1) from exc
    except FileNotFoundError as exc:
        typer.echo("Error: git is not available on this system.", err=True)
        raise typer.Exit(1) from exc

    tmpdir = tempfile.mkdtemp(prefix="jaxperf_diff_")
    tmp_file = Path(tmpdir) / p.name
    tmp_file.write_bytes(content)

    return load_fixture(str(tmp_file)), tmpdir


def _count_fusions(module: HloMod) -> int:
    """Count fusion instructions in a module."""
    return sum(str(inst.opcode) == "fusion" for inst in module.all_instructions)


# ---------------------------------------------------------------------------
# Fingerprint matching (#2 changed, #7 finer fingerprint)
# ---------------------------------------------------------------------------


def _build_fp_flops(module: HloMod, profile: ModuleProfile) -> tuple[Counter[_FP], dict[_FP, int]]:
    """Build fingerprint counts and per-fingerprint total FLOPs."""
    ip_map = {ip.instruction.name: ip for ip in profile.instruction_profiles}
    comp_map = _build_comp_map(module)

    fps: Counter[_FP] = Counter()
    fp_flops: dict[_FP, int] = defaultdict(int)
    for inst in module.all_instructions:
        fp = _fingerprint(inst, comp_map.get(inst.name))
        fps[fp] += 1
        ip = ip_map.get(inst.name)
        fp_flops[fp] += ip.flops.flops if ip else 0
    return fps, fp_flops


def _source_lines_for_fp(
    module: HloMod,
    locs: SourceLocationMap,
    fp: _FP,
) -> tuple[int, ...]:
    """Collect source lines for instructions matching a fingerprint."""
    comp_map = _build_comp_map(module)
    src_lines: set[int] = set()
    for inst in module.all_instructions:
        if _fingerprint(inst, comp_map.get(inst.name)) == fp:
            loc = locs.get(inst.name)
            sl = loc.line if loc else inst.source_line
            if sl is not None:
                src_lines.add(sl)
    return tuple(sorted(src_lines))


def _match_fine_fps(
    before_fps: Counter[_FP],
    after_fps: Counter[_FP],
    before_fp_flops: dict[_FP, int],
    after_fp_flops: dict[_FP, int],
) -> tuple[list[DiffChangedEntry], Counter[_FP], Counter[_FP]]:
    """First pass: match fine fingerprints present in both versions.

    Returns ``(changed, unmatched_before, unmatched_after)``.
    """
    changed: list[DiffChangedEntry] = []
    unmatched_before: Counter[_FP] = Counter()
    unmatched_after: Counter[_FP] = Counter()

    for fp in before_fps | after_fps:
        b_count = before_fps[fp]
        a_count = after_fps[fp]
        if b_count > 0 and a_count > 0 and b_count != a_count:
            significant = before_fp_flops.get(fp, 0) > 0 or after_fp_flops.get(fp, 0) > 0

            changed.append(
                DiffChangedEntry(
                    opcode=fp[0],
                    shape_dims=fp[1],
                    before_count=b_count,
                    after_count=a_count,
                    before_flops=before_fp_flops.get(fp, 0),
                    after_flops=after_fp_flops.get(fp, 0),
                    significant=significant,
                )
            )
        elif b_count > 0 and a_count == 0:
            unmatched_before[fp] = b_count
        elif a_count > 0 and b_count == 0:
            unmatched_after[fp] = a_count

    return changed, unmatched_before, unmatched_after


def _match_coarse_fps(
    unmatched_before: Counter[_FP],
    unmatched_after: Counter[_FP],
    before_fp_flops: dict[_FP, int],
    after_fp_flops: dict[_FP, int],
) -> list[DiffChangedEntry]:
    """Second pass: match unmatched FPs by coarse fingerprint (opcode + output dims)."""
    coarse_before: dict[_COARSE_FP, list[_FP]] = defaultdict(list)
    coarse_after: dict[_COARSE_FP, list[_FP]] = defaultdict(list)
    for fp in unmatched_before:
        coarse_before[_coarse_fp(fp)].append(fp)
    for fp in unmatched_after:
        coarse_after[_coarse_fp(fp)].append(fp)

    changed: list[DiffChangedEntry] = []
    for cfp in set(coarse_before) & set(coarse_after):
        b_fps = coarse_before[cfp]
        a_fps = coarse_after[cfp]
        b_total_count = sum(unmatched_before[fp] for fp in b_fps)
        a_total_count = sum(unmatched_after[fp] for fp in a_fps)
        b_total_flops = sum(before_fp_flops.get(fp, 0) for fp in b_fps)
        a_total_flops = sum(after_fp_flops.get(fp, 0) for fp in a_fps)
        changed.append(
            DiffChangedEntry(
                opcode=cfp[0],
                shape_dims=cfp[1],
                before_count=b_total_count,
                after_count=a_total_count,
                before_flops=b_total_flops,
                after_flops=a_total_flops,
                significant=b_total_flops > 0 or a_total_flops > 0,
            )
        )
        for fp in b_fps:
            del unmatched_before[fp]
        for fp in a_fps:
            del unmatched_after[fp]

    return changed


def _build_diff_entries(
    unmatched: Counter[_FP], all_fps: Counter[_FP], fp_flops: dict[_FP, int], module: HloMod, locs: SourceLocationMap
) -> list[DiffEntry]:
    """Build DiffEntry list from remaining unmatched fingerprints."""
    entries: list[DiffEntry] = []
    for fp in unmatched:
        count = unmatched[fp]
        total_count = all_fps[fp]
        total_flops = fp_flops.get(fp, 0)
        per_inst = total_flops // total_count if total_count > 0 else 0
        entries.append(
            DiffEntry(
                opcode=fp[0],
                shape_dims=fp[1],
                count=count,
                total_flops=per_inst * count,
                source_lines=_source_lines_for_fp(module, locs, fp),
                significant=total_flops > 0,
            )
        )
    entries.sort(key=lambda e: e.total_flops, reverse=True)
    return entries


def _compute_instruction_diff(
    before_module: HloMod,
    after_module: HloMod,
    before_profile: ModuleProfile,
    after_profile: ModuleProfile,
    before_locs: SourceLocationMap,
    after_locs: SourceLocationMap,
) -> tuple[list[DiffEntry], list[DiffEntry], list[DiffChangedEntry]]:
    """Compute added/removed/changed instruction groups via fingerprint counts."""
    before_fps, before_fp_flops = _build_fp_flops(before_module, before_profile)
    after_fps, after_fp_flops = _build_fp_flops(after_module, after_profile)

    changed, unmatched_before, unmatched_after = _match_fine_fps(
        before_fps,
        after_fps,
        before_fp_flops,
        after_fp_flops,
    )
    changed.extend(
        _match_coarse_fps(
            unmatched_before,
            unmatched_after,
            before_fp_flops,
            after_fp_flops,
        )
    )

    removed = _build_diff_entries(unmatched_before, before_fps, before_fp_flops, before_module, before_locs)
    added = _build_diff_entries(unmatched_after, after_fps, after_fp_flops, after_module, after_locs)
    changed.sort(key=lambda e: abs(e.before_flops - e.after_flops), reverse=True)
    return removed, added, changed


# ---------------------------------------------------------------------------
# Per-source-line cost deltas (#5 roofline support)
# ---------------------------------------------------------------------------


def _aggregate_line_data(
    module: HloMod | None,
    ip_map: dict[str, InstructionProfile],
    locs: SourceLocationMap,
    roofline_map: dict[str, RooflinePoint],
) -> tuple[dict[tuple[str, int], int], dict[tuple[str, int], list[str]]]:
    """Aggregate FLOPs and bounds per (file, line) for one version."""
    line_flops: dict[tuple[str, int], int] = defaultdict(int)
    line_bounds: dict[tuple[str, int], list[str]] = defaultdict(list)
    if module is None:
        return line_flops, line_bounds
    for inst in module.all_instructions:
        loc = locs.get(inst.name)
        src_file = loc.file if loc else inst.source_file
        src_line = loc.line if loc else inst.source_line
        if src_file and src_line:
            ip = ip_map.get(inst.name)
            line_flops[src_file, src_line] += ip.flops.flops if ip else 0
            rp = roofline_map.get(inst.name)
            if rp is not None:
                line_bounds[src_file, src_line].append(rp.bound)
    return line_flops, line_bounds


def _build_roofline_map(profile: ModuleProfile, hw_spec: HardwareSpec | None) -> dict[str, RooflinePoint]:
    """Build instruction-name -> RooflinePoint map if hw_spec provided."""
    if hw_spec is None:
        return {}
    from sigma.hlo_analysis.perf import classify_roofline  # noqa: PLC0415

    return {rp.instruction_name: rp for rp in classify_roofline(profile, hw_spec)}


def _resolve_bound(bounds: list[str]) -> str | None:
    """Aggregate multiple bound classifications into one."""
    if unique := set(bounds) - {"unknown"}:
        return unique.pop() if len(unique) == 1 else "mixed"
    return None


def _build_line_deltas(  # noqa: PLR0914
    before_extraction: ExtractionResult,
    after_extraction: ExtractionResult,
    before_profile: ModuleProfile,
    after_profile: ModuleProfile,
    hw_spec: HardwareSpec | None = None,
) -> list[DiffLineDelta]:
    """Build per-source-line cost deltas between two compilations."""
    from sigma.hlo_analysis import extract_source_locations  # noqa: PLC0415

    before_module = before_extraction.post_opt_module or before_extraction.pre_opt_module
    after_module = after_extraction.post_opt_module or after_extraction.pre_opt_module
    before_raw = (
        before_extraction.post_opt_text if before_extraction.post_opt_module else before_extraction.pre_opt_text
    )
    after_raw = after_extraction.post_opt_text if after_extraction.post_opt_module else after_extraction.pre_opt_text

    before_ip = {ip.instruction.name: ip for ip in before_profile.instruction_profiles}
    after_ip = {ip.instruction.name: ip for ip in after_profile.instruction_profiles}

    before_locs = extract_source_locations(before_module, before_raw or "") if before_module else {}
    after_locs = extract_source_locations(after_module, after_raw or "") if after_module else {}

    before_roofline = _build_roofline_map(before_profile, hw_spec)
    after_roofline = _build_roofline_map(after_profile, hw_spec)

    before_flops, before_bounds = _aggregate_line_data(before_module, before_ip, before_locs, before_roofline)
    after_flops, after_bounds = _aggregate_line_data(after_module, after_ip, after_locs, after_roofline)

    all_keys = set(before_flops.keys()) | set(after_flops.keys())
    deltas: list[DiffLineDelta] = []
    for file, line in sorted(all_keys):
        bf = before_flops.get((file, line), 0)
        af = after_flops.get((file, line), 0)
        b_bound = _resolve_bound(before_bounds.get((file, line), []))
        a_bound = _resolve_bound(after_bounds.get((file, line), []))
        if bf == af and b_bound == a_bound:
            continue
        deltas.append(
            DiffLineDelta(
                file=file,
                line=line,
                source_text=read_source_line(file, line),
                before_flops=bf,
                after_flops=af,
                before_bound=b_bound,
                after_bound=a_bound,
            )
        )

    deltas.sort(key=lambda d: abs(d.before_flops - d.after_flops), reverse=True)
    return deltas


# ---------------------------------------------------------------------------
# Fusion diff (#6)
# ---------------------------------------------------------------------------

_FUSION_FP = tuple[str, str]  # (kind, op_count_bucket)
_OP_COUNT_BUCKETS = [(1, 3, "1-3"), (4, 8, "4-8"), (9, 16, "9-16"), (17, 10000, "17+")]


def _op_count_bucket(n: int) -> str:
    return next((label for lo, hi, label in _OP_COUNT_BUCKETS if lo <= n <= hi), "17+")


def _fusion_inner_count(inst: HloInstr, module: HloMod) -> int:
    """Get inner computation op count for a fusion instruction."""
    if calls := getattr(inst, "calls", ""):
        comp = module.resolve_computation(calls)
        if comp is not None:
            return len(comp.instructions)
    for ref in inst.computation_refs.values():
        comp = module.resolve_computation(ref)
        if comp is not None:
            return len(comp.instructions)
    return 0


def _fusion_fingerprint(inst: HloInstr, module: HloMod) -> _FUSION_FP:
    """Create a fusion fingerprint from (kind, op_count_bucket)."""
    kind = str(getattr(inst, "kind", "unknown"))
    return (kind, _op_count_bucket(_fusion_inner_count(inst, module)))


def _collect_fusion_fps(
    fusions: list[HloInstr],
    module: HloMod,
) -> tuple[Counter[_FUSION_FP], dict[_FUSION_FP, list[dict[str, Any]]]]:
    """Build fusion fingerprint counts and detail lists."""
    fps: Counter[_FUSION_FP] = Counter()
    details: dict[_FUSION_FP, list[dict[str, Any]]] = defaultdict(list)
    for inst in fusions:
        fp = _fusion_fingerprint(inst, module)
        fps[fp] += 1
        details[fp].append({
            "name": inst.name,
            "kind": fp[0],
            "inner_ops": _fusion_inner_count(inst, module),
        })
    return fps, details


def _compute_fusion_diff(
    before_module: HloMod,
    after_module: HloMod,
) -> DiffFusionSummary:
    """Compare fusions by their inner computation structure."""
    before_fusions = [i for i in before_module.all_instructions if str(i.opcode) == "fusion"]
    after_fusions = [i for i in after_module.all_instructions if str(i.opcode) == "fusion"]

    before_fps, _ = _collect_fusion_fps(before_fusions, before_module)
    after_fps, after_details = _collect_fusion_fps(after_fusions, after_module)

    matched = 0
    removed_info: list[DiffFusionRemovedDict] = []
    added_info: list[DiffFusionAddedDict] = []

    for fp in before_fps | after_fps:
        b, a = before_fps[fp], after_fps[fp]
        kind, bucket = fp
        matched += min(b, a)
        if b > a:
            removed_info.append({"kind": kind, "bucket": bucket, "count": b - a})
        elif a > b:
            max_ops = max((d["inner_ops"] for d in after_details[fp]), default=0)
            added_info.append({"kind": kind, "bucket": bucket, "count": a - b, "max_inner_ops": max_ops})

    removed_info.sort(key=lambda d: d["count"], reverse=True)
    added_info.sort(key=lambda d: d["count"], reverse=True)

    return DiffFusionSummary(
        before_count=len(before_fusions),
        after_count=len(after_fusions),
        matched=matched,
        removed_details=tuple(removed_info),
        added_details=tuple(added_info),
    )


# ---------------------------------------------------------------------------
# Human output formatter — sub-sections
# ---------------------------------------------------------------------------


def _fmt_summary(data: dict[str, Any], format_flops: Callable[[int], str]) -> list[str]:
    """Format the top-level summary section."""
    b_ops, a_ops = data.get("before_ops", 0), data.get("after_ops", 0)
    b_flops, a_flops = data.get("before_flops", 0), data.get("after_flops", 0)
    b_rb, a_rb = data.get("before_read_bytes", 0), data.get("after_read_bytes", 0)
    b_wb, a_wb = data.get("before_written_bytes", 0), data.get("after_written_bytes", 0)
    b_fus, a_fus = data.get("before_fusions", 0), data.get("after_fusions", 0)

    return [
        f"  HLO diff: {data.get('before_fixture', '?')} -> {data.get('after_fixture', '?')}",
        "  " + "\u2500" * 40,
        f"  Ops:     {b_ops} -> {a_ops} ({format_pct_change(b_ops, a_ops)})",
        f"  FLOPs:   {format_flops(b_flops)} -> {format_flops(a_flops)} ({format_pct_change(b_flops, a_flops)})",
        (
            f"  Memory:  R:{_format_bytes(b_rb)} -> R:{_format_bytes(a_rb)} ({format_pct_change(b_rb, a_rb)})"
            f"  W:{_format_bytes(b_wb)} -> W:{_format_bytes(a_wb)} ({format_pct_change(b_wb, a_wb)})"
        ),
        f"  Fusions: {b_fus} -> {a_fus} ({format_pct_change(b_fus, a_fus)})",
    ]


def _fmt_fusion_details(data: dict[str, Any]) -> list[str]:
    """Format the fusion diff detail lines."""
    fusion_diff = data.get("fusion_diff")
    if not fusion_diff:
        return []
    lines: list[str] = []
    if matched := fusion_diff.get("matched", 0):
        lines.append(f"    Matched: {matched} fusions (similar structure)")
    lines.extend(
        f"    Removed: {rd['count']}x {rd['kind']} {rd['bucket']} ops"
        for rd in fusion_diff.get("removed_details", [])[:5]
    )
    for ad in fusion_diff.get("added_details", [])[:5]:
        extra = f" (largest: {ad['max_inner_ops']} ops)" if ad.get("max_inner_ops") else ""
        lines.append(f"    Added:   {ad['count']}x {ad['kind']} {ad['bucket']} ops{extra}")
    return lines


def _fmt_changed(data: dict[str, Any], top: int, format_flops: Callable[[int], str]) -> list[str]:
    """Format the changed instructions section."""
    changed = data.get("changed", [])
    sig = [e for e in changed if e.get("significant", True)]
    if not sig:
        return []
    lines = ["", "  Changed instructions:"]
    for entry in sig[:top]:
        opcode = entry.get("opcode", "?")
        dims = entry.get("shape_dims", [])
        dims_str = f"[{','.join(str(d) for d in dims)}]" if dims else ""
        bc, ac = entry.get("before_count", 0), entry.get("after_count", 0)
        bf, af = entry.get("before_flops", 0), entry.get("after_flops", 0)
        flop_delta = af - bf
        sign = "+" if flop_delta >= 0 else ""
        lines.append(
            f"    {opcode} {dims_str}: {bc} -> {ac}  ({format_pct_change(bc, ac)})  {sign}{format_flops(abs(flop_delta))}"
        )
    if len(sig) > top:
        lines.append(f"    ... and {len(sig) - top} more")
    return lines


def _fmt_entry_section(
    entries: list[dict[str, Any]],
    label: str,
    top: int,
    format_flops: Callable[[int], str],
) -> list[str]:
    """Format an added or removed instruction section with infra summary."""
    sig = [e for e in entries if e.get("significant", True)]
    infra = [e for e in entries if not e.get("significant", True)]
    lines: list[str] = []
    if sig:
        lines.extend(("", f"  {label}:"))
        for entry in sig[:top]:
            count = entry.get("count", 0)
            opcode = entry.get("opcode", "?")
            dims = entry.get("shape_dims", [])
            dims_str = f"[{','.join(str(d) for d in dims)}]" if dims else ""
            lines.append(f"    {count}x {opcode} {dims_str:<20} {format_flops(entry.get('total_flops', 0)):>12}")
        if len(sig) > top:
            lines.append(f"    ... and {len(sig) - top} more")
    infra_count = sum(e.get("count", 0) for e in infra)
    if infra_count > 0:
        infra_opcodes = sorted({e.get("opcode", "?") for e in infra})
        prefix = "-" if "Removed" in label else "+"
        lines.append(f"    {prefix}{infra_count} infrastructure ops ({', '.join(infra_opcodes)}) \u2014 0 FLOP")
    return lines


def _fmt_net_flops(data: dict[str, Any], format_flops: Callable[[int], str]) -> list[str]:
    """Format the net FLOP summary line."""
    net = data.get("net_instruction_flops")
    if net is None or net == 0:
        return []
    sign = "+" if net > 0 else ""
    b_flops = data.get("before_flops", 1) or 1
    pct = net / b_flops * 100
    pct_sign = "+" if pct > 0 else ""
    return [f"\n  Net: {sign}{format_flops(abs(net))} from instruction changes ({pct_sign}{pct:.1f}%)"]


def _fmt_cost_changes(data: dict[str, Any], top: int, format_flops: Callable[[int], str]) -> list[str]:
    """Format the per-source-line cost changes section."""
    cost_changes = data.get("cost_changes", [])
    if not cost_changes:
        return []
    lines = ["", "  Cost changes by source line:"]
    for ch in cost_changes[:top]:
        line_num = ch.get("line", "?")
        source = _truncate(ch.get("source_text", "").rstrip())
        bf, af = ch.get("before_flops", 0), ch.get("after_flops", 0)
        tag = "(added)" if bf == 0 else "(removed)" if af == 0 else f"({format_pct_change(bf, af)})"
        bound_str = ""
        b_bound, a_bound = ch.get("before_bound"), ch.get("after_bound")
        if b_bound and a_bound:
            bound_str = (
                f"  {b_bound.upper()} -> {a_bound.upper()}  \u2190 bound shift!"
                if b_bound != a_bound
                else f"  {b_bound.upper()}"
            )
        lines.append(
            f"    {line_num:>4} | {source:<60} {format_flops(bf):>12} -> {format_flops(af):>12}  {tag}{bound_str}"
        )
    if len(cost_changes) > top:
        lines.append(f"    ... and {len(cost_changes) - top} more")
    return lines


def _format_diff_human(data: dict[str, Any], top: int = 20) -> str:
    """Human-readable diff output."""
    from sigma.hlo_analysis import format_flops  # noqa: PLC0415

    lines: list[str] = _fmt_summary(data, format_flops)

    if data.get("identical_hlo"):
        lines.extend((
            "",
            "  " + "\u2500" * 40,
            "  WARNING: No HLO change detected \u2014 your Python restructuring was",
            "  normalized away by XLA.",
            "",
            "  If this was a Python-level restructuring, XLA has normalized it to",
            "  the same computation graph.",
        ))
        if hw_name := data.get("hw_name"):
            lines.extend(("", f"  Hardware: {hw_name}"))
        return "\n".join(lines)

    lines.extend(_fmt_fusion_details(data))
    lines.extend(_fmt_changed(data, top, format_flops))
    lines.extend(_fmt_entry_section(data.get("removed", []), "Removed instructions (shapes gone)", top, format_flops))
    lines.extend(_fmt_entry_section(data.get("added", []), "Added instructions (new shapes)", top, format_flops))
    lines.extend(_fmt_net_flops(data, format_flops))
    lines.extend(_fmt_cost_changes(data, top, format_flops))

    if hw_name := data.get("hw_name"):
        lines.extend(("", f"  Hardware: {hw_name}"))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fixture resolution
# ---------------------------------------------------------------------------


def _resolve_fixtures(
    fixture: str | None, before: str | None, after: str | None
) -> tuple[Fixture, Fixture, str, str, list[str]]:
    """Resolve before/after fixtures from CLI arguments.

    Returns ``(before_fx, after_fx, before_label, after_label, tmpdirs)``.
    Caller must clean up tmpdirs.
    """
    git_tmpdirs: list[str] = []

    if before and after and not fixture:
        if before.startswith("git:"):
            # Use --after as the fixture path for git-relative resolution
            git_ref = before[4:]
            before_fx, tmpdir = _load_git_fixture(after, git_ref)
            git_tmpdirs.append(tmpdir)
            return (
                before_fx,
                load_fixture(after),
                f"{Path(after).stem}@{git_ref}",
                Path(after).stem,
                git_tmpdirs,
            )
        return (
            load_fixture(before),
            load_fixture(after),
            Path(before).stem,
            Path(after).stem,
            git_tmpdirs,
        )

    if fixture and before and before.startswith("git:"):
        git_ref = before[4:]
        before_fx, tmpdir = _load_git_fixture(fixture, git_ref)
        git_tmpdirs.append(tmpdir)
        after_path = after or fixture
        return (
            before_fx,
            load_fixture(after_path),
            f"{Path(fixture).stem}@{git_ref}",
            Path(after_path).stem,
            git_tmpdirs,
        )

    if fixture and before and after is None:
        return (
            load_fixture(before),
            load_fixture(fixture),
            Path(before).stem,
            Path(fixture).stem,
            git_tmpdirs,
        )

    typer.echo(
        "Error: Provide either:\n"
        "  jax-perf diff <fixture> --before git:REF\n"
        "  jax-perf diff --before path1.py --after path2.py\n"
        "  jax-perf diff <fixture> --before path1.py",
        err=True,
    )
    raise typer.Exit(1)


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------


def _extract_and_profile(  # noqa: PLR0914
    before_fx: Fixture,
    after_fx: Fixture,
    before_label: str,
    after_label: str,
    hw_spec: HardwareSpec | None,
    top: int,
    json_output: bool,
) -> None:
    """Core diff logic: extract, profile, diff, output."""
    typer.echo(f"Compiling {before_label}...", err=True)
    before_extraction = _extract_hlo_live(before_fx)
    typer.echo(f"Compiling {after_label}...", err=True)
    after_extraction = _extract_hlo_live(after_fx)

    before_module = before_extraction.post_opt_module or before_extraction.pre_opt_module
    after_module = after_extraction.post_opt_module or after_extraction.pre_opt_module

    if before_module is None:
        typer.echo("Error: Failed to parse HLO for before fixture.", err=True)
        raise typer.Exit(1)
    if after_module is None:
        typer.echo("Error: Failed to parse HLO for after fixture.", err=True)
        raise typer.Exit(1)

    from sigma.hlo_analysis import extract_source_locations  # noqa: PLC0415
    from sigma.hlo_analysis.perf import profile_module  # noqa: PLC0415

    before_profile = profile_module(before_module)
    after_profile = profile_module(after_module)

    before_raw = (
        before_extraction.post_opt_text if before_extraction.post_opt_module else before_extraction.pre_opt_text
    )
    after_raw = after_extraction.post_opt_text if after_extraction.post_opt_module else after_extraction.pre_opt_text
    before_locs = extract_source_locations(before_module, before_raw or "")
    after_locs = extract_source_locations(after_module, after_raw or "")

    removed, added, changed = _compute_instruction_diff(
        before_module,
        after_module,
        before_profile,
        after_profile,
        before_locs,
        after_locs,
    )

    net_instruction_flops = (
        sum(e.total_flops for e in added)
        - sum(e.total_flops for e in removed)
        + sum(e.after_flops - e.before_flops for e in changed)
    )

    cost_changes = _build_line_deltas(
        before_extraction,
        after_extraction,
        before_profile,
        after_profile,
        hw_spec=hw_spec,
    )
    fusion_diff = _compute_fusion_diff(before_module, after_module)

    diff_result = DiffResult(
        before_fixture=before_label,
        after_fixture=after_label,
        before_ops=before_module.instruction_count,
        after_ops=after_module.instruction_count,
        before_flops=before_profile.total_flops,
        after_flops=after_profile.total_flops,
        before_read_bytes=before_profile.total_read_bytes,
        after_read_bytes=after_profile.total_read_bytes,
        before_written_bytes=before_profile.total_written_bytes,
        after_written_bytes=after_profile.total_written_bytes,
        before_fusions=_count_fusions(before_module),
        after_fusions=_count_fusions(after_module),
        removed=tuple(removed),
        added=tuple(added),
        changed=tuple(changed),
        cost_changes=tuple(cost_changes),
        hw_name=hw_spec.name if hw_spec else None,
        net_instruction_flops=net_instruction_flops,
        fusion_diff=fusion_diff,
        infrastructure_removed=sum(e.count for e in removed if not e.significant),
        infrastructure_added=sum(e.count for e in added if not e.significant),
        infrastructure_opcodes_removed=tuple(sorted({e.opcode for e in removed if not e.significant})),
        infrastructure_opcodes_added=tuple(sorted({e.opcode for e in added if not e.significant})),
    )

    def _formatter(data: dict[str, Any]) -> str:
        return _format_diff_human(data, top=top)

    output(diff_result.to_dict(), json_output, _formatter, command="diff")

    # Discoverability tip: suggest hlo --show-fusions when HLO differs
    if not json_output and diff_result.before_ops != diff_result.after_ops:
        after_name = after_fx.path.name if after_fx.path else after_label
        typer.echo(
            f"\n  Tip: `jax-perf hlo {after_name} --show-fusions` shows detailed fusion structure",
            err=True,
        )


def diff(
    fixture: str | None = typer.Argument(None, help="Fixture file (used with --before git:REF)"),
    before: str | None = typer.Option(None, "--before", help="Before fixture path or git:REF"),
    after: str | None = typer.Option(None, "--after", help="After fixture path"),
    hw: str | None = typer.Option(
        None, "--hw", help="Hardware spec: preset name (A100_SXM, H100_SXM, ...) or path to JSON file"
    ),
    top: int = typer.Option(20, "--top", help="Max entries per section"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Compare HLO between two fixture compilations."""
    if json_output:
        enable_json_mode()
    before_fx, after_fx, before_label, after_label, git_tmpdirs = _resolve_fixtures(
        fixture,
        before,
        after,
    )

    try:
        hw_spec = resolve_hw(hw)
        _extract_and_profile(before_fx, after_fx, before_label, after_label, hw_spec, top, json_output)
    finally:
        for tmpdir in git_tmpdirs:
            shutil.rmtree(tmpdir, ignore_errors=True)
