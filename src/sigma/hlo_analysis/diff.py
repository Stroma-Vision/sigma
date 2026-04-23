"""Module comparison and diffing for HLO modules."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from sigma.hlo_analysis.perf._numeric import safe_div
from sigma.hlo_grammar import HloComp, HloInstr, HloMod, HloShape, Opcode

if TYPE_CHECKING:
    from sigma.hlo_analysis.perf._types import ModuleProfile

# ---------------------------------------------------------------------------
# Change-type aliases
# ---------------------------------------------------------------------------

type ChangeType = Literal["added", "removed", "modified"]
"""Allowed values for ``change_type`` on instruction and computation deltas."""

type FusionChangeType = Literal["added", "removed", "modified", "split", "merged"]
"""Allowed values for ``change_type`` on fusion deltas."""

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InstructionDelta:
    """Change to a single instruction between modules."""

    name: str
    opcode: Opcode
    change_type: ChangeType
    before_shape: HloShape | None
    after_shape: HloShape | None
    details: str  # human-readable description of what changed


@dataclass(frozen=True, slots=True)
class ComputationDelta:
    """Change to a computation between modules."""

    name: str
    change_type: ChangeType
    instruction_deltas: tuple[InstructionDelta, ...]
    before_instruction_count: int
    after_instruction_count: int


@dataclass(frozen=True, slots=True)
class FusionDelta:
    """Change to fusion boundaries."""

    change_type: FusionChangeType
    before_fusions: tuple[str, ...]  # computation names
    after_fusions: tuple[str, ...]
    details: str


@dataclass(frozen=True, slots=True)
class CostDelta:
    """Per-source-line cost change when source locations are available."""

    source_file: str
    source_line: int
    before_flops: int
    after_flops: int
    flop_change_pct: float


@dataclass(frozen=True, slots=True)
class ModuleDiff:
    """Complete structural diff between two HLO modules."""

    before_name: str
    after_name: str
    before_instruction_count: int
    after_instruction_count: int
    before_computation_count: int
    after_computation_count: int
    computation_deltas: tuple[ComputationDelta, ...]
    fusion_deltas: tuple[FusionDelta, ...]
    cost_deltas: tuple[CostDelta, ...]  # empty if no source locations
    # Summary stats
    added_instructions: int
    removed_instructions: int
    modified_instructions: int
    opcode_histogram_before: dict[Opcode, int]
    opcode_histogram_after: dict[Opcode, int]


# ---------------------------------------------------------------------------
# Signature-based matching
# ---------------------------------------------------------------------------

# Instruction signature: (opcode, dtype, dims, operand_count)
type _InstrSig = tuple[str, str, tuple[int | str, ...], int]

# Computation signature: frozenset of (opcode, count)
type _CompSig = frozenset[tuple[str, int]]


def _instr_signature(inst: HloInstr) -> _InstrSig:
    """Build a matching signature for an instruction."""
    return (str(inst.opcode), inst.shape.dtype, tuple(inst.shape.dims), len(inst.operand_names))


def _comp_signature(comp: HloComp) -> _CompSig:
    """Build a signature for a computation (set of opcode counts)."""
    counter: Counter[str] = Counter()
    for inst in comp.instructions:
        counter[str(inst.opcode)] += 1
    return frozenset(counter.items())


def _match_computations(
    before: tuple[HloComp, ...],
    after: tuple[HloComp, ...],
) -> tuple[
    list[tuple[HloComp, HloComp]],  # matched pairs
    list[HloComp],  # removed (only in before)
    list[HloComp],  # added (only in after)
]:
    """Match computations between two modules.

    First matches by name, then by signature for unmatched ones.
    """
    after_by_name = {c.name: c for c in after}
    matched: list[tuple[HloComp, HloComp]] = []
    unmatched_before: list[HloComp] = []

    used_after: set[str] = set()
    for bc in before:
        if bc.name in after_by_name:
            matched.append((bc, after_by_name[bc.name]))
            used_after.add(bc.name)
        else:
            unmatched_before.append(bc)

    unmatched_after = [c for c in after if c.name not in used_after]

    # Second pass: match by signature
    after_by_sig: dict[_CompSig, list[HloComp]] = defaultdict(list)
    for ac in unmatched_after:
        after_by_sig[_comp_signature(ac)].append(ac)

    still_unmatched_before: list[HloComp] = []
    newly_matched_after: set[str] = set()
    for bc in unmatched_before:
        sig = _comp_signature(bc)
        candidates = after_by_sig.get(sig, [])
        candidate = next((c for c in candidates if c.name not in newly_matched_after), None)
        if candidate is not None:
            matched.append((bc, candidate))
            newly_matched_after.add(candidate.name)
        else:
            still_unmatched_before.append(bc)

    final_unmatched_after = [c for c in unmatched_after if c.name not in newly_matched_after]

    return matched, still_unmatched_before, final_unmatched_after


def _match_instructions(
    before_comp: HloComp,
    after_comp: HloComp,
) -> tuple[
    list[tuple[HloInstr, HloInstr]],  # matched
    list[HloInstr],  # removed
    list[HloInstr],  # added
]:
    """Match instructions within paired computations by signature."""
    # Build signature -> list of instructions for after
    after_by_sig: dict[_InstrSig, list[HloInstr]] = defaultdict(list)
    for inst in after_comp.instructions:
        after_by_sig[_instr_signature(inst)].append(inst)

    matched: list[tuple[HloInstr, HloInstr]] = []
    removed: list[HloInstr] = []
    used_after: set[str] = set()

    for inst in before_comp.instructions:
        sig = _instr_signature(inst)
        candidates = after_by_sig.get(sig, [])
        candidate = next((c for c in candidates if c.name not in used_after), None)
        if candidate is not None:
            matched.append((inst, candidate))
            used_after.add(candidate.name)
        else:
            removed.append(inst)

    added = [inst for inst in after_comp.instructions if inst.name not in used_after]
    return matched, removed, added


def _diff_instructions(
    before_inst: HloInstr,
    after_inst: HloInstr,
) -> InstructionDelta | None:
    """Compare two matched instructions, return delta if they differ."""
    differences: list[str] = []

    if before_inst.shape != after_inst.shape:
        differences.append(
            f"shape: {before_inst.shape.dtype}{list(before_inst.shape.dims)} -> {after_inst.shape.dtype}{list(after_inst.shape.dims)}"
        )

    if before_inst.attrs != after_inst.attrs:
        # Find specific changed attrs
        before_keys = set(before_inst.attrs.keys())
        after_keys = set(after_inst.attrs.keys())
        changed_keys = [k for k in before_keys & after_keys if before_inst.attrs[k] != after_inst.attrs[k]]
        added_keys = after_keys - before_keys
        removed_keys = before_keys - after_keys
        parts: list[str] = []
        if changed_keys:
            parts.append(f"changed attrs: {', '.join(sorted(changed_keys))}")
        if added_keys:
            parts.append(f"added attrs: {', '.join(sorted(added_keys))}")
        if removed_keys:
            parts.append(f"removed attrs: {', '.join(sorted(removed_keys))}")
        differences.append("; ".join(parts))

    if len(before_inst.operand_names) != len(after_inst.operand_names):
        differences.append(f"operand count: {len(before_inst.operand_names)} -> {len(after_inst.operand_names)}")

    if not differences:
        return None

    return InstructionDelta(
        name=before_inst.name,
        opcode=before_inst.opcode,
        change_type="modified",
        before_shape=before_inst.shape,
        after_shape=after_inst.shape,
        details="; ".join(differences),
    )


# ---------------------------------------------------------------------------
# Fusion boundary analysis
# ---------------------------------------------------------------------------


def _get_fusion_inner_comp(inst: HloInstr, module: HloMod) -> HloComp | None:
    """Get the inner computation of a fusion instruction."""
    for ref in inst.computation_refs.values():
        comp = module.resolve_computation(ref)
        if comp is not None:
            return comp
    return None


def _collect_fusions(module: HloMod) -> list[tuple[HloInstr, HloComp | None]]:
    """Collect fusion instructions with their inner computations."""
    return [
        (inst, _get_fusion_inner_comp(inst, module)) for inst in module.all_instructions if str(inst.opcode) == "fusion"
    ]


def _detect_splits(
    deltas: list[FusionDelta],
    unmatched_before: dict[frozenset[tuple[str, int]], list[str]],
    unmatched_after: dict[frozenset[tuple[str, int]], list[str]],
) -> list[FusionDelta]:
    """Detect fusion splits by checking op overlap across after-fusions."""
    for b_profile, b_names in unmatched_before.items():
        b_ops = dict(b_profile)
        matching_after: list[str] = []
        combined_ops: Counter[str] = Counter()
        for a_profile, a_names in unmatched_after.items():
            a_ops = dict(a_profile)
            if set(a_ops.keys()) & set(b_ops.keys()):
                matching_after.extend(a_names)
                for op, count in a_ops.items():
                    combined_ops[op] += count

        if len(matching_after) > 1 and all(combined_ops.get(op, 0) >= count for op, count in b_ops.items()):
            for name in b_names:
                deltas = [d for d in deltas if name not in d.before_fusions]
                deltas.append(
                    FusionDelta(
                        change_type="split",
                        before_fusions=(name,),
                        after_fusions=tuple(matching_after),
                        details=f"fusion {name} likely split into {len(matching_after)} fusions",
                    )
                )
    return deltas


def _match_fusions(
    before_fusions: list[tuple[HloInstr, HloComp | None]],
    after_fusions: list[tuple[HloInstr, HloComp | None]],
) -> tuple[
    set[str],  # used_after names
    dict[frozenset[tuple[str, int]], list[str]],  # unmatched before profiles
    list[FusionDelta],  # deltas from matching
]:
    """Match fusions by inner profile, return unmatched and initial deltas."""
    after_by_profile: dict[frozenset[tuple[str, int]], list[tuple[HloInstr, HloComp | None]]] = defaultdict(list)
    for inst, comp in after_fusions:
        if comp is not None:
            after_by_profile[_comp_signature(comp)].append((inst, comp))

    deltas: list[FusionDelta] = []
    used_after: set[str] = set()
    unmatched_before_profiles: dict[frozenset[tuple[str, int]], list[str]] = defaultdict(list)

    for inst, comp in before_fusions:
        if comp is None:
            deltas.append(
                FusionDelta(
                    change_type="removed",
                    before_fusions=(inst.name,),
                    after_fusions=(),
                    details=f"fusion {inst.name} removed (no inner computation found)",
                )
            )
            continue
        profile = _comp_signature(comp)
        candidates = after_by_profile.get(profile, [])
        candidate = next((c for c in candidates if c[0].name not in used_after), None)
        if candidate is not None:
            used_after.add(candidate[0].name)
        else:
            unmatched_before_profiles[profile].append(inst.name)

    # Classify unmatched after-fusions
    unmatched_after_profiles: dict[frozenset[tuple[str, int]], list[str]] = defaultdict(list)
    for inst, comp in after_fusions:
        if inst.name not in used_after:
            if comp is not None:
                unmatched_after_profiles[_comp_signature(comp)].append(inst.name)
            else:
                deltas.append(
                    FusionDelta(
                        change_type="added",
                        before_fusions=(),
                        after_fusions=(inst.name,),
                        details=f"fusion {inst.name} added (no inner computation found)",
                    )
                )

    # Add simple removed/added deltas for unmatched
    deltas.extend(
        FusionDelta(change_type="removed", before_fusions=(name,), after_fusions=(), details=f"fusion {name} removed")
        for names in unmatched_before_profiles.values()
        for name in names
    )
    deltas.extend(
        FusionDelta(change_type="added", before_fusions=(), after_fusions=(name,), details=f"fusion {name} added")
        for names in unmatched_after_profiles.values()
        for name in names
    )

    # Detect splits: one before-fusion's ops appear across multiple after-fusions
    if unmatched_before_profiles and unmatched_after_profiles:
        deltas = _detect_splits(deltas, unmatched_before_profiles, unmatched_after_profiles)

    return used_after, unmatched_before_profiles, deltas


def _analyze_fusion_deltas(before: HloMod, after: HloMod) -> tuple[FusionDelta, ...]:
    """Analyze fusion boundary changes between two modules."""
    before_fusions = _collect_fusions(before)
    after_fusions = _collect_fusions(after)
    _used, _unmatched, deltas = _match_fusions(before_fusions, after_fusions)
    return tuple(deltas)


# ---------------------------------------------------------------------------
# Cost delta calculation
# ---------------------------------------------------------------------------


def _compute_cost_deltas(
    before: HloMod,
    after: HloMod,
    before_profile: ModuleProfile,
    after_profile: ModuleProfile,
) -> tuple[CostDelta, ...]:
    """Compute per-source-line cost deltas."""
    # Build instruction -> flops maps
    before_ip_map = {ip.instruction.name: ip.flops.flops for ip in before_profile.instruction_profiles}
    after_ip_map = {ip.instruction.name: ip.flops.flops for ip in after_profile.instruction_profiles}

    # Aggregate by source line
    before_line_flops: dict[tuple[str, int], int] = defaultdict(int)
    after_line_flops: dict[tuple[str, int], int] = defaultdict(int)

    for inst in before.all_instructions:
        if inst.source_file and inst.source_line:
            before_line_flops[inst.source_file, inst.source_line] += before_ip_map.get(inst.name, 0)

    for inst in after.all_instructions:
        if inst.source_file and inst.source_line:
            after_line_flops[inst.source_file, inst.source_line] += after_ip_map.get(inst.name, 0)

    all_keys = set(before_line_flops.keys()) | set(after_line_flops.keys())
    deltas: list[CostDelta] = []
    for file, line in sorted(all_keys):
        bf = before_line_flops.get((file, line), 0)
        af = after_line_flops.get((file, line), 0)
        if bf == af:
            continue
        flop_change_pct = safe_div((af - bf) * 100.0, bf, on_zero=float("inf") if af > 0 else 0.0)
        deltas.append(
            CostDelta(
                source_file=file,
                source_line=line,
                before_flops=bf,
                after_flops=af,
                flop_change_pct=flop_change_pct,
            )
        )

    return tuple(deltas)


# ---------------------------------------------------------------------------
# Opcode histogram
# ---------------------------------------------------------------------------


def _opcode_histogram(module: HloMod) -> dict[Opcode, int]:
    """Build opcode -> count histogram for a module."""
    counter: Counter[Opcode] = Counter()
    for inst in module.all_instructions:
        counter[inst.opcode] += 1
    return dict(counter)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _build_computation_deltas(
    matched_comps: list[tuple[HloComp, HloComp]],
    removed_comps: list[HloComp],
    added_comps: list[HloComp],
) -> tuple[tuple[ComputationDelta, ...], int, int, int]:
    """Build computation deltas and return (deltas, added, removed, modified) counts."""
    computation_deltas: list[ComputationDelta] = []
    total_added = 0
    total_removed = 0
    total_modified = 0

    for before_comp, after_comp in matched_comps:
        matched_instrs, removed_instrs, added_instrs = _match_instructions(before_comp, after_comp)
        instr_deltas: list[InstructionDelta] = []

        for bi, ai in matched_instrs:
            delta = _diff_instructions(bi, ai)
            if delta is not None:
                instr_deltas.append(delta)
                total_modified += 1

        for inst in removed_instrs:
            instr_deltas.append(
                InstructionDelta(
                    name=inst.name,
                    opcode=inst.opcode,
                    change_type="removed",
                    before_shape=inst.shape,
                    after_shape=None,
                    details=f"{inst.opcode} removed",
                )
            )
            total_removed += 1

        for inst in added_instrs:
            instr_deltas.append(
                InstructionDelta(
                    name=inst.name,
                    opcode=inst.opcode,
                    change_type="added",
                    before_shape=None,
                    after_shape=inst.shape,
                    details=f"{inst.opcode} added",
                )
            )
            total_added += 1

        if instr_deltas:
            computation_deltas.append(
                ComputationDelta(
                    name=before_comp.name,
                    change_type="modified",
                    instruction_deltas=tuple(instr_deltas),
                    before_instruction_count=len(before_comp.instructions),
                    after_instruction_count=len(after_comp.instructions),
                )
            )

    for comp in removed_comps:
        total_removed += len(comp.instructions)
        computation_deltas.append(
            ComputationDelta(
                name=comp.name,
                change_type="removed",
                instruction_deltas=tuple(
                    InstructionDelta(
                        name=inst.name,
                        opcode=inst.opcode,
                        change_type="removed",
                        before_shape=inst.shape,
                        after_shape=None,
                        details=f"{inst.opcode} removed (computation removed)",
                    )
                    for inst in comp.instructions
                ),
                before_instruction_count=len(comp.instructions),
                after_instruction_count=0,
            )
        )

    for comp in added_comps:
        total_added += len(comp.instructions)
        computation_deltas.append(
            ComputationDelta(
                name=comp.name,
                change_type="added",
                instruction_deltas=tuple(
                    InstructionDelta(
                        name=inst.name,
                        opcode=inst.opcode,
                        change_type="added",
                        before_shape=None,
                        after_shape=inst.shape,
                        details=f"{inst.opcode} added (computation added)",
                    )
                    for inst in comp.instructions
                ),
                before_instruction_count=0,
                after_instruction_count=len(comp.instructions),
            )
        )

    return tuple(computation_deltas), total_added, total_removed, total_modified


def diff_modules(
    before: HloMod,
    after: HloMod,
    *,
    before_profile: ModuleProfile | None = None,
    after_profile: ModuleProfile | None = None,
) -> ModuleDiff:
    """Compare two HLO modules and return structural differences.

    Parameters
    ----------
    before : HloMod
        The module representing the baseline (before) version.
    after : HloMod
        The module representing the changed (after) version.
    before_profile : ModuleProfile or None, optional
        Pre-computed performance profile for *before*. When provided together
        with *after_profile*, per-source-line cost deltas are computed and
        included in the returned :class:`ModuleDiff`. Defaults to ``None``.
    after_profile : ModuleProfile or None, optional
        Pre-computed performance profile for *after*. Must be supplied when
        *before_profile* is supplied, and vice-versa. Defaults to ``None``.

    Returns
    -------
    ModuleDiff
        Structural diff between the two modules.  ``cost_deltas`` is an empty
        tuple when no profiles are provided.

    Raises
    ------
    ValueError
        If exactly one of *before_profile* / *after_profile* is supplied.
        Both must be given together, or both omitted.
    """
    if (before_profile is None) != (after_profile is None):
        msg = (
            "before_profile and after_profile must both be provided or both omitted; "
            f"got before_profile={'None' if before_profile is None else '<ModuleProfile>'}, "
            f"after_profile={'None' if after_profile is None else '<ModuleProfile>'}"
        )
        raise ValueError(msg)

    matched_comps, removed_comps, added_comps = _match_computations(before.computations, after.computations)

    computation_deltas, total_added, total_removed, total_modified = _build_computation_deltas(
        matched_comps, removed_comps, added_comps
    )

    fusion_deltas = _analyze_fusion_deltas(before, after)

    cost_deltas: tuple[CostDelta, ...]
    if before_profile is not None and after_profile is not None:
        cost_deltas = _compute_cost_deltas(before, after, before_profile, after_profile)
    else:
        cost_deltas = ()

    return ModuleDiff(
        before_name=before.name,
        after_name=after.name,
        before_instruction_count=before.instruction_count,
        after_instruction_count=after.instruction_count,
        before_computation_count=len(before.computations),
        after_computation_count=len(after.computations),
        computation_deltas=computation_deltas,
        fusion_deltas=fusion_deltas,
        cost_deltas=cost_deltas,
        added_instructions=total_added,
        removed_instructions=total_removed,
        modified_instructions=total_modified,
        opcode_histogram_before=_opcode_histogram(before),
        opcode_histogram_after=_opcode_histogram(after),
    )
