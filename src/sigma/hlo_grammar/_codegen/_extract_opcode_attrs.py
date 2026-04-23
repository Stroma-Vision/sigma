"""Extract opcode attributes from XLA C++ source for TOML generation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import tomlkit

from sigma.hlo_grammar._logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

log = get_logger(__name__)

# Values suitable for opcode_attrs.toml / ``tomllib``-parsed overlay (merge + serialize).
type TomlValue = str | int | float | bool | dict[str, TomlValue] | list[TomlValue]

# Getter-derived attr column: type string plus optional flags (overlay may add more keys).
type AttrFieldSpec = Mapping[str, str | bool]
# One opcode row: ``class`` / ``category`` / optional nested ``attrs`` (all TOML-shaped).
type OpcodeEntry = dict[str, TomlValue]
# Full document: ``_categories`` plus one table per opcode name.
type OpcodeAttrsFile = dict[str, TomlValue]


def _attr_field_row(spec: AttrFieldSpec) -> dict[str, TomlValue]:
    """Build one ``attrs.<name>`` table row with ``optional = true`` (values as ``TomlValue``)."""
    row: dict[str, TomlValue] = dict(spec.items())
    row["optional"] = True
    return row


_HLO_OPCODE_H = "xla/hlo/ir/hlo_opcode.h"
_HLO_INSTRUCTION_CC = "xla/hlo/ir/hlo_instruction.cc"
_HLO_OPCODE_CC = "xla/hlo/ir/hlo_opcode.cc"
_HLO_INSTRUCTIONS_H = "xla/hlo/ir/hlo_instructions.h"

# Regex for X-macro entries: V(kEnumName, "opcode-name", arity)
_V_ENTRY_RE = re.compile(r'V\(\s*k(\w+)\s*,\s*"([^"]+)"\s*,\s*(\w+)\s*\)')

# Regex for switch case opcodes
_CASE_RE = re.compile(r"case\s+HloOpcode::k(\w+):")

# Getter patterns for extracting attrs from C++ class definitions
# NOTE: The overlay handles attrs the getter extraction misses (proto fields,
# dimension numbers, etc.), so this is intentionally conservative.
_GETTER_PATTERNS: list[tuple[str, str]] = [
    (r"\bint64_t\s+(\w+)\s*\(\s*\)\s*const\b", "int"),
    (r"\bint32_t\s+(\w+)\s*\(\s*\)\s*const\b", "int"),
    (r"\bbool\s+(\w+)\s*\(\s*\)\s*const\b", "bool"),
    (r"\bfloat\s+(\w+)\s*\(\s*\)\s*const\b", "float"),
    (r"\babsl::string_view\s+(\w+)\s*\(\s*\)\s*const\b", "string"),
    (r"\babsl::Span<const\s+int64_t>\s+(\w+)\s*\(\s*\)\s*const\b", "int_tuple"),
    (r"\bHloComputation\*\s+(\w+)\s*\(\s*\)\s*const\b", "computation_ref"),
]

# Getters to exclude — internal/infrastructure methods, not HLO text attrs
_EXCLUDED_GETTERS: frozenset[str] = frozenset({
    "operand_count",
    "shape",
    "opcode",
    "name",
    "metadata",
    "sharding",
    "keys",
    "mutable_keys",
    "values_count",
    "unique_id",
    "parent",
    "ToString",
    "ToProto",
    "first_symbol_operand_index",
    "called_computations",
    "ExtraAttributesToString",
    "input_count",
    "called_computation",
    "called_computation_root",
    "fused_instructions_computation",
    "fused_expression_root",
    "fused_instruction_count",
    "fused_parameter",
    "fused_parameters",
    "IsMultiOutputFusion",
    "IsNoop",
    "channel_id",
    "constrain_layout",
    "device_list",
    "replica_groups",
    "async_wrapped_computation",
    "async_wrapped_instruction",
    "async_wrapped_opcode",
    "async_execution_thread",
    "async_chain_start",
    "async_chain_done",
    "GetAsyncChain",
    "HasSideEffect",
    "HasLiteral",
    "literal",
    "mutable_literal",
    "parameter_replicated_at_leaf_buffers",
    "window",
    "convolution_dimension_numbers",
    "dot_dimension_numbers",
    "ragged_dot_dimension_numbers",
    "gather_dimension_numbers",
    "scatter_dimension_numbers",
    "precision_config",
    "mutable_precision_config",
    "mutable_dot_dimension_numbers",
    "mutable_ragged_dot_dimension_numbers",
    "dim_sizes",
    "inputs",
    "init_values",
    "input_shapes",
    "init_value_shapes",
    "output_shapes",
    "non_trivial_window_dimensions",
    "scatter_operands",
    "scatter_updates",
    "scatter_indices",
    "scatter_operand_count",
    "select",
    "scatter",
    "triangular_solve_options",
    "cholesky_options",
    "source_target_pairs",
    "dynamic_slice_sizes_list",
    "inplace",
    "padded_operand",
    "padding_value",
    "mutable_padded_operand",
    "mutable_padding_value",
    "padding_config",
    "mutable_padding_config",
    "operand_side_metadata",
    "user_side_metadata",
    "output_to_operand_aliasing",
    "set_output_to_operand_aliasing",
    "first_index_operand_number",
    "index_operands",
    "index_shapes",
    "slice_starts",
    "slice_limits",
    "slice_strides",
    "mutable_slice_starts",
    "mutable_slice_limits",
    "mutable_slice_strides",
    "outfeed_shape",
    "mutable_outfeed_shape",
    "infeed_shape",
    "concatenate_dimension",
    "custom_call_target",
    "opaque",
    "custom_call_has_side_effect",
    "operand_shapes_with_layout",
    "custom_call_schedule",
    "api_version",
    "layout_constrained",
    "conv_kind",
    "sparsity_config",
    "ToCategory",
    "update",
    "random_distribution",
    "parameter_number",
    "mutable_dimensions",
    "dimensions",
    "GetScanDimSize",
    "num_carries",
    "type",
    "order",
    "RecursivelySetComputationsThreadName",
    "GetDefaultChannelId",
    "scan_dimension",
    "sort_dimension",
    "all_gather_dimension",
    "dynamic_slice_sizes",
    "gather_slice_sizes",
    "compare_",
    "tuple_index",
    "dimension",
    "iota_dimension",
    "delta",
    "algorithm",
    "cross_program_prefetch_index",
})

# Explicit allowlist of collective opcodes. This is a policy decision:
# send/recv are included because they are inter-device communication ops
# in the same semantic family as all-reduce/all-gather. If a different
# taxonomy is needed, move them to "system" via the overlay.
_COLLECTIVE_OPCODES: frozenset[str] = frozenset({
    "all-gather",
    "all-gather-done",
    "all-gather-start",
    "all-reduce",
    "all-reduce-done",
    "all-reduce-start",
    "all-to-all",
    "collective-broadcast",
    "collective-permute",
    "collective-permute-done",
    "collective-permute-start",
    "ragged-all-to-all",
    "reduce-scatter",
    "send",
    "send-done",
    "recv",
    "recv-done",
})


def _read_xla_file(repo_dir: Path, rel_path: str) -> str:
    return (repo_dir / rel_path).read_text(encoding="utf-8")


def _build_enum_to_opcode_map(repo_dir: Path) -> dict[str, str]:
    """Build enum_name -> opcode_string map from X-macro."""
    text = _read_xla_file(repo_dir, _HLO_OPCODE_H)
    return {enum_name: opcode for enum_name, opcode, _ in _V_ENTRY_RE.findall(text)}


def _enum_to_opcode(enum_name: str) -> str:
    """Heuristic: convert CamelCase enum name to kebab-case opcode.

    Prefer using _build_enum_to_opcode_map() for reliable conversion.
    """
    # Insert hyphen before uppercase letters that follow lowercase/digits
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r"-\1", enum_name)
    # Insert hyphen between consecutive uppercase groups and the next camel segment
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1-\2", s)
    return s.lower()


def _extract_braced_body(text: str, start: int) -> str:
    """Extract text between matching { } starting from position start."""
    depth = 0
    i = start
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    return text[start:]


def extract_arity(repo_dir: Path) -> dict[str, int]:
    """Extract opcode -> arity from HLO_OPCODE_LIST X-macro.

    Returns -1 for variadic opcodes (kHloOpcodeIsVariadic).
    """
    text = _read_xla_file(repo_dir, _HLO_OPCODE_H)
    result: dict[str, int] = {
        opcode: -1 if arity_str == "kHloOpcodeIsVariadic" else int(arity_str)
        for _enum_name, opcode, arity_str in _V_ENTRY_RE.findall(text)
    }
    return result


def extract_async_opcodes(repo_dir: Path, enum_map: dict[str, str]) -> frozenset[str]:
    """Extract async opcodes from HloOpcodeIsAsync() inline function."""
    text = _read_xla_file(repo_dir, _HLO_OPCODE_H)
    m = re.search(r"HloOpcodeIsAsync\([^)]*\)\s*\{(.*?)return\s+false;", text, re.DOTALL)
    if not m:
        return frozenset()
    block = m[1]
    enums = _CASE_RE.findall(block)
    return frozenset(enum_map.get(e, _enum_to_opcode(e)) for e in enums)


# ---------------------------------------------------------------------------
# Elementwise classification
# ---------------------------------------------------------------------------


def extract_elementwise(
    repo_dir: Path,
    enum_map: dict[str, str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Extract (unary, binary, ternary) elementwise opcode sets.

    Parses ``IsOpElementwise(HloOpcode opcode)`` in ``hlo_instruction.cc``.
    The function has three groups of ``case`` statements each followed by
    ``return true;``. We parse case-block -> return associations to extract
    the three groups.
    """
    text = _read_xla_file(repo_dir, _HLO_INSTRUCTION_CC)

    m = re.search(
        r"IsOpElementwise\s*\(\s*HloOpcode\s+opcode\s*\)\s*\{(.*?)\bdefault\b",
        text,
        re.DOTALL,
    )
    if not m:
        return frozenset(), frozenset(), frozenset()

    body = m[1]

    # Parse case groups associated with each return true
    groups: list[frozenset[str]] = []
    current_cases: list[str] = []
    for line in body.splitlines():
        if case_m := _CASE_RE.search(line):
            current_cases.append(case_m.group(1))
        elif "return true" in line and current_cases:
            groups.append(frozenset(enum_map.get(e, _enum_to_opcode(e)) for e in current_cases))
            current_cases = []

    # Pad to exactly 3 groups: unary, binary, ternary
    while len(groups) < 3:  # noqa: PLR2004
        groups.append(frozenset())
    unary, binary, ternary = groups[0], groups[1], groups[2]
    return unary, binary, ternary


# ---------------------------------------------------------------------------
# Call context and side effects
# ---------------------------------------------------------------------------


def extract_call_context(
    repo_dir: Path,
    enum_map: dict[str, str],
) -> tuple[frozenset[str], frozenset[str]]:
    """Extract (control_flow, embedded) opcode sets from GetInstructionCallContext."""
    text = _read_xla_file(repo_dir, _HLO_OPCODE_CC)

    # Find the function start, then use brace-matching for the body
    func_m = re.search(r"GetInstructionCallContext\([^)]*\)\s*\{", text)
    if not func_m:
        return frozenset(), frozenset()
    brace_start = func_m.end() - 1  # position of the opening {
    body = _extract_braced_body(text, brace_start)

    control_flow: set[str] = set()
    embedded: set[str] = set()

    # Collect case groups with their associated return
    current_cases: list[str] = []
    for line in body.splitlines():
        if case_m := _CASE_RE.search(line):
            current_cases.append(case_m.group(1))
        elif "return CallContext::kControlFlow" in line:
            control_flow.update(enum_map.get(e, _enum_to_opcode(e)) for e in current_cases)
            current_cases = []
        elif "return CallContext::kEmbedded" in line:
            embedded.update(enum_map.get(e, _enum_to_opcode(e)) for e in current_cases)
            current_cases = []
        elif "return" in line or "default:" in line:
            current_cases = []

    return frozenset(control_flow), frozenset(embedded)


def extract_side_effect_opcodes(repo_dir: Path, enum_map: dict[str, str]) -> frozenset[str]:
    """Extract opcodes with side effects from HasSideEffectNoRecurse()."""
    text = _read_xla_file(repo_dir, _HLO_INSTRUCTION_CC)

    m = re.search(
        r"HasSideEffectNoRecurse\s*\(\s*\)\s*const\s*\{(.*?)\bdefault\b",
        text,
        re.DOTALL,
    )
    if not m:
        return frozenset()

    body = m[1]
    enums = _CASE_RE.findall(body)
    return frozenset(enum_map.get(e, _enum_to_opcode(e)) for e in enums)


# ---------------------------------------------------------------------------
# Extract C++ subclass attrs from hlo_instructions.h
# ---------------------------------------------------------------------------


def _extract_classof_opcodes(block: str) -> list[str]:
    """Extract enum names from a ClassOf body in an HLO instruction class."""
    classof_start = re.search(r"static\s+bool\s+ClassOf\b[^{]*\{", block)
    if not classof_start:
        return []
    body = _extract_braced_body(block, classof_start.start() + classof_start.group().index("{"))
    opcodes = re.findall(r"hlo->opcode\(\)\s*==\s*HloOpcode::k(\w+)", body)
    opcodes.extend(_CASE_RE.findall(body))
    return opcodes


def _extract_getter_attrs(block: str) -> dict[str, dict[str, str]]:
    """Extract typed getter methods from a C++ class block.

    NOTE: This is intentionally conservative. The overlay handles attrs the
    getter extraction misses (proto fields, dimension numbers, etc.).
    """
    attrs: dict[str, dict[str, str]] = {}
    for pattern, toml_type in _GETTER_PATTERNS:
        for getter_match in re.finditer(pattern, block):
            name = getter_match.group(1)
            if name not in _EXCLUDED_GETTERS and not name.startswith(("set_", "mutable_")):
                attrs[name] = {"type": toml_type}
    return attrs


def extract_subclass_attrs(
    repo_dir: Path,
    enum_map: dict[str, str],
) -> dict[str, dict[str, dict[str, str]]]:
    """Extract opcode -> {attr_name: {"type": toml_type}} from hlo_instructions.h.

    Parses C++ class definitions, finds ClassOf to map classes to opcodes,
    then extracts typed getter methods.

    NOTE: Class block slicing between class definitions is naive — it slices
    from one class start to the next. This works because XLA's hlo_instructions.h
    has a stable layout with classes defined sequentially, but could include
    unrelated code if the file layout changes.
    """
    text = _read_xla_file(repo_dir, _HLO_INSTRUCTIONS_H)
    class_starts = list(re.finditer(r"class\s+(Hlo\w+Instruction)\b", text))
    result: dict[str, dict[str, dict[str, str]]] = {}

    for i, match in enumerate(class_starts):
        end = class_starts[i + 1].start() if i + 1 < len(class_starts) else len(text)
        block = text[match.start() : end]

        opcodes = _extract_classof_opcodes(block)
        if not opcodes:
            continue

        attrs = _extract_getter_attrs(block)
        if not attrs:
            continue

        for enum_name in opcodes:
            opcode = enum_map.get(enum_name, _enum_to_opcode(enum_name))
            if opcode not in result:
                result[opcode] = {}
            result[opcode].update(attrs)

    return result


# ---------------------------------------------------------------------------
# Heuristic cascade
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OpcodeInfo:
    arity: int
    elementwise: str | None  # "unary", "binary", "ternary"
    is_async: bool
    is_collective: bool
    call_context: str | None  # "control_flow", "embedded", or None
    has_side_effect: bool


_ELEMENTWISE_MAP: dict[str, str] = {
    "unary": "elementwise_unary",
    "binary": "elementwise_binary",
    "ternary": "elementwise_ternary",
}


def infer_category(info: OpcodeInfo) -> str:
    """Infer a category for an opcode based on extracted metadata.

    The cascade only infers what it can authoritatively determine:
    - elementwise_*: from XLA's ``IsOpElementwise()`` — authoritative
    - async: from ``HloOpcodeIsAsync()`` — authoritative
    - collective: from explicit allowlist — policy decision
    - control_flow: from ``GetInstructionCallContext() == kControlFlow`` — authoritative
    - embedded: from ``GetInstructionCallContext() == kEmbedded`` — this is broader
      than "reduction"; it includes sort, map, scatter, fusion, custom-call. The
      overlay refines these into their final categories.
    - creation: arity=0 + no side effects — reasonable heuristic
    - system: catch-all. The overlay refines to linear_algebra, normalization,
      data_movement, etc.
    """
    if info.elementwise and info.elementwise in _ELEMENTWISE_MAP:
        return _ELEMENTWISE_MAP[info.elementwise]
    if info.is_async:
        return "async"
    if info.is_collective:
        return "collective"
    if info.call_context == "control_flow":
        return "control_flow"
    # kEmbedded signals "has a called computation" — often reductions but also
    # sort, map, scatter, fusion, custom-call. We label it "embedded" and let
    # the overlay decide the final category for each opcode.
    if info.call_context == "embedded":
        return "embedded"
    return "creation" if info.arity == 0 and not info.has_side_effect else "system"


def opcode_to_class_name(opcode: str) -> str:
    """Generate our Python class name from a kebab-case opcode.

    This is NOT an XLA class name — it's our convention: PascalCase + 'Instr'.
    E.g., 'dot' -> 'DotInstr', 'get-tuple-element' -> 'GetTupleElementInstr'.
    """
    return "".join(word.title() for word in opcode.split("-")) + "Instr"


# ---------------------------------------------------------------------------
# Full extraction orchestrator
# ---------------------------------------------------------------------------

_CATEGORIES: dict[str, str] = {
    "elementwise_unary": "ElementwiseUnaryInstr",
    "elementwise_binary": "ElementwiseBinaryInstr",
    "elementwise_ternary": "ElementwiseTernaryInstr",
    "collective": "CollectiveInstr",
    "async": "AsyncInstr",
    "control_flow": "ControlFlowInstr",
    "reduction": "ReductionInstr",
    "data_movement": "DataMovementInstr",
    "linear_algebra": "LinearAlgebraInstr",
    "normalization": "NormalizationInstr",
    "creation": "CreationInstr",
    "system": "SystemInstr",
    # "embedded" is an intermediate category from the heuristic cascade —
    # it signals "has a called computation" (kEmbedded call context). The
    # overlay MUST refine every "embedded" opcode into a final category.
    # It is NOT emitted into the final TOML _categories table.
}


def _classify_elementwise(
    opcode: str,
    unary: frozenset[str],
    binary: frozenset[str],
    ternary: frozenset[str],
) -> str | None:
    if opcode in unary:
        return "unary"
    if opcode in binary:
        return "binary"
    return "ternary" if opcode in ternary else None


def extract_opcode_attrs(repo_dir: Path) -> OpcodeAttrsFile:
    """Full extraction orchestrator: build opcode attrs dict from XLA source.

    Calls all individual extractors, builds an OpcodeInfo per opcode,
    infers a category, and returns a dict suitable for TOML serialization.
    """
    # Build the enum map once and pass to all extractors
    enum_map = _build_enum_to_opcode_map(repo_dir)

    arity_map = extract_arity(repo_dir)
    async_ops = extract_async_opcodes(repo_dir, enum_map)
    ew_sets = extract_elementwise(repo_dir, enum_map)
    cf_ops, embedded_ops = extract_call_context(repo_dir, enum_map)
    side_effects = extract_side_effect_opcodes(repo_dir, enum_map)
    sub_attrs = extract_subclass_attrs(repo_dir, enum_map)

    result: OpcodeAttrsFile = {"_categories": dict(_CATEGORIES)}

    for opcode in sorted(arity_map):
        info = OpcodeInfo(
            arity=arity_map[opcode],
            elementwise=_classify_elementwise(opcode, *ew_sets),
            is_async=opcode in async_ops,
            is_collective=opcode in _COLLECTIVE_OPCODES,
            call_context="control_flow" if opcode in cf_ops else ("embedded" if opcode in embedded_ops else None),
            has_side_effect=opcode in side_effects,
        )

        attrs = sub_attrs.get(opcode, {})
        entry: OpcodeEntry = {
            "class": opcode_to_class_name(opcode),
            "category": infer_category(info),
        }
        if attrs:
            entry["attrs"] = {name: _attr_field_row(spec) for name, spec in attrs.items()}
        result[opcode] = entry

    log.info("Extracted %d opcodes from XLA source", len(arity_map))
    return result


# ---------------------------------------------------------------------------
# Deep merge
# ---------------------------------------------------------------------------


def _coerce_str_key_map(data: TomlValue) -> dict[str, TomlValue]:
    """Normalize a mapping to ``dict[str, TomlValue]`` (stringify keys)."""
    if not isinstance(data, Mapping):
        return {}
    mapping = cast(Mapping[str, TomlValue], data)
    return {str(k): v for k, v in mapping.items()}


def deep_merge(base: Mapping[str, TomlValue], overlay: Mapping[str, TomlValue]) -> dict[str, TomlValue]:
    """Deep merge overlay into base. Overlay values win at leaf level."""
    result: dict[str, TomlValue] = dict(base)
    for key, val in overlay.items():
        if key not in result:
            result[key] = val
            continue
        existing = result[key]
        if isinstance(existing, dict) and isinstance(val, dict):
            result[key] = deep_merge(_coerce_str_key_map(existing), _coerce_str_key_map(val))
        else:
            result[key] = val
    return result


# ---------------------------------------------------------------------------
# TOML writer
# ---------------------------------------------------------------------------


def _strip_false_optional(data: Mapping[str, TomlValue]) -> dict[str, TomlValue]:
    """Remove ``optional = false`` from attr specs (it's the default)."""
    result: dict[str, TomlValue] = dict(data)
    attrs_value = result.get("attrs")
    if isinstance(attrs_value, dict):
        cleaned: dict[str, TomlValue] = {}
        for attr_key, spec_obj in _coerce_str_key_map(attrs_value).items():
            if isinstance(spec_obj, dict):
                spec = _coerce_str_key_map(spec_obj)
                if spec.get("optional") is False:
                    cleaned[attr_key] = {k: v for k, v in spec.items() if k != "optional"}
                    continue
            cleaned[attr_key] = spec_obj
        result["attrs"] = cleaned
    return result


def generate_toml_string(data: Mapping[str, TomlValue]) -> str:
    """Serialize opcode attrs dict to TOML string."""
    doc = tomlkit.document()
    _ = doc.add(tomlkit.comment("Generated by _extract_opcode_attrs.py -- DO NOT EDIT."))
    _ = doc.add(tomlkit.comment("Manual overrides go in opcode_attrs_overlay.toml."))
    _ = doc.add(tomlkit.nl())

    if "_categories" in data:
        categories = tomlkit.table()
        for ck, cv in _coerce_str_key_map(data["_categories"]).items():
            categories[ck] = cv
        _ = doc.add("_categories", categories)
        _ = doc.add(tomlkit.nl())

    for opcode_key in sorted(k for k in data if not k.startswith("_")):
        entry = tomlkit.table()
        raw_entry = data[opcode_key]
        if isinstance(raw_entry, Mapping):
            normalized = _coerce_str_key_map(cast(TomlValue, raw_entry))
            for ek, ev in _strip_false_optional(normalized).items():
                entry[ek] = ev
        _ = doc.add(opcode_key, entry)

    return doc.as_string()
