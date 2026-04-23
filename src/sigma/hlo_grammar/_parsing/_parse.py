"""Public parse API for HLO and MLIR text formats."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

from sigma.hlo_grammar._logging import get_logger
from sigma.hlo_grammar._models._attrs import (
    OperandAlias,
    parse_input_output_alias,
    parse_operand_aliasing,
)
from sigma.hlo_grammar._parsing._grammars import hlo_parser, mlir_parser
from sigma.hlo_grammar._parsing._hlo import hlo_tree_to_module
from sigma.hlo_grammar._parsing._mlir import mlir_tree_to_module
from sigma.hlo_grammar._parsing._pre_extract import PreExtracted

if TYPE_CHECKING:
    from sigma.hlo_grammar._models._base import HloMod

_log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Text preparation helpers
# ---------------------------------------------------------------------------

_DEBUG_SECTIONS = frozenset({"FileNames", "FunctionNames", "FileLocations", "StackFrames"})

# Balanced-brace attributes that the grammar cannot parse.
# Each is stripped from the HLO text before parsing.
_STRIPPED_BRACE_ATTRS = (
    "entry_computation_layout",
    "frontend_attributes",
    "backend_config",
    "input_output_alias",
    "operand_layout_constraints",
    "output_to_operand_aliasing",
    "control-predecessors",
)

# Precompiled patterns for _prepare_hlo_text cleanup.
_IS_SCHEDULED_RE = re.compile(r",\s*is_scheduled=\w+")
_ALLOW_SPMD_RE = re.compile(r",\s*allow_spmd_sharding_propagation_to_\w+=\{[^}]*\}")
_C_COMMENT_RE = re.compile(r"/\*.*?\*/")
_METADATA_RE = re.compile(r",?\s*metadata=\{[^}]*\}")
_DOUBLE_COMMA_RE = re.compile(r",\s*,")
_TRAILING_COMMA_RE = re.compile(r",\s*\n(\s*\n)*(\s*[}\)])")
_EXCESS_BLANK_RE = re.compile(r"\n{3,}")
_META_SOURCE_FILE_RE = re.compile(r'source_file="([^"]*)"')
_META_SOURCE_LINE_RE = re.compile(r"source_line=(\d+)")

# stack_frame_id debug section parsing (CPU-format HLO)
_STACK_FRAME_META_RE = re.compile(r"%([\w.]+)\s*=.*?metadata=\{[^}]*stack_frame_id=(\d+)[^}]*\}")
_FILENAME_ENTRY_RE = re.compile(r'^\s*(\d+)\s+"([^"]+)"\s*$', re.MULTILINE)
_FILE_LOC_ENTRY_RE = re.compile(
    r"^\s*(\d+)\s+\{[^}]*file_name_id=(\d+)[^}]*line=(\d+)[^}]*\}",
    re.MULTILINE,
)
_STACK_FRAME_ENTRY_RE = re.compile(
    r"^\s*(\d+)\s+\{[^}]*file_location_id=(\d+)[^}]*parent_frame_id=(-?\d+)[^}]*\}",
    re.MULTILINE,
)

# MLIR loc("file":line:col) — may be nested: loc(callsite("f":1:0 at "g":2:0))
# We capture the innermost (first) file:line pair.
_MLIR_LOC_RE = re.compile(r'loc\("([^"]+)":(\d+):\d+')
# Full loc(...) annotation for stripping — handles nested parens.
_MLIR_LOC_STRIP_RE = re.compile(r"\s*loc\([^)]*(?:\([^)]*\)[^)]*)*\)")
# SSA result pattern: %name = or %0, %1 = (multiple results)
_MLIR_SSA_RESULT_RE = re.compile(r"%(\w+)\s*(?:,\s*%\w+\s*)*=")


class _PreparedHlo(NamedTuple):
    """Result of :func:`_prepare_hlo_text` — cleaned text plus extracted metadata."""

    text: str
    pre: PreExtracted = PreExtracted()


# Regex to capture the boolean value from is_scheduled=true/false.
_IS_SCHEDULED_VAL_RE = re.compile(r"is_scheduled=(\w+)")

# Regex to find instruction name from line context (for per-instruction extraction).
_INSTR_NAME_RE = re.compile(r"%(\S+?)\s*=")


class _BraceSpan:
    """Location of a ``key={...}`` occurrence found by :func:`_find_brace_attr`."""

    __slots__ = ("brace_start", "end", "start")

    def __init__(self, start: int, brace_start: int, end: int) -> None:
        self.start = start
        self.brace_start = brace_start
        self.end = end

    @property
    def inner(self) -> slice:
        """Slice for the content between the braces (excluding ``{`` and ``}``)."""
        return slice(self.brace_start + 1, self.end)


def _find_matching_brace(text: str, brace_start: int) -> int | None:
    """Return the position of the ``}`` that closes the ``{`` at *brace_start*.

    Skips braces inside double-quoted strings so that content like
    ``"val{"`` does not corrupt the depth count.
    """
    depth = 0
    in_string = False
    i = brace_start
    while i < len(text):
        ch = text[i]
        if in_string:
            if ch == "\\" and i + 1 < len(text):
                i += 2  # skip escaped character
                continue
            if ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _find_brace_attr(text: str, attr_name: str, search_from: int = 0) -> _BraceSpan | None:
    """Find the next ``attr_name={...}`` in *text*, handling nested braces.

    Returns a :class:`_BraceSpan` with the start of the key, the opening brace,
    and the closing brace positions — or ``None`` if not found.
    """
    needle = f"{attr_name}="
    idx = text.find(needle, search_from)
    if idx == -1:
        return None

    brace_start = idx + len(needle)
    if brace_start >= len(text) or text[brace_start] != "{":
        return None

    end = _find_matching_brace(text, brace_start)
    return _BraceSpan(idx, brace_start, end) if end is not None else None


def _remove_balanced_brace_attr(text: str, attr_name: str) -> str:
    r"""Remove **all** ``key={...}`` occurrences whose value may contain nested braces.

    Scans backward from each match past whitespace and newlines to consume a
    leading comma, handling both same-line (``, attr={}``) and multi-line
    (``,...\n  attr={}``) separators.
    """
    while (span := _find_brace_attr(text, attr_name)) is not None:
        start = span.start
        # Scan backward past whitespace/newlines to find a leading comma.
        probe = start - 1
        while probe >= 0 and text[probe] in " \t\n\r":
            probe -= 1
        if probe >= 0 and text[probe] == ",":
            start = probe
        text = text[:start] + text[span.end + 1 :]
    return text


def _remove_balanced_brace_attr_quote(text: str, attr_name: str) -> str:
    """Replace ``key={...}`` with ``key="..."`` using balanced-brace matching.

    Handles nested braces inside the value (e.g. ``{devices=[2,4]T(1,0)}``).
    """
    search_from = 0
    while (span := _find_brace_attr(text, attr_name, search_from)) is not None:
        inner = text[span.inner]
        replacement = f'{attr_name}="{inner}"'
        text = text[: span.start] + replacement + text[span.end + 1 :]
        search_from = span.start + len(replacement)
    return text


def _find_instruction_name(text: str, before: int) -> str | None:
    """Scan backward from *before* to find the ``%name =`` that owns this position.

    Stops at a closing brace (computation boundary) or start of text.
    """
    pos = before
    while pos > 0:
        line_start = text.rfind("\n", 0, pos) + 1
        line_prefix = text[line_start:pos]
        if m := _INSTR_NAME_RE.search(line_prefix):
            return m.group(1)
        if line_prefix.lstrip().startswith("}"):
            return None
        pos = line_start - 1
    return None


def _extract_per_instruction_brace_attr(text: str, attr_name: str) -> dict[str, str]:
    """Extract all ``attr_name={...}`` values keyed by their instruction name.

    Returns a mapping from instruction name (without ``%``) to the inner text
    between the braces.
    """
    result: dict[str, str] = {}
    search_from = 0
    while (span := _find_brace_attr(text, attr_name, search_from)) is not None:
        name = _find_instruction_name(text, span.start)
        if name is not None:
            result[name] = text[span.inner]
        else:
            _log.debug("could not find instruction name for %s attr at position %d", attr_name, span.start)
        search_from = span.end + 1
    return result


def _extract_debug_section(text: str, header: str) -> str:
    """Return the text block for a debug section (e.g. ``FileNames``), or empty string."""
    idx = text.find(f"\n{header}\n")
    if idx == -1:
        # Could be at the very start of text (no leading newline).
        if text.startswith(f"{header}\n"):
            idx = 0
        else:
            return ""
    start = idx + len(header) + (2 if idx > 0 else 1)
    # Section ends at next section header or blank line.
    end = len(text)
    for section in _DEBUG_SECTIONS:
        si = text.find(f"\n{section}\n", start)
        if si != -1 and si < end:
            end = si
    blank = text.find("\n\n", start)
    if blank != -1 and blank < end:
        end = blank
    return text[start:end]


def _resolve_stack_frame_locations(text: str) -> dict[str, tuple[str, int]]:
    """Parse debug sections and resolve ``stack_frame_id`` references to ``(file, line)``.

    Must be called on the *original* HLO text before debug sections are stripped.
    Walks parent chains to skip library frames (``site-packages/``).
    """
    filenames_text = _extract_debug_section(text, "FileNames")
    locations_text = _extract_debug_section(text, "FileLocations")
    frames_text = _extract_debug_section(text, "StackFrames")

    if not filenames_text or not locations_text or not frames_text:
        return {}

    filenames: dict[int, str] = {int(m.group(1)): m.group(2) for m in _FILENAME_ENTRY_RE.finditer(filenames_text)}
    file_locs: dict[int, tuple[int, int]] = {
        int(m.group(1)): (int(m.group(2)), int(m.group(3))) for m in _FILE_LOC_ENTRY_RE.finditer(locations_text)
    }
    frames: dict[int, tuple[int, int]] = {
        int(m.group(1)): (int(m.group(2)), int(m.group(3))) for m in _STACK_FRAME_ENTRY_RE.finditer(frames_text)
    }

    if not filenames or not file_locs or not frames:
        return {}

    def _resolve(frame_id: int) -> tuple[str, int] | None:
        visited: set[int] = set()
        fid = frame_id
        while fid in frames and fid not in visited:
            visited.add(fid)
            loc_id, parent_id = frames[fid]
            if loc_id not in file_locs:
                break
            fname_id, line = file_locs[loc_id]
            fname = filenames.get(fname_id)
            if fname is None:
                break
            if "site-packages/" not in fname:
                return (fname, line)
            # Library code — try parent.
            if parent_id < 0 or parent_id == fid:
                return (fname, line)  # no parent, use library frame
            fid = parent_id
        # Fallback: return leaf frame.
        if frame_id in frames:
            loc_id, _ = frames[frame_id]
            if loc_id in file_locs:
                fname_id, line = file_locs[loc_id]
                fname = filenames.get(fname_id)
                if fname is not None:
                    return (fname, line)
        return None

    result: dict[str, tuple[str, int]] = {}
    for m in _STACK_FRAME_META_RE.finditer(text):
        instr_name = m.group(1)
        resolved = _resolve(int(m.group(2)))
        if resolved is not None:
            result[instr_name] = resolved

    return result


def _strip_debug_sections(text: str) -> str:
    """Remove JAX debug info sections (FileNames, FunctionNames, etc.)."""
    lines = text.split("\n")
    result: list[str] = []
    skip_section = False

    for line in lines:
        stripped = line.strip()
        if stripped in _DEBUG_SECTIONS:
            skip_section = True
            continue
        if skip_section:
            if not stripped:
                skip_section = False
            continue
        result.append(line)

    return "\n".join(result)


def _extract_metadata(text: str) -> PreExtracted:
    """Extract metadata from raw HLO text (read-only — does not mutate *text*)."""
    # input_output_alias (module-level)
    alias_span = _find_brace_attr(text, "input_output_alias")
    if alias_span is not None:
        alias_inner = text[alias_span.inner]
        input_output_alias = parse_input_output_alias(alias_inner)
        if not input_output_alias and alias_inner.strip():
            _log.debug("input_output_alias present but parsed to empty: %r", alias_inner)
    else:
        input_output_alias = ()

    # output_to_operand_aliasing (per-instruction)
    operand_aliasing: dict[str, tuple[OperandAlias, ...]] = {}
    for name, inner in _extract_per_instruction_brace_attr(text, "output_to_operand_aliasing").items():
        parsed = parse_operand_aliasing(inner)
        if not parsed and inner.strip():
            _log.debug("output_to_operand_aliasing for %r parsed to empty: %r", name, inner)
        operand_aliasing[name] = parsed

    # control-predecessors (per-instruction)
    control_predecessors: dict[str, tuple[str, ...]] = {}
    for name, inner in _extract_per_instruction_brace_attr(text, "control-predecessors").items():
        preds = tuple(n.strip() for n in inner.split(",") if n.strip())
        if not preds and inner.strip():
            _log.debug("control-predecessors for %r parsed to empty: %r", name, inner)
        control_predecessors[name] = preds

    # source locations (per-instruction, from metadata={...})
    source_locations: dict[str, tuple[str, int]] = {}
    for name, inner in _extract_per_instruction_brace_attr(text, "metadata").items():
        sf_match = _META_SOURCE_FILE_RE.search(inner)
        sl_match = _META_SOURCE_LINE_RE.search(inner)
        if sf_match and sl_match:
            source_locations[name] = (sf_match.group(1), int(sl_match.group(1)))

    # is_scheduled (module-level)
    is_scheduled = False
    if m := _IS_SCHEDULED_VAL_RE.search(text):
        is_scheduled = m.group(1).lower() == "true"

    return PreExtracted(
        is_scheduled=is_scheduled,
        input_output_alias=input_output_alias,
        control_predecessors=control_predecessors,
        operand_aliasing=operand_aliasing,
        source_locations=source_locations,
    )


def _strip_unparsable(text: str) -> str:
    """Remove constructs the Lark grammar cannot handle."""
    for attr_name in _STRIPPED_BRACE_ATTRS:
        text = _remove_balanced_brace_attr(text, attr_name)

    # Remove simple module-level attributes
    text = _IS_SCHEDULED_RE.sub("", text)
    text = _ALLOW_SPMD_RE.sub("", text)

    # Remove C-style inline comments (e.g. /*index=5*/)
    text = _C_COMMENT_RE.sub("", text)

    # Quote sharding values so the grammar handles them as ESCAPED_STRING
    # (complex forms like {devices=[2,4]T(1,0)} break attr_braces)
    text = _remove_balanced_brace_attr_quote(text, "sharding")

    # Remove metadata={...} attributes (no nested braces)
    text = _METADATA_RE.sub("", text)

    # Clean up artifacts
    text = _DOUBLE_COMMA_RE.sub(",", text)
    text = _TRAILING_COMMA_RE.sub(r"\n\2", text)
    text = _EXCESS_BLANK_RE.sub("\n\n", text)
    return text.strip() + "\n"


def _prepare_hlo_text(text: str) -> _PreparedHlo:
    """Prepare HLO text for parsing: extract metadata, then strip unparsable constructs."""
    # Resolve stack_frame_id BEFORE debug sections are stripped.
    stack_frame_locs = _resolve_stack_frame_locations(text)
    text = _strip_debug_sections(text)
    pre = _extract_metadata(text)
    # Merge: inline source locations (from metadata) take priority.
    if stack_frame_locs:
        merged = {**stack_frame_locs, **pre.source_locations}
        pre = pre._replace(source_locations=merged)
    text = _strip_unparsable(text)
    return _PreparedHlo(text=text, pre=pre)


def parse_hlo(text: str) -> HloMod:
    """Parse compiled HLO text into a structured module.

    Handles raw output from JAX's ``compiled.as_text()`` by stripping
    debug sections, metadata attributes, and other unparsable constructs
    before feeding the text to the grammar.

    Args:
        text: HLO text (e.g. from ``jax.jit(fn).lower(...).compile().as_text()``).

    Returns
    -------
        Parsed :class:`HloMod`.
    """
    prepared = _prepare_hlo_text(text)
    tree = hlo_parser().parse(prepared.text)  # pyright: ignore[reportUnknownMemberType]
    return hlo_tree_to_module(tree, prepared.pre)


def _extract_mlir_source_locations(text: str) -> dict[str, tuple[str, int]]:
    """Extract source locations from MLIR ``loc("file":line:col)`` annotations.

    Returns a mapping from SSA result name (without ``%``) to (file, line).
    """
    source_locations: dict[str, tuple[str, int]] = {}
    for line in text.split("\n"):
        loc_match = _MLIR_LOC_RE.search(line)
        if loc_match is None:
            continue
        ssa_match = _MLIR_SSA_RESULT_RE.search(line)
        if ssa_match is None:
            continue
        source_locations[ssa_match.group(1)] = (loc_match.group(1), int(loc_match.group(2)))
    return source_locations


def _strip_mlir_loc(text: str) -> str:
    """Remove ``loc(...)`` annotations from MLIR text."""
    return _MLIR_LOC_STRIP_RE.sub("", text)


def parse_mlir(text: str) -> HloMod:
    """Parse StableHLO/MLIR text into a structured module.

    Args:
        text: MLIR text (e.g. from ``jax.jit(fn).lower(...).as_text()``).

    Returns
    -------
        Parsed :class:`HloMod`.
    """
    source_locations = _extract_mlir_source_locations(text)
    if source_locations:
        text = _strip_mlir_loc(text)
    tree = mlir_parser().parse(text)  # pyright: ignore[reportUnknownMemberType]
    return mlir_tree_to_module(tree, source_locations=source_locations)
