"""Compiled HLO stack-frame extraction strategies.

Handles two compiled HLO metadata formats:
- Inline ``source_file`` / ``source_line`` inside ``metadata={...}`` blocks.
- CPU-format ``stack_frame_id`` resolved against FileNames / FileLocations /
  StackFrames debug sections appended to the HLO text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import NamedTuple, TypedDict

from sigma.hlo_analysis._types import SourceLocation, SourceLocationMap
from sigma.hlo_grammar import HloMod

# ---------------------------------------------------------------------------
# Compiled HLO: source_file / source_line inside metadata={...}
# ---------------------------------------------------------------------------

_HLO_METADATA_INLINE_RE: re.Pattern[str] = re.compile(r"%([\w.$-]+)\s*=.*?metadata=\{([^}]*)\}")
_HLO_METADATA_BLOCK_RE: re.Pattern[str] = re.compile(r"metadata=\{([^}]*)\}")
_HLO_INSTR_NAME_RE: re.Pattern[str] = re.compile(r"%([\w.$-]+)\s*=")

_SOURCE_FILE_RE: re.Pattern[str] = re.compile(r'source_file="([^"]*)"')
_SOURCE_LINE_RE: re.Pattern[str] = re.compile(r"source_line=(\d+)")

# ---------------------------------------------------------------------------
# Compiled HLO (CPU): stack_frame_id debug sections
# ---------------------------------------------------------------------------

_SECTION_HEADER_RE: re.Pattern[str] = re.compile(r"^(FileNames|FunctionNames|FileLocations|StackFrames)\s*$")
_INDEXED_STRING_RE: re.Pattern[str] = re.compile(r'^\s*(\d+)\s+"(.*)"')
_INDEXED_BRACES_RE: re.Pattern[str] = re.compile(r"^\s*(\d+)\s+\{(.*)\}")
_STACK_FRAME_ID_RE: re.Pattern[str] = re.compile(r"stack_frame_id=(\d+)")


class _FileLocationEntry(TypedDict, total=False):
    """Shape of a FileLocations debug section entry."""

    file_name_id: int
    line: int


class _StackFrameEntry(TypedDict, total=False):
    """Shape of a StackFrames debug section entry."""

    file_location_id: int
    parent_frame_id: int


class _ResolvedFrame(NamedTuple):
    """A resolved debug frame containing the source file name and line number."""

    file_name: str
    line: int


@dataclass(frozen=True, slots=True)
class _DebugSections:
    """Parsed debug sections from CPU-format compiled HLO."""

    file_names: dict[int, str]
    file_locations: dict[int, _FileLocationEntry]
    stack_frames: dict[int, _StackFrameEntry]

    def resolve_frame(self, frame_id: int) -> _ResolvedFrame | None:
        """Resolve a single frame to a :class:`_ResolvedFrame` or ``None``."""
        if (
            (frame := self.stack_frames.get(frame_id)) is not None
            and (loc_id := frame.get("file_location_id")) is not None
            and (loc := self.file_locations.get(loc_id)) is not None
            and (name_id := loc.get("file_name_id")) is not None
            and (fname := self.file_names.get(name_id)) is not None
        ):
            return _ResolvedFrame(file_name=fname, line=loc.get("line", 0))
        return None


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def _resolve_stack_frame(frame_id: int, sections: _DebugSections) -> SourceLocation | None:
    """Resolve a stack_frame_id to a SourceLocation.

    Walks up the parent chain, skipping library frames (``site-packages/``).
    Returns the first user-code frame, or the library frame as last resort.
    """
    visited: set[int] = set()
    fid: int | None = frame_id
    last_resort: SourceLocation | None = None

    while fid is not None and fid not in visited:
        visited.add(fid)
        resolved = sections.resolve_frame(fid)
        if resolved is None:
            break
        loc = SourceLocation(file=resolved.file_name, line=resolved.line)

        if "site-packages/" not in resolved.file_name:
            return loc

        last_resort = loc
        parent = sections.stack_frames[fid].get("parent_frame_id")
        fid = parent if parent is not None and parent >= 0 else None

    return last_resort


def _parse_indexed_attrs(body: str) -> dict[str, int]:
    """Parse ``key=value`` pairs from a brace-delimited body string."""
    result: dict[str, int] = {}
    for part in body.split():
        if "=" in part:
            k, _, v = part.partition("=")
            if v.lstrip("-").isdigit():
                result[k] = int(v)
    return result


def _parse_debug_sections(raw_text: str) -> _DebugSections:
    """Parse FileNames, FileLocations, and StackFrames debug sections."""
    file_names: dict[int, str] = {}
    file_locations: dict[int, _FileLocationEntry] = {}
    stack_frames: dict[int, _StackFrameEntry] = {}
    section: str | None = None

    for line in raw_text.splitlines():
        if hdr := _SECTION_HEADER_RE.match(line):
            section = hdr.group(1)
            continue

        match section:
            case "FileNames":
                if m := _INDEXED_STRING_RE.match(line):
                    file_names[int(m.group(1))] = m.group(2)
            case "FileLocations":
                if m := _INDEXED_BRACES_RE.match(line):
                    attrs = _parse_indexed_attrs(m.group(2))
                    entry: _FileLocationEntry = {}
                    if (v := attrs.get("file_name_id")) is not None:
                        entry["file_name_id"] = v
                    if (v := attrs.get("line")) is not None:
                        entry["line"] = v
                    file_locations[int(m.group(1))] = entry
            case "StackFrames":
                if m := _INDEXED_BRACES_RE.match(line):
                    attrs = _parse_indexed_attrs(m.group(2))
                    frame: _StackFrameEntry = {}
                    if (v := attrs.get("file_location_id")) is not None:
                        frame["file_location_id"] = v
                    if (v := attrs.get("parent_frame_id")) is not None:
                        frame["parent_frame_id"] = v
                    stack_frames[int(m.group(1))] = frame

    return _DebugSections(file_names, file_locations, stack_frames)


def _scan_metadata_pairs(raw_text: str) -> list[tuple[str, str]]:
    """Scan raw HLO text and return ``(instr_name, metadata_body)`` pairs.

    Uses line-by-line scanning to avoid catastrophic backtracking on large
    inputs.  Handles multi-line instructions by tracking the most recent
    ``%name =`` when the metadata block appears on a subsequent line.
    """
    pairs: list[tuple[str, str]] = []
    current_name: str | None = None

    for line in raw_text.splitlines():
        # Fast path: instruction name and metadata on the same line.
        if inline_m := _HLO_METADATA_INLINE_RE.search(line):
            pairs.append((inline_m.group(1), inline_m.group(2)))
            current_name = None
            continue

        # Multi-line instruction: track name, then match metadata on a later line.
        if name_m := _HLO_INSTR_NAME_RE.search(line):
            current_name = name_m.group(1)

        if current_name is not None and (meta_m := _HLO_METADATA_BLOCK_RE.search(line)):
            pairs.append((current_name, meta_m.group(1)))
            current_name = None

    return pairs


def extract_via_stack_frame_id(raw_text: str, pairs: list[tuple[str, str]] | None = None) -> SourceLocationMap:
    """Extract source locations from CPU-format HLO debug sections.

    Reads the ``stack_frame_id`` field from instruction metadata and resolves
    it against the ``FileNames``, ``FileLocations``, and ``StackFrames`` debug
    sections appended to the compiled HLO text.  Skips library frames
    (``site-packages/``) in favour of the nearest user-code ancestor.

    Parameters
    ----------
    raw_text : str
        Full compiled HLO text containing both instruction definitions and the
        optional debug sections at the end.
    pairs : list[tuple[str, str]] | None
        Pre-scanned ``(instr_name, metadata_body)`` pairs.  When ``None`` the
        scan is run here — callers that have already scanned the text can pass
        the result to avoid re-scanning.

    Returns
    -------
    SourceLocationMap
        Mapping from instruction name to :class:`~sigma.hlo_analysis._types.SourceLocation`.
        Empty when no debug sections are present or no ``stack_frame_id``
        metadata is found.
    """
    sections = _parse_debug_sections(raw_text)
    if not sections.stack_frames:
        return {}

    if pairs is None:
        pairs = _scan_metadata_pairs(raw_text)

    result: SourceLocationMap = {}
    for instr_name, meta_body in pairs:
        if sf_m := _STACK_FRAME_ID_RE.search(meta_body):
            loc = _resolve_stack_frame(int(sf_m.group(1)), sections)
            if loc is not None:
                result[instr_name] = loc
    return result


def extract_from_compiled_hlo(raw_text: str) -> SourceLocationMap:
    """Extract source locations from compiled HLO metadata blocks.

    Tries inline ``source_file`` / ``source_line`` first.  Falls back to
    ``stack_frame_id`` resolution when the inline format yields nothing.
    Metadata pairs are scanned once and reused across both paths.

    Parameters
    ----------
    raw_text : str
        Raw compiled HLO text (must start with ``HloModule``).

    Returns
    -------
    SourceLocationMap
        Mapping from instruction name to :class:`~sigma.hlo_analysis._types.SourceLocation`.
        Empty when no metadata blocks are present.
    """
    pairs = _scan_metadata_pairs(raw_text)

    # Try inline source_file / source_line first.
    result: SourceLocationMap = {}
    for instr_name, meta_body in pairs:
        if file_m := _SOURCE_FILE_RE.search(meta_body):
            line_m = _SOURCE_LINE_RE.search(meta_body)
            line_no = int(line_m.group(1)) if line_m else 0
            result[instr_name] = SourceLocation(file=file_m.group(1), line=line_no)
    return result or extract_via_stack_frame_id(raw_text, pairs)


class CompiledHloExtractor:
    """Strategy: regex over compiled HLO text (HloModule prefix)."""

    @staticmethod
    def try_extract(module: HloMod, raw_text: str) -> SourceLocationMap:
        """Extract source locations from compiled HLO text.

        Returns an empty map when the text does not start with ``HloModule``.
        Filters results to only include instructions present in *module*.
        """
        if not raw_text.lstrip().startswith("HloModule"):
            return {}
        locations = extract_from_compiled_hlo(raw_text)
        known_names = {inst.name for inst in module.all_instructions}
        return {name: loc for name, loc in locations.items() if name in known_names}
