"""Lark parse tree -> HloMod conversion for HLO format."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from lark import Token, Tree

from sigma.hlo_grammar._models._base import Dim, HloComp, HloInstr, HloMod, HloShape
from sigma.hlo_grammar._models._opcode import Opcode
from sigma.hlo_grammar._parsing._fields import InstructionKwargs, build_instruction, pop_sharding
from sigma.hlo_grammar._parsing._pre_extract import PreExtracted
from sigma.hlo_grammar._parsing._tree import child_trees, first_token, first_tree

if TYPE_CHECKING:
    from collections.abc import Callable


# ---------------------------------------------------------------------------
# Shape extraction
# ---------------------------------------------------------------------------


_SHAPE_NODE_NAMES = frozenset({"array_shape", "tuple_shape", "token_shape"})


class _LayoutInfo(NamedTuple):
    """Layout information extracted from a layout_clause node."""

    layout: tuple[int, ...] | None
    memory_space: int | None


def _extract_layout_info(layout_node: Tree[Token]) -> _LayoutInfo:
    """Extract minor-to-major layout and memory_space from a layout_clause node."""
    layout: tuple[int, ...] | None = None
    memory_space: int | None = None

    mtm = first_tree(layout_node, "minor_to_major")
    if mtm is not None:
        layout = tuple(int(str(t)) for t in mtm.children if isinstance(t, Token))

    ms_node = next(layout_node.find_data("memory_space"), None)
    if ms_node is not None:
        tok = next((t for t in ms_node.children if isinstance(t, Token)), None)
        if tok is not None:
            memory_space = int(str(tok))

    return _LayoutInfo(layout, memory_space)


def _dim_value(tok: Token | Tree[Token]) -> Dim:
    """Convert a dim child to int or ``"?"``."""
    if isinstance(tok, Token):
        return int(tok) if str(tok) != "?" else "?"
    return int(str(tok.children[0])) if tok.children else "?"


def _build_array_shape(node: Tree[Token]) -> HloShape:
    dtype = ""
    dims: tuple[Dim, ...] = ()
    layout_info = _LayoutInfo(None, None)

    for child in node.children:
        if isinstance(child, Tree):
            if child.data == "primitive":
                dtype = str(child.children[0])
            elif child.data == "dims":
                dims = tuple(_dim_value(d) for d in child.find_data("dim"))
            elif child.data == "layout_clause":
                layout_info = _extract_layout_info(child)
        elif isinstance(child, Token) and child.type == "PRIMITIVE_TYPE":  # pyright: ignore[reportUnnecessaryIsInstance]
            dtype = str(child)

    if dtype == "token" and not dims:
        return HloShape(dtype="token", dims=())

    return HloShape(dtype=dtype, dims=dims, layout=layout_info.layout, memory_space=layout_info.memory_space)


def _build_tuple_shape(node: Tree[Token]) -> HloShape:
    elements: list[HloShape] = []
    layout_info = _LayoutInfo(None, None)

    for child in child_trees(node):
        if child.data in _SHAPE_NODE_NAMES:
            elements.append(_build_shape(child))
        elif child.data == "layout_clause":
            layout_info = _extract_layout_info(child)

    return HloShape(
        dtype="tuple",
        dims=(),
        layout=layout_info.layout,
        memory_space=layout_info.memory_space,
        elements=tuple(elements),
    )


_HLO_SHAPE_BUILDERS: dict[str, Callable[[Tree[Token]], HloShape]] = {
    "array_shape": _build_array_shape,
    "tuple_shape": _build_tuple_shape,
    "token_shape": lambda _: HloShape(dtype="token", dims=()),
}


def _build_shape(node: Tree[Token]) -> HloShape:
    """Build an HloShape from an array_shape, tuple_shape, or token_shape node."""
    builder = _HLO_SHAPE_BUILDERS.get(node.data)
    if builder is not None:
        return builder(node)
    msg = f"Expected a shape node, got {node.data!r}"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# Symbol text extraction
# ---------------------------------------------------------------------------


def _extract_symbol_text_from_symbol(sym: Tree[Token]) -> str:
    """Extract text from a symbol node, stripping leading %."""
    return str(sym.children[0]).lstrip("%") if sym.children else ""


def _extract_symbol_text(node: Tree[Token]) -> str:
    """Extract symbol text from a node that contains a symbol child."""
    sym = first_tree(node, "symbol")
    if sym is not None:
        return _extract_symbol_text_from_symbol(sym)
    return next(
        (str(child).lstrip("%") for child in node.children if isinstance(child, Token)),
        "",
    )


class _ComputationHeader(NamedTuple):
    name: str
    is_entry: bool


def _parse_computation_header(header: Tree[Token]) -> _ComputationHeader:
    """Return computation name and entry flag from a computation_header node."""
    is_entry = first_token(header, "ENTRY_KW") is not None
    comp_name = first_tree(header, "computation_name")
    name = _extract_symbol_text(comp_name) if comp_name else ""
    return _ComputationHeader(name, is_entry)


# ---------------------------------------------------------------------------
# Attribute extraction
# ---------------------------------------------------------------------------


def _flatten_children(node: Tree[Token]) -> str:
    return " ".join(_flatten_value(c) for c in node.children)


def _flatten_window_body(node: Tree[Token]) -> str:
    """Flatten a window_body node into ``size=3x3 stride=2x2 pad=0_1x0_1``."""
    parts: list[str] = []
    for field in node.find_data("window_field"):
        key_tok = first_token(field, "IDENT")
        if key_tok is not None:
            val = " ".join(_flatten_value(c) for c in field.children if c is not key_tok)
            parts.append(f"{key_tok}={val}")
    return " ".join(parts)


def _flatten_braces(node: Tree[Token]) -> str:
    return "{" + _flatten_children(node) + "}"


def _flatten_brackets(node: Tree[Token]) -> str:
    return f"[{_flatten_children(node)}]"


def _flatten_symbol(node: Tree[Token]) -> str:
    return str(node.children[0])


def _flatten_attr(node: Tree[Token]) -> str:
    key_tok = first_token(node, "ATTR_KEY")
    key = str(key_tok) if key_tok else ""
    val = " ".join(_flatten_value(c) for c in node.children if c is not key_tok)
    return f"{key}={val}" if key else val


_FLATTEN_DISPATCH: dict[str, Callable[[Tree[Token]], str]] = {
    "window_body": _flatten_window_body,
    "attr_braces": _flatten_braces,
    "attr_brackets": _flatten_brackets,
    "symbol": _flatten_symbol,
    "attr": _flatten_attr,
}


def _flatten_value(node: Tree[Token] | Token) -> str:
    """Flatten a parse tree node into a string representation."""
    if isinstance(node, Token):
        return str(node)
    flattener = _FLATTEN_DISPATCH.get(node.data)
    return flattener(node) if flattener is not None else _flatten_children(node)


def _extract_single_attr(attr_node: Tree[Token]) -> tuple[str, str]:
    """Extract a single key=value pair from an attr or module_attr node."""
    key_tok = first_token(attr_node, "ATTR_KEY")
    key = str(key_tok) if key_tok else ""
    val = " ".join(_flatten_value(c) for c in attr_node.children if c is not key_tok)
    return key, val


def _extract_kv_pairs(node: Tree[Token], rule_name: str) -> dict[str, str]:
    """Extract key=value pairs from children matching *rule_name*."""
    attrs: dict[str, str] = {}
    for attr_node in node.find_data(rule_name):
        key, val = _extract_single_attr(attr_node)
        if key:
            attrs[key] = val
    return attrs


# ---------------------------------------------------------------------------
# Operand extraction
# ---------------------------------------------------------------------------


def _extract_operand_names(operands_node: Tree[Token]) -> list[str]:
    """Extract operand names/values from an operands node."""
    names: list[str] = []
    for child in operands_node.find_data("operand"):
        sym = next(child.find_data("symbol"), None)
        if sym is not None:
            names.append(_extract_symbol_text_from_symbol(sym))
        else:
            tok = next((t for t in child.children if isinstance(t, Token)), None)
            if tok is not None:
                names.append(str(tok))
    return names


def _extract_instruction_kwargs(node: Tree[Token]) -> InstructionKwargs:
    """Walk instruction children and return kwargs for HloInstr construction."""
    is_root = first_token(node, "ROOT_KW") is not None
    name = ""
    opcode: str | None = None
    shape: HloShape = HloShape(dtype="unknown", dims=())
    operand_names: list[str] = []
    raw_attrs: dict[str, str] = {}

    for child in child_trees(node):
        if child.data == "symbol" and not name:
            name = _extract_symbol_text_from_symbol(child)
        elif child.data in _SHAPE_NODE_NAMES:
            shape = _build_shape(child)
        elif child.data == "opcode":
            opcode = str(child.children[0])
        elif child.data == "operands":
            operand_names = _extract_operand_names(child)
        elif child.data == "attr_list":
            raw_attrs = _extract_kv_pairs(child, "attr")

    if opcode is None:
        msg = f"instruction {name!r} has no opcode node"
        raise ValueError(msg)

    return InstructionKwargs(
        name=name,
        opcode=opcode,
        shape=shape,
        is_root=is_root,
        operand_names=tuple(operand_names),
        attrs=raw_attrs,
        sharding=pop_sharding(raw_attrs),
    )


# ---------------------------------------------------------------------------
# Computation extraction
# ---------------------------------------------------------------------------


def _enrich_from_pre(kwargs: InstructionKwargs, pre: PreExtracted) -> InstructionKwargs:
    """Return *kwargs* enriched with pre-extracted side-channel data."""
    iname = kwargs["name"]
    has_ctrl = iname in pre.control_predecessors
    has_alias = iname in pre.operand_aliasing
    has_source = iname in pre.source_locations
    if not has_ctrl and not has_alias and not has_source:
        return kwargs
    enriched = InstructionKwargs(**kwargs)
    if has_ctrl:
        enriched["control_predecessors"] = pre.control_predecessors[iname]
    if has_alias:
        enriched["output_to_operand_aliasing"] = pre.operand_aliasing[iname]
    if has_source:
        sf, sl = pre.source_locations[iname]
        enriched["source_file"] = sf
        enriched["source_line"] = sl
    return enriched


def _build_computation(comp_node: Tree[Token], pre: PreExtracted) -> HloComp:
    name = ""
    is_entry = False
    instructions: list[HloInstr] = []

    for child in child_trees(comp_node):
        if child.data == "computation_header":
            name, is_entry = _parse_computation_header(child)
        elif child.data == "instruction":
            kwargs = _enrich_from_pre(_extract_instruction_kwargs(child), pre)
            instructions.append(build_instruction(kwargs))

    parameters = tuple(i for i in instructions if i.opcode == Opcode.PARAMETER)
    root = next((i for i in instructions if i.is_root), None)

    return HloComp(
        name=name,
        is_entry=is_entry,
        parameters=parameters,
        root=root,
        instructions=tuple(instructions),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def hlo_tree_to_module(tree: Tree[Token], pre: PreExtracted | None = None) -> HloMod:
    """Convert a Lark parse tree (from HLO grammar) into an HloMod."""
    if pre is None:
        pre = PreExtracted()
    module_node = tree.children[0] if tree.data == "start" else tree
    if not isinstance(module_node, Tree):
        msg = f"Expected Tree node, got {type(module_node).__name__}"
        raise TypeError(msg)

    name = ""
    attrs: dict[str, str] = {}
    computations: list[HloComp] = []

    for child in child_trees(module_node):
        if child.data == "module_name":
            name = _extract_symbol_text(child)
        elif child.data == "module_attr_list":
            attrs = _extract_kv_pairs(child, "module_attr")
        elif child.data == "computation":
            computations.append(_build_computation(child, pre))

    return HloMod(
        name=name,
        computations=tuple(computations),
        attrs=attrs,
        is_scheduled=pre.is_scheduled,
        input_output_alias=pre.input_output_alias,
    )
