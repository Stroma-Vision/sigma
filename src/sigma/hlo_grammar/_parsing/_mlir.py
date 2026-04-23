"""Lark parse tree -> HloMod conversion for MLIR/StableHLO format."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, NamedTuple

from lark import Token, Tree

from sigma.hlo_grammar._models._base import Dim, HloComp, HloInstr, HloMod, HloShape
from sigma.hlo_grammar._models._opcode import Opcode
from sigma.hlo_grammar._parsing._fields import InstructionKwargs, build_instruction
from sigma.hlo_grammar._parsing._tree import child_trees, first_tree

if TYPE_CHECKING:
    from collections.abc import Callable

# Node names that represent MLIR types we convert to shapes.
_MLIR_TYPE_NODES = frozenset({"tensor_type", "tuple_type", "token_type", "mlir_scalar_type", "index_type", "none_type"})

# Opcodes that are region terminators - we skip creating instructions for them.
_MLIR_SKIP_OPCODES = frozenset({"return", "stablehlo.return", "func.return", "scf.yield", "scf.condition"})

_UNKNOWN_SHAPE = HloShape(dtype="unknown", dims=())


# ---------------------------------------------------------------------------
# Entry computation heuristic
# ---------------------------------------------------------------------------


def _mlir_set_entry(computations: list[HloComp]) -> list[HloComp]:
    """Return *computations* with exactly one marked as the entry point."""
    if not computations:
        return computations

    # If any is already marked entry, done.
    if any(c.is_entry for c in computations):
        return computations

    # Prefer "main", else first.
    idx = next((i for i, c in enumerate(computations) if c.name == "main"), 0)
    result = list(computations)
    result[idx] = dataclasses.replace(result[idx], is_entry=True)
    return result


# ---------------------------------------------------------------------------
# MLIR flatten helper
# ---------------------------------------------------------------------------


def _mlir_flatten(node: Tree[Token] | Token) -> str:
    """Flatten a node into a string representation."""
    if isinstance(node, Token):
        return str(node)
    return " ".join(_mlir_flatten(c) for c in node.children)


def _mlir_parse_attr_pair(attr_node: Tree[Token]) -> tuple[str, str] | None:
    """Parse a single ``mlir_attr`` node into a (key, value) pair, or None if no key found."""
    key = ""
    val = ""
    for child in attr_node.children:
        if isinstance(child, Tree) and child.data == "mlir_attr_key":
            key = _mlir_flatten(child)
        elif isinstance(child, Token) and child.type in {"BARE_ATTR_KEY", "ESCAPED_STRING"}:
            if not key:
                key = str(child).strip('"')
            else:
                val = str(child).strip('"')
        elif isinstance(child, Token):
            val = str(child)
        else:
            val = _mlir_flatten(child)
    return (key, val) if key else None


def _mlir_collect_attr_dict(node: Tree[Token]) -> dict[str, str]:
    """Extract key=value pairs from an ``mlir_attr_dict`` node."""
    attrs: dict[str, str] = {}
    for attr_node in node.find_data("mlir_attr"):
        pair = _mlir_parse_attr_pair(attr_node)
        if pair is not None:
            attrs[pair[0]] = pair[1]
    return attrs


# ---------------------------------------------------------------------------
# Module attributes
# ---------------------------------------------------------------------------


def _mlir_extract_module_attrs(node: Tree[Token]) -> dict[str, str]:
    """Extract attributes from ``module_attrs`` (contains mlir_attr_dict)."""
    attr_dict = next(node.find_data("mlir_attr_dict"), None)
    return _mlir_collect_attr_dict(attr_dict) if attr_dict is not None else {}


class _FuncHeader(NamedTuple):
    name: str
    func_args: Tree[Token] | None


def _mlir_extract_func_header(func_node: Tree[Token]) -> _FuncHeader:
    """Extract function name and args node from ``func_def``."""
    fn = first_tree(func_node, "func_name")
    name = str(fn.children[0]).lstrip("@") if fn else ""
    return _FuncHeader(name, first_tree(func_node, "func_args"))


# ---------------------------------------------------------------------------
# MLIR type -> HloShape
# ---------------------------------------------------------------------------


def _mlir_build_shape(node: Tree[Token]) -> HloShape:
    """Build an HloShape from an MLIR type node."""
    builder = _MLIR_SHAPE_BUILDERS.get(node.data)
    if builder is not None:
        return builder(node)
    msg = f"Unexpected MLIR type node: {node.data!r}"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# MLIR SSA name helper
# ---------------------------------------------------------------------------


def _mlir_ssa_name(ssa_node: Tree[Token]) -> str:
    """Extract the name from an ``ssa_value`` node, stripping the leading ``%``."""
    return str(ssa_node.children[0]).lstrip("%") if ssa_node.children else ""


def _mlir_build_parameter(func_arg: Tree[Token], index: int) -> HloInstr:
    """Build a ``parameter`` HloInstr from a ``func_arg`` node."""
    ssa_name = ""
    shape = _UNKNOWN_SHAPE

    for child in child_trees(func_arg):
        if child.data == "ssa_value":
            ssa_name = _mlir_ssa_name(child)
        elif child.data in _MLIR_TYPE_NODES:
            shape = _mlir_build_shape(child)

    return HloInstr(
        name=ssa_name,
        opcode=Opcode.PARAMETER,
        shape=shape,
        is_root=False,
        operand_names=(),
        attrs={"parameter_number": str(index)},
    )


def _mlir_extract_result_names(op_node: Tree[Token]) -> list[str]:
    """Extract result SSA names from ``op_result_list``."""
    orl = next(op_node.find_data("op_result_list"), None)
    if orl is None:
        return []
    return [_mlir_ssa_name(child) for child in orl.children if isinstance(child, Tree) and child.data == "ssa_value"]


# ---------------------------------------------------------------------------
# Operand extraction from op_operand_section
# ---------------------------------------------------------------------------


# Token types in ``op_operand_section`` that map directly to attr keys.
_OPERAND_TOKEN_ATTR_MAP: dict[str, str] = {
    "COMPARISON_DIR": "direction",
    "COMPARISON_TYPE": "compare_type",
}


def _mlir_extract_operands_and_attrs(section: Tree[Token]) -> tuple[list[str], dict[str, str]]:
    """Extract SSA operand names and inline attrs from ``op_operand_section`` in a single pass.

    Operand names come from ``ssa_value`` and ``paren_operand_group`` children.
    Attrs come from ``mlir_attr_dict``, ``slice_bracket``, ``COMPARISON_DIR``,
    ``COMPARISON_TYPE``, and ``AT_SYMBOL`` children.
    """
    names: list[str] = []
    attrs: dict[str, str] = {}
    for child in section.children:
        if isinstance(child, Tree):
            if child.data == "ssa_value":
                names.append(_mlir_ssa_name(child))
            elif child.data == "paren_operand_group":
                names.extend(_mlir_ssa_name(sv) for sv in child.find_data("ssa_value"))
            elif child.data == "mlir_attr_dict":
                attrs |= _mlir_collect_attr_dict(child)
            elif child.data == "slice_bracket":
                attrs["slice"] = _mlir_flatten(child)
        elif isinstance(child, Token):
            if attr_key := _OPERAND_TOKEN_ATTR_MAP.get(child.type):
                attrs[attr_key] = str(child)
            elif child.type == "AT_SYMBOL":
                attrs["custom_call_target"] = str(child).lstrip("@")
    return names, attrs


def _mlir_type_list_result(type_list: Tree[Token]) -> HloShape:
    """Extract result shape from ``mlir_type_list``.

    If there's a single type, return its shape. If multiple, wrap in a tuple shape.
    """
    type_nodes = [c for c in type_list.children if isinstance(c, Tree) and c.data in _MLIR_TYPE_NODES]
    match type_nodes:
        case [single]:
            return _mlir_build_shape(single)
        case [_, *_]:
            elements = tuple(_mlir_build_shape(t) for t in type_nodes)
            return HloShape(dtype="tuple", dims=(), elements=elements)
        case _:
            return _UNKNOWN_SHAPE


def _mlir_last_child_shape(children: list[Tree[Token]]) -> HloShape:
    """Extract shape from the last Tree child (the output side of ``->``).

    Used by both ``function_type`` (``(inputs) -> output``) and
    ``bare_arrow_type`` (``type -> output``).
    """
    if not children:
        return _UNKNOWN_SHAPE
    out_node = children[-1]
    if out_node.data in _MLIR_TYPE_NODES:
        return _mlir_build_shape(out_node)
    if out_node.data == "mlir_type_list":
        return _mlir_type_list_result(out_node)
    return _UNKNOWN_SHAPE


def _mlir_function_type_result(func_type: Tree[Token]) -> HloShape:
    """Extract the result type from ``function_type``: ``(inputs) -> output``."""
    return _mlir_last_child_shape(list(child_trees(func_type)))


# ---------------------------------------------------------------------------
# Type-signature -> result shape
# ---------------------------------------------------------------------------


def _mlir_bare_arrow_result(arrow_node: Tree[Token]) -> HloShape:
    """Extract result type from ``bare_arrow_type``: ``type -> output``."""
    return _mlir_last_child_shape(list(child_trees(arrow_node))[1:])


def _mlir_extract_result_shape(sig_node: Tree[Token]) -> HloShape:
    """Extract the *result* shape from a ``type_signature`` node.

    A type_signature is either:
      - ``function_type``: ``(inputs) -> output`` -- result is the output side
      - ``bare_arrow_type``: ``type -> output`` -- result is the output side
      - ``mlir_type_list``: a plain list of types -- result is the single/last type
    """
    for child in child_trees(sig_node):
        if child.data == "function_type":
            return _mlir_function_type_result(child)
        if child.data == "bare_arrow_type":
            return _mlir_bare_arrow_result(child)
        if child.data == "mlir_type_list":
            return _mlir_type_list_result(child)
        if child.data in _MLIR_TYPE_NODES:
            return _mlir_build_shape(child)
    return _UNKNOWN_SHAPE


class _OpBody(NamedTuple):
    """Parsed contents of an MLIR operation body."""

    opcode: str
    operand_names: tuple[str, ...]
    shape: HloShape
    attrs: dict[str, str]


def _mlir_parse_keyword_arg(kw_node: Tree[Token]) -> tuple[str, str] | None:
    """Parse a single ``op_keyword_arg`` node into a (key, value) pair, or None if no key found."""
    key = ""
    val = ""
    for child in kw_node.children:
        if isinstance(child, Token) and child.type == "OP_KEYWORD":
            key = str(child)
        else:
            val = _mlir_flatten(child)
    return (key, val) if key else None


def _mlir_extract_keyword_attrs(section: Tree[Token]) -> dict[str, str]:
    """Extract key=value pairs from ``op_keyword_arg`` nodes in an operand section."""
    attrs: dict[str, str] = {}
    for kw_node in section.find_data("op_keyword_arg"):
        pair = _mlir_parse_keyword_arg(kw_node)
        if pair is not None:
            attrs[pair[0]] = pair[1]
    return attrs


def _mlir_extract_dict_attrs(node: Tree[Token]) -> dict[str, str]:
    """Extract attrs from ``angle_attr_dict`` and ``mlir_attr_dict`` children."""
    attrs: dict[str, str] = {}
    for child in node.children:
        if isinstance(child, Tree) and child.data in {"angle_attr_dict", "mlir_attr_dict"}:
            attrs |= _mlir_collect_attr_dict(child)
    return attrs


def _mlir_parse_generic_op(node: Tree[Token]) -> _OpBody:
    """Parse a ``generic_op`` node."""
    opcode = ""
    operand_names: list[str] = []
    result_shape = _UNKNOWN_SHAPE
    attrs: dict[str, str] = {}

    for child in child_trees(node):
        if child.data == "op_name":
            opcode = str(child.children[0])
        elif child.data == "op_operand_section":
            operand_names, section_attrs = _mlir_extract_operands_and_attrs(child)
            attrs |= section_attrs
            attrs.update(_mlir_extract_keyword_attrs(child))
        elif child.data == "type_signature":
            result_shape = _mlir_extract_result_shape(child)

    attrs.update(_mlir_extract_dict_attrs(node))
    return _OpBody(opcode, tuple(operand_names), result_shape, attrs)


def _mlir_parse_quoted_op(node: Tree[Token]) -> _OpBody:
    """Parse a ``quoted_op`` node.

    Unlike ``generic_op``, the opcode lives in a bare ``ESCAPED_STRING`` token
    (not wrapped in an ``op_name`` subtree), so we scan tokens separately.
    """
    operand_names: list[str] = []
    result_shape = _UNKNOWN_SHAPE

    opcode = next(
        (
            str(child).strip('"')
            for child in node.children
            if isinstance(child, Token) and child.type == "ESCAPED_STRING"
        ),
        "",
    )
    for child in child_trees(node):
        if child.data == "ssa_value_list":
            operand_names.extend(_mlir_ssa_name(sv) for sv in child.find_data("ssa_value"))
        elif child.data == "type_signature":
            result_shape = _mlir_extract_result_shape(child)

    attrs = _mlir_extract_dict_attrs(node)
    return _OpBody(opcode, tuple(operand_names), result_shape, attrs)


_OP_PARSERS: dict[str, Callable[[Tree[Token]], _OpBody]] = {
    "generic_op": _mlir_parse_generic_op,
    "quoted_op": _mlir_parse_quoted_op,
}


def _mlir_extract_op_body(op_node: Tree[Token]) -> _OpBody | None:
    """Extract parsed op body from an ``operation`` node, or None if unparsable."""
    # Use direct children only -- find_data is recursive and would pick up
    # op_body nodes from nested regions (e.g. sort's comparator block).
    body = next(
        (c for c in op_node.children if isinstance(c, Tree) and c.data == "op_body"),
        None,
    )
    if body is None:
        return None
    for child in child_trees(body):
        parser = _OP_PARSERS.get(child.data)
        if parser is not None:
            return parser(child)
    return None


# ---------------------------------------------------------------------------
# Operation extraction
# ---------------------------------------------------------------------------


def _mlir_build_operation(
    op_node: Tree[Token],
    source_locations: dict[str, tuple[str, int]],
) -> HloInstr | None:
    """Build an HloInstr from an ``operation`` node, or None if skipped."""
    op_body = _mlir_extract_op_body(op_node)
    if op_body is None:
        return None

    opcode = op_body.opcode
    # Strip dialect prefix (e.g. "stablehlo.add" -> "add").
    raw_opcode = opcode
    if "." in opcode:
        opcode = opcode.rsplit(".", 1)[1]

    # Skip return / terminator ops.
    if raw_opcode in _MLIR_SKIP_OPCODES or opcode == "return":
        return None

    result_names = _mlir_extract_result_names(op_node)
    iname = result_names[0] if result_names else ""

    kwargs = InstructionKwargs(
        name=iname,
        opcode=opcode,
        shape=op_body.shape,
        is_root=False,
        operand_names=op_body.operand_names,
        attrs=op_body.attrs,
        sharding=None,
    )

    if iname and iname in source_locations:
        sf, sl = source_locations[iname]
        kwargs["source_file"] = sf
        kwargs["source_line"] = sl

    return build_instruction(kwargs)


def _mlir_collect_instructions(
    func_node: Tree[Token],
    func_args_node: Tree[Token] | None,
    source_locations: dict[str, tuple[str, int]],
) -> list[HloInstr]:
    """Collect all instructions from func args and blocks."""
    instructions: list[HloInstr] = []

    if func_args_node is not None:
        instructions.extend(
            _mlir_build_parameter(fa, idx) for idx, fa in enumerate(func_args_node.find_data("func_arg"))
        )
    for block in func_node.find_data("block"):
        for child in block.children:
            if isinstance(child, Tree) and child.data == "operation":
                instr = _mlir_build_operation(child, source_locations)
                if instr is not None:
                    instructions.append(instr)

    return instructions


# ---------------------------------------------------------------------------
# Computation (func_def) extraction
# ---------------------------------------------------------------------------


def _mlir_build_computation(
    func_node: Tree[Token],
    source_locations: dict[str, tuple[str, int]],
) -> HloComp:
    """Build an HloComp from a ``func_def`` node."""
    header = _mlir_extract_func_header(func_node)
    instructions = _mlir_collect_instructions(func_node, header.func_args, source_locations)

    parameters = tuple(i for i in instructions if i.opcode == Opcode.PARAMETER)
    # The last non-return instruction is the root: MLIR terminators (return,
    # stablehlo.return) are skipped by _MLIR_SKIP_OPCODES, so the final
    # remaining instruction is the value-producing op — analogous to HLO ROOT.
    root = instructions[-1] if instructions else None

    return HloComp(
        name=header.name,
        is_entry=False,
        parameters=parameters,
        root=root,
        instructions=tuple(instructions),
    )


def _mlir_element_type_str(et_node: Tree[Token]) -> str:
    """Extract dtype string from ``mlir_element_type`` node."""
    parts = [str(child) for child in et_node.children if isinstance(child, Token)]
    if len(parts) == 1:
        return parts[0]
    return f"complex<{parts[-1]}>" if parts else "unknown"


def _mlir_build_scalar_shape(node: Tree[Token]) -> HloShape:
    """Build HloShape from ``mlir_scalar_type`` (bare scalar like f32)."""
    et = next(node.find_data("mlir_element_type"), None)
    if et is not None:
        return HloShape(dtype=_mlir_element_type_str(et), dims=())
    return _UNKNOWN_SHAPE


def _mlir_build_tensor_shape(node: Tree[Token]) -> HloShape:
    """Build HloShape from ``tensor_type`` (``tensor<...>``)."""
    ts = next(node.find_data("tensor_shape"), None)
    if ts is None:
        return _UNKNOWN_SHAPE

    dtype = "unknown"
    dims: tuple[Dim, ...] = ()

    for child in child_trees(ts):
        if child.data == "tensor_dims":
            dims = tuple(int(str(d.children[0])) if d.children else "?" for d in child.find_data("tensor_dim"))
        elif child.data == "mlir_element_type":
            dtype = _mlir_element_type_str(child)

    return HloShape(dtype=dtype, dims=dims)


def _mlir_build_tuple_shape(node: Tree[Token]) -> HloShape:
    """Build HloShape from ``tuple_type`` (``tuple<...>``)."""
    type_list = next(node.find_data("mlir_type_list"), None)
    if type_list is None:
        return HloShape(dtype="tuple", dims=(), elements=())
    elements = tuple(
        _mlir_build_shape(child)
        for child in type_list.children
        if isinstance(child, Tree) and child.data in _MLIR_TYPE_NODES
    )
    return HloShape(dtype="tuple", dims=(), elements=elements)


def _mlir_constant_shape(dtype: str) -> Callable[[Tree[Token]], HloShape]:
    """Return a builder that always produces a fixed shape with the given dtype."""
    shape = HloShape(dtype=dtype, dims=())
    return lambda _: shape


# Dispatch table for _mlir_build_shape.
# Must be defined after all builder functions.
_MLIR_SHAPE_BUILDERS: dict[str, Callable[[Tree[Token]], HloShape]] = {
    "tensor_type": _mlir_build_tensor_shape,
    "tuple_type": _mlir_build_tuple_shape,
    "token_type": _mlir_constant_shape("token"),
    "mlir_scalar_type": _mlir_build_scalar_shape,
    "index_type": _mlir_constant_shape("index"),
    "none_type": _mlir_constant_shape("none"),
    "function_type": _mlir_function_type_result,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def mlir_tree_to_module(
    tree: Tree[Token],
    *,
    source_locations: dict[str, tuple[str, int]] | None = None,
) -> HloMod:
    """Convert a Lark parse tree (from MLIR grammar) into an HloMod."""
    if source_locations is None:
        source_locations = {}

    root = tree.children[0] if tree.data == "start" else tree
    if not isinstance(root, Tree):
        msg = f"Expected Tree node, got {type(root).__name__}"
        raise TypeError(msg)
    if root.data != "mlir_module":
        msg = f"Expected mlir_module node, got {root.data!r}"
        raise ValueError(msg)

    name = ""
    attrs: dict[str, str] = {}
    computations: list[HloComp] = []

    for child in child_trees(root):
        if child.data == "module_name":
            name = str(child.children[0]).lstrip("@")
        elif child.data == "module_attrs":
            attrs = _mlir_extract_module_attrs(child)
        elif child.data == "func_def":
            computations.append(_mlir_build_computation(child, source_locations))

    computations = _mlir_set_entry(computations)

    return HloMod(name=name, computations=tuple(computations), attrs=attrs)
