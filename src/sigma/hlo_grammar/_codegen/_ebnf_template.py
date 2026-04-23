"""EBNF template for HLO grammar (Lark) -- static scaffold + generated rules."""

from __future__ import annotations

from sigma.hlo_grammar.__version__ import __version__


def render_ebnf(
    primitives: list[str],
    opcodes: list[str],
    commit_sha: str,
    repo_url: str = "https://github.com/openxla/xla",
) -> str:
    """Render the complete EBNF grammar string in lark syntax."""
    # Build regex terminal for PRIMITIVE_TYPE so the dtype value is preserved in the tree
    primitive_regex = "|".join(sorted(primitives, key=len, reverse=True))
    opcode_regex = "|".join(sorted(opcodes, key=len, reverse=True))

    # NOTE: In f-strings, {{ produces literal { and }} produces literal }
    # In lark grammar, literal braces in the language being parsed must be
    # quoted as "{" and "}" in string literals.
    return f"""\
// Canonical HLO EBNF Grammar
// Auto-generated -- DO NOT EDIT
// Repository: {repo_url}
// Commit:     {commit_sha}
// hlo-grammar: {__version__}
// Primitives: {len(primitives)}
// Opcodes:    {len(opcodes)}

// ============================================================
// Top-level structure
// ============================================================

start: module

module: "HloModule" module_name module_attr_list? computation+

module_name: symbol

module_attr_list: "," module_attr ("," module_attr)*

module_attr: ATTR_KEY "=" attr_value

computation: computation_header "{{" instruction+ "}}"

// Allow: ENTRY %main {...}
// Allow: %add_F32 (lhs: ...) -> f32 {...}
computation_header: ENTRY_KW? computation_name param_list? ("->" shape)? computation_attr_list?

computation_name: symbol

computation_attr_list: "," computation_attr ("," computation_attr)*
computation_attr: ATTR_KEY "=" attr_value

param_list: "(" (param ("," param)*)? ")"

// Allow param names like: lhs, rhs, p0, %p0
param: param_name ":" shape
param_name: symbol

instruction: ROOT_KW? symbol "=" shape opcode operands attr_list?

// ============================================================
// Generated: primitive types (from xla_data.proto PrimitiveType)
// ============================================================

primitive: PRIMITIVE_TYPE

// ============================================================
// Generated: opcodes (from hlo_opcode.h HLO_OPCODE_LIST)
// ============================================================

opcode: OPCODE

// ============================================================
// Static scaffold: shapes, layouts, operands, attributes
// ============================================================

?shape: tuple_shape
        | array_shape
        | token_shape

token_shape: "token" "[" "]"

array_shape: primitive dims layout_clause?

tuple_shape: "(" (shape ("," shape)*)? ")" layout_clause?

dims: "[" (dim ("," dim)*)? "]"

dim: SIGNED_INT | "?"

// --- Layout clause ---

layout_clause: "{{" minor_to_major (":" layout_attrs)? "}}"

minor_to_major: SIGNED_INT ("," SIGNED_INT)*

layout_attrs: layout_attr+

layout_attr: tiling
            | memory_space
            | generic_layout_prop

tiling: "T" tiling_group+

tiling_group: "(" SIGNED_INT ("," SIGNED_INT)* ")"

memory_space: "S" "(" SIGNED_INT ")"

generic_layout_prop: LAYOUT_LETTER "(" SIGNED_INT ("," SIGNED_INT)* ")"

// --- Operands ---

operands: "(" (operand ("," operand)*)? ")"

// Tightened to reduce ambiguity:
//  - HLO_FLOAT never matches pure ints
operand: shape symbol
        | symbol
        | SIGNED_INT
        | HLO_FLOAT
        | HEX_LITERAL
        | BOOL
        | literal_array
        | complex_literal

literal_array: "{{" (literal_element ("," literal_element)*)? "}}"

literal_element: SIGNED_INT
                | HLO_FLOAT
                | HEX_LITERAL
                | BOOL
                | literal_array
                | complex_literal
                | ELIDED_LITERAL

complex_literal: "(" complex_part "," complex_part ")"

complex_part: SIGNED_INT | HLO_FLOAT

// --- Attributes ---

attr_list: "," attr ("," attr)*

attr: ATTR_KEY "=" attr_value

// Tightened:
//  - symbol handles %names and bare identifiers
//  - HLO_FLOAT avoids SIGNED_INT overlap
?attr_value: symbol
            | SIGNED_INT
            | HLO_FLOAT
            | ESCAPED_STRING
            | shape
            | BOOL
            | window_body
            | attr_braces
            | attr_brackets
            | DIM_LABELS
            | embedded_computation
            | SLICE_RANGE
            | PAD_SPEC
            | DIMXDIM

attr_braces: "{{" (attr_inner (","? attr_inner)*)? "}}"

attr_brackets: "[" (attr_inner ("," attr_inner)*)? "]"

?attr_inner: attr_value | attr

// --- Embedded / nested computation (non-canonical but seen in some tooling) ---

embedded_computation: embedded_computation_header "{{" instruction+ "}}"
embedded_computation_header: ENTRY_KW? computation_name param_list? ("->" shape)? computation_attr_list?

// --- Convolution window ---

window_body.2: "{{" window_field+ "}}"

window_field: IDENT "=" window_value

?window_value: PAD_SPEC | DIMXDIM | SIGNED_INT

// --- Symbols used throughout ---

// Keep all three; priorities below ensure %foo becomes NAME, and bare words
// become BARE_NAME (or IDENT where referenced explicitly).
symbol: NAME | BARE_NAME | IDENT

// ============================================================
// Terminals
// ============================================================

BOOL: "true" | "false"
ELIDED_LITERAL: "..."
ROOT_KW: "ROOT"
ENTRY_KW: "ENTRY"

// Generated terminals — named so dtype/opcode values are preserved in the parse tree
PRIMITIVE_TYPE: /{primitive_regex}/
OPCODE: /{opcode_regex}/

// %foo, %foo.1, %foo/bar-baz, etc.
NAME.3: /%[A-Za-z_][A-Za-z0-9_\\.\\-\\/\\$]*(\\.[0-9]+)?/

// More permissive "word" token used for module/computation names and many attrs.
BARE_NAME.2: /[A-Za-z_][A-Za-z0-9_\\.\\-\\/\\$]*/

// Still useful for a few structured fields (e.g. window_field keys).
IDENT.1: /[A-Za-z_][A-Za-z0-9_.]*/
ATTR_KEY: /[a-z_][a-z0-9_-]*/
LAYOUT_LETTER: /[A-Z]/
DIM_LABELS: /[a-z0-9?]+_[a-z0-9?]+->[a-z0-9?]+/
DIMXDIM.2: /[0-9]+x[0-9]+([x][0-9]+)*/
PAD_SPEC.2: /[0-9]+_[0-9]+(_[0-9]+)?(x[0-9]+_[0-9]+(_[0-9]+)?)*/
SLICE_RANGE: /[0-9]+:[0-9]+(:[0-9]+)?/

// Float that does NOT match pure integers:
//  - requires a decimal point OR an exponent
//  - also matches special values: inf, -inf, nan, -nan
// Hex literal for encoded float bit-patterns (e.g., NaN: 0x7FC00000)
HEX_LITERAL: /0x[0-9A-Fa-f]+/

HLO_FLOAT: /[+-]?(?:inf|nan|(?:[0-9]*\\.[0-9]+|[0-9]+\\.[0-9]*)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)/

%import common.SIGNED_INT
%import common.ESCAPED_STRING
%import common.WS
%ignore WS
"""
