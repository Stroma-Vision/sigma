"""EBNF template for StableHLO/MLIR grammar (Lark) -- static scaffold + generated ops."""

from __future__ import annotations

from sigma.hlo_grammar.__version__ import __version__


def render_mlir_ebnf(
    stablehlo_ops: list[str],
    commit_sha: str,
    repo_url: str = "https://github.com/openxla/stablehlo",
) -> str:
    """Render the MLIR EBNF grammar string in lark syntax."""
    # Build regex for stablehlo ops (longest first for correct matching)
    op_regex = "|".join(sorted(stablehlo_ops, key=len, reverse=True))

    return f"""\
// StableHLO/MLIR EBNF Grammar
// Auto-generated -- DO NOT EDIT
// Repository: {repo_url}
// Commit:     {commit_sha}
// hlo-grammar: {__version__}
// StableHLO ops: {len(stablehlo_ops)}

// ============================================================
// Top-level structure
// ============================================================

start: mlir_module

mlir_module: "module" module_name? module_attrs? "{{" func_def* "}}"

module_name: AT_SYMBOL

module_attrs: "attributes" mlir_attr_dict

// ============================================================
// Function definitions
// ============================================================

func_def: "func.func" func_visibility? func_name "(" func_args? ")" func_result_types? mlir_attr_dict? "{{" block+ "}}"

func_visibility: "public" | "private"

func_name: AT_SYMBOL

func_args: func_arg ("," func_arg)*

func_arg: ssa_value ":" mlir_type mlir_attr_dict?

func_result_types: "->" func_result_type_list

func_result_type_list: "(" func_result_type ("," func_result_type)* ")"
                     | mlir_type

func_result_type: mlir_type mlir_attr_dict?

// ============================================================
// Blocks and operations
// ============================================================

block: block_label? statement*

block_label: BLOCK_LABEL "(" block_arg_list? ")" ":"

block_arg_list: block_arg ("," block_arg)*

block_arg: ssa_value ":" mlir_type

?statement: operation | return_op | stablehlo_return_op | func_return_op | scf_yield_op | scf_condition_op

return_op: "return" ssa_value_list? ":" mlir_type_list

stablehlo_return_op: "stablehlo.return" ssa_value_list? ":" mlir_type_list

func_return_op: "func.return" ssa_value_list? ":" mlir_type_list

scf_yield_op: SCF_YIELD ssa_value_list? ":" mlir_type_list

scf_condition_op: SCF_CONDITION "(" ssa_value ")" ssa_value_list? ":" mlir_type_list

SCF_YIELD.5: "scf.yield"
SCF_CONDITION.5: "scf.condition"

// ============================================================
// Operations
// ============================================================

// Covers: %0 = stablehlo.add %a, %b : tensor<...>
// Also:   %0:4 = stablehlo.while(...) : ... cond {{ ... }} do {{ ... }}
// Also:   "stablehlo.case"(%x) ({{ ... }}, {{ ... }}) : ...
// Also:   %0 = func.call @name(...) : ...

operation: op_result_list "=" op_body
         | op_body

op_result_list: ssa_value (":" UNSIGNED_INT)?
              | ssa_value ("," ssa_value)+

op_body: generic_op
       | quoted_op

// Generic op: dialect.opname operands, attrs : type_sig regions?
// The colon + type_signature is optional for ops like scf.for that use -> inline.
generic_op: op_name op_operand_section? ":" type_signature region*
          | op_name op_operand_section? region+

// Quoted op: "dialect.opname"(operands) <{{attrs}}> (regions) attrs? : type_sig
quoted_op: ESCAPED_STRING "(" ssa_value_list? ")" angle_attr_dict? region_list? mlir_attr_dict? ":" type_signature

angle_attr_dict: "<" "{{" (mlir_attr ("," mlir_attr)*)? "}}" ">"

op_name: STABLEHLO_OP | FUNC_OP | GENERIC_DIALECT_OP

// ============================================================
// Op operand section (very permissive)
// ============================================================

// StableHLO ops have diverse operand syntax:
//   stablehlo.add %a, %b
//   stablehlo.constant dense<0.0>
//   stablehlo.reduce(%a init: %b) applies stablehlo.add across dimensions = [0]
//   stablehlo.while(%iterArg = %a)
//   stablehlo.dot_general %a, %b, contracting_dims = [1] x [0], precision = [...]
//   stablehlo.convolution(%a, %b) dim_numbers = [...], window = {{...}} {{...}}
//   stablehlo.compare LT, %a, %b, FLOAT
//   stablehlo.broadcast_in_dim %a, dims = []

op_operand_section: op_operand_item (","? op_operand_item)*

?op_operand_item: ssa_value "=" ssa_value
                | ssa_value
                | dense_literal
                | mlir_attr_dict
                | region
                | reduce_applies_clause
                | op_keyword_arg
                | paren_operand_group
                | COMPARISON_DIR
                | COMPARISON_TYPE
                | slice_bracket
                | mlir_array_attr
                | op_name
                | AT_SYMBOL
                | bare_scalar_literal
                | operand_arrow_type
                | OP_KEYWORD
                | "x"

bare_scalar_literal: MLIR_FLOAT | SIGNED_INT | UNSIGNED_INT | BOOL

// Inline arrow type in operand section: -> (tensor<4xf32>) for scf.for
operand_arrow_type: "->" mlir_type_or_tuple

// Slice bracket notation: [start:end, start:end:step, ...]
slice_bracket: "[" slice_range ("," slice_range)* "]"
slice_range: UNSIGNED_INT ":" UNSIGNED_INT (":" UNSIGNED_INT)?

// stablehlo.reduce special syntax: applies stablehlo.add across
reduce_applies_clause: "applies" op_name "across"

// Parenthesized operand group: reduce(%arg init: %cst), convolution(%a, %b), while(%iterArg = %a)
paren_operand_group: "(" paren_operand_item (","? paren_operand_item)* ")"
                   | "(" ")"

?paren_operand_item: ssa_value "=" ssa_value
                   | ssa_value
                   | OP_KEYWORD ":" ssa_value
                   | OP_KEYWORD "=" ssa_value
                   | OP_KEYWORD "=" UNSIGNED_INT
                   | OP_KEYWORD "=" MLIR_FLOAT
                   | OP_KEYWORD "=" BOOL
                   | OP_KEYWORD

op_keyword_arg: OP_KEYWORD "=" op_keyword_value

?op_keyword_value: mlir_attr_value
                 | dim_numbers_value
                 | mlir_attr_value "x" mlir_attr_value
                 | BARE_IDENT

// dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f]
dim_numbers_value: mlir_array_attr "x" mlir_array_attr "->" mlir_array_attr

// ============================================================
// Regions (for control flow: while cond/do, case branches, etc.)
// ============================================================

region: REGION_LABEL? "{{" block+ "}}"

REGION_LABEL: "cond" | "do" | "applies"

region_list: "(" region ("," region)* ")"

// ============================================================
// Types
// ============================================================

?mlir_type: tensor_type
          | tuple_type
          | token_type
          | function_type
          | index_type
          | none_type
          | mlir_scalar_type

tensor_type: "tensor" "<" tensor_shape ">"

tensor_shape: tensor_dims mlir_element_type
            | mlir_element_type

tensor_dims: (tensor_dim "x")+

tensor_dim: UNSIGNED_INT | "?"

tuple_type: "tuple" "<" mlir_type_list ">"

token_type: "!stablehlo.token"

function_type: "(" mlir_type_list? ")" "->" mlir_type_or_tuple

?mlir_type_or_tuple: mlir_type
                   | "(" mlir_type_list ")"

index_type: "index"

none_type: "none"

mlir_scalar_type: mlir_element_type

mlir_type_list: mlir_type ("," mlir_type)*

// ============================================================
// Type signature on operations
// ============================================================

// Matches: tensor<4xf32>
//      or: (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
//      or: (tensor<f32>) -> tensor<i32>

type_signature: function_type
              | bare_arrow_type
              | mlir_type_list

// Bare arrow type: tensor<...> -> output (no parens around input)
bare_arrow_type: mlir_type "->" mlir_type_or_tuple

// ============================================================
// Dense literals
// ============================================================

dense_literal: "dense" "<" dense_value? ">"

?dense_value: dense_scalar
            | dense_array
            | dense_splat

dense_scalar: MLIR_FLOAT | SIGNED_INT | BOOL

dense_array: "[" (dense_inner ("," dense_inner)*)? "]"

?dense_inner: dense_scalar | dense_array | complex_literal

complex_literal: "(" dense_scalar "," dense_scalar ")"

dense_splat: dense_scalar

// ============================================================
// Attribute dicts and values
// ============================================================

mlir_attr_dict: "{{" (mlir_attr ("," mlir_attr)*)? "}}"

mlir_attr: mlir_attr_key "=" mlir_attr_value

mlir_attr_key: BARE_ATTR_KEY | ESCAPED_STRING

?mlir_attr_value: SIGNED_INT (":" mlir_type)?
               | MLIR_FLOAT (":" mlir_type)?
               | BOOL
               | ESCAPED_STRING
               | mlir_type
               | dense_literal (":" mlir_type)?
               | mlir_attr_dict
               | attr_alias
               | typed_array_attr
               | mlir_array_attr
               | unit_attr

typed_array_attr: "array" "<" MLIR_SCALAR_TYPE ":" typed_array_values ">"

typed_array_values: typed_array_value ("," typed_array_value)*

?typed_array_value: SIGNED_INT | BOOL | MLIR_FLOAT

mlir_array_attr: "[" (mlir_array_item ("," mlir_array_item)*)? "]"

?mlir_array_item: mlir_attr_value | BARE_IDENT

BARE_IDENT: /[A-Za-z_][A-Za-z0-9_]*/

attr_alias: ATTR_ALIAS

unit_attr: // empty (for key = without value, handled by optional value)

// ============================================================
// SSA values
// ============================================================

ssa_value: SSA_NAME ("#" UNSIGNED_INT)?

ssa_value_list: ssa_value ("," ssa_value)*

// ============================================================
// Generated: StableHLO op names
// ============================================================

STABLEHLO_OP.3: /stablehlo\\.({op_regex})/

// ============================================================
// Terminals
// ============================================================

FUNC_OP.4: "func.call" | "func.return" | "call"

GENERIC_DIALECT_OP.3: /[a-z_][a-z0-9_]*\\.[a-z_][a-z0-9_]*/

SSA_NAME: /%[A-Za-z_][A-Za-z0-9_$.]*/
        | /%[0-9]+/
        | /%(arg|iterArg|cst|c)[A-Za-z0-9_$.]*/

AT_SYMBOL: /@[A-Za-z_][A-Za-z0-9_$.]*/

BLOCK_LABEL: /\\^[A-Za-z_][A-Za-z0-9_]*/

BARE_ATTR_KEY: /[a-z_][a-z0-9_.]+/

OP_KEYWORD.2: /[a-z_][a-z0-9_]*/

ATTR_ALIAS: /#[a-z_][a-z0-9_.]*<(?:->|[^>{{}}]|\\{{[^}}]*\\}})*>/

COMPARISON_DIR.3: "EQ" | "NE" | "GE" | "GT" | "LE" | "LT"
COMPARISON_TYPE.3: "FLOAT" | "TOTALORDER" | "SIGNED" | "UNSIGNED" | "NOTYPE"

mlir_element_type: MLIR_SCALAR_TYPE
                 | "complex" "<" MLIR_SCALAR_TYPE ">"

MLIR_SCALAR_TYPE: "f32" | "f64" | "f16" | "bf16"
                | "f8E5M2" | "f8E4M3FN" | "f8E4M3FNUZ" | "f8E5M2FNUZ" | "f8E4M3B11FNUZ" | "f8E3M4" | "f8E4M3" | "f8E8M0FNU" | "f4E2M1FN"
                | "i1" | "i2" | "i4" | "i8" | "i16" | "i32" | "i64"
                | "ui1" | "ui2" | "ui4" | "ui8" | "ui16" | "ui32" | "ui64"
                | "index"

BOOL: "true" | "false"

UNSIGNED_INT: /[0-9]+/

MLIR_FLOAT: /[+-]?(?:inf|nan|[0-9]*\\.[0-9]+(?:[eE][+-]?[0-9]+)?|[0-9]+\\.[0-9]*(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)/
          | /0x[0-9A-Fa-f]+/

%import common.SIGNED_INT
%import common.ESCAPED_STRING
%import common.WS
%import common.SH_COMMENT

%ignore WS
%ignore SH_COMMENT
"""
