"""Optimization suggestion engine for ``jax-perf focus``.

Translates mechanical facts (opcode, shape, dtype, roofline classification,
arithmetic intensity, repetition count) into concrete, ranked suggestions.

Uses typed HloInstr objects and RooflinePoint instances for type-safe pattern
matching — no dict-based data extraction.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from sigma.hlo_analysis.perf import HardwareSpec, RooflinePoint
from sigma.hlo_grammar import (
    BitcastInstr,
    ConvertInstr,
    ConvolutionInstr,
    DataMovementInstr,
    DotInstr,
    ElementwiseBinaryInstr,
    ElementwiseTernaryInstr,
    ElementwiseUnaryInstr,
    GatherInstr,
    HloInstr,
    ReduceInstr,
    ReduceWindowInstr,
    ScatterInstr,
    TransposeInstr,
)
from sigma.jax_perf.schema import (
    FocusFact,
    FocusSuggestion,
    RepetitionExplanation,
)

# ---------------------------------------------------------------------------
# Pattern names (stable identifiers for JSON consumers)
# ---------------------------------------------------------------------------

_PAT_DOT_F32_TENSOR_CORE = "dot_f32_on_tensor_core"
_PAT_MEMORY_BOUND_DATA_MOVEMENT = "memory_bound_data_movement"
_PAT_GATHER_LOCALITY = "gather_poor_locality"
_PAT_UNFUSED_ELEMENTWISE = "unfused_elementwise_chain"
_PAT_COMPUTE_LOW_UTIL = "compute_bound_low_utilization"
_PAT_LARGE_REDUCE = "large_reduce"
_PAT_CONV_LAYOUT = "conv_layout_opportunity"
_PAT_STRIDED_ACCESS = "strided_memory_access"
_PAT_LOOP_UNROLL = "loop_unroll_repetition"

_PAT_BITCAST_RESHAPE = "bitcast_reshape_churn"
_PAT_STRIDED_GATHER_SCATTER = "strided_gather_scatter"
_PAT_SMALL_DOT_LARGE_HW = "small_dot_large_hardware"
_PAT_DTYPE_WIDENING_BEFORE_REDUCE = "dtype_widening_before_reduce"
_PAT_TRANSPOSE_BEFORE_DOT = "transpose_before_dot"


# ---------------------------------------------------------------------------
# Threshold constants
# ---------------------------------------------------------------------------

_TENSOR_CORE_HW_KEYWORDS = frozenset({
    "a100",
    "h100",
    "tpu",
})

_LARGE_REDUCE_THRESHOLD = 1_000_000  # elements

_DM_RATIO_THRESHOLD = 0.5
_DM_MIN_COUNT = 2
_UNFUSED_EW_THRESHOLD = 3
_SMALL_OUTPUT_THRESHOLD = 4096
_TFLOP_THRESHOLD = 1e12  # 1 TFLOP/s
_MIN_BITCASTS = 2
_BITCAST_SHAPE_COUNT = 2
_BITCAST_MIN_TOTAL = 3
_MIN_OPERANDS_FOR_IDX = 2

_NARROW_DTYPES = frozenset({"bf16", "f16", "s8", "u8", "s16", "u16"})
_WIDE_DTYPES = frozenset({"f32", "f64", "s32", "s64", "u32", "u64"})


# ---------------------------------------------------------------------------
# Individual pattern checkers
# ---------------------------------------------------------------------------


def _check_dot_f32_tensor_core(
    instructions: Sequence[HloInstr],
    hw_spec: HardwareSpec | None,
) -> FocusSuggestion | None:
    """Dot with f32 on tensor-core hardware -> suggest bf16."""
    if hw_spec is None:
        return None

    hw_lower = hw_spec.name.lower()
    if all(kw not in hw_lower for kw in _TENSOR_CORE_HW_KEYWORDS):
        return None

    return next(
        (
            FocusSuggestion(
                priority=1,
                pattern=_PAT_DOT_F32_TENSOR_CORE,
                message=(
                    "dot operations use f32 on tensor-core hardware -- "
                    "switching to bfloat16 would roughly double throughput "
                    "(use jnp.bfloat16 or jax.default_matmul_precision)"
                ),
            )
            for inst in instructions
            if isinstance(inst, DotInstr) and inst.shape.dtype == "f32"
        ),
        None,
    )


def _check_memory_bound_data_movement(
    instructions: Sequence[HloInstr],
    aggregate_bound: str | None,
) -> FocusSuggestion | None:
    """MEMORY-bound line dominated by data movement ops."""
    if aggregate_bound not in {"memory", "mixed"}:
        return None

    if not instructions:
        return None

    dm_count = sum(isinstance(i, DataMovementInstr) for i in instructions)
    ratio = dm_count / len(instructions)
    if ratio >= _DM_RATIO_THRESHOLD and dm_count >= _DM_MIN_COUNT:
        return FocusSuggestion(
            priority=2,
            pattern=_PAT_MEMORY_BOUND_DATA_MOVEMENT,
            message=(
                "memory-bound with mostly data movement ops "
                f"({dm_count}/{len(instructions)} are broadcast/copy/transpose) -- "
                "restructure data layout or fuse upstream to eliminate movement overhead"
            ),
        )
    return None


def _check_gather_locality(
    instructions: Sequence[HloInstr],
) -> FocusSuggestion | None:
    """Gather with non-contiguous access patterns."""
    return next(
        (
            FocusSuggestion(
                priority=3,
                pattern=_PAT_GATHER_LOCALITY,
                message=(
                    "gather op has potentially poor memory locality -- "
                    "consider sorting indices or restructuring to use "
                    "contiguous slices instead of scattered access"
                ),
            )
            for inst in instructions
            if isinstance(inst, GatherInstr) and inst.shape.num_elements > 0
        ),
        None,
    )


def _check_unfused_elementwise(
    instructions: Sequence[HloInstr],
    inside_fusion: bool,
) -> FocusSuggestion | None:
    """Consecutive elementwise ops not inside a fusion."""
    if inside_fusion:
        return None

    ew_count = sum(
        isinstance(
            i,
            (
                ElementwiseUnaryInstr,
                ElementwiseBinaryInstr,
                ElementwiseTernaryInstr,
            ),
        )
        for i in instructions
    )
    if ew_count >= _UNFUSED_EW_THRESHOLD:
        return FocusSuggestion(
            priority=3,
            pattern=_PAT_UNFUSED_ELEMENTWISE,
            message=(
                f"{ew_count} elementwise ops on this line are not fused -- "
                "check if a jax.jit boundary, control flow, or custom_call "
                "is preventing XLA from fusing them"
            ),
        )
    return None


def _check_compute_low_utilization(
    instructions: Sequence[HloInstr],
    aggregate_bound: str | None,
    hw_spec: HardwareSpec | None,
) -> FocusSuggestion | None:
    """COMPUTE-bound but shapes look small for GPU utilization."""
    if aggregate_bound != "compute":
        return None
    if hw_spec is None:
        return None

    hw_lower = hw_spec.name.lower()
    is_gpu = any(kw in hw_lower for kw in ("a100", "h100"))
    if not is_gpu:
        return None

    for inst in instructions:
        if isinstance(inst, (DotInstr, ConvolutionInstr)):
            total_elements = inst.shape.num_elements
            if 0 < total_elements < _SMALL_OUTPUT_THRESHOLD:
                return FocusSuggestion(
                    priority=4,
                    pattern=_PAT_COMPUTE_LOW_UTIL,
                    message=(
                        f"compute-bound but output shape is small ({total_elements} elements) "
                        "for GPU -- consider batching multiple calls or padding "
                        "dimensions to improve GPU utilization"
                    ),
                )
    return None


def _check_large_reduce(
    instructions: Sequence[HloInstr],
    read_bytes_map: dict[str, int],
) -> FocusSuggestion | None:
    """Large reduce over many elements."""
    for inst in instructions:
        if isinstance(inst, (ReduceInstr, ReduceWindowInstr)):
            read_bytes = read_bytes_map.get(inst.name, 0)
            if read_bytes > _LARGE_REDUCE_THRESHOLD * 4:  # 4 bytes per f32
                return FocusSuggestion(
                    priority=4,
                    pattern=_PAT_LARGE_REDUCE,
                    message=(
                        "large reduction reading "
                        f"{read_bytes / (1 << 20):.1f}MB -- "
                        "consider chunked reduction or tree reduction pattern "
                        "if numerical stability allows"
                    ),
                )
    return None


def _check_conv_layout(
    instructions: Sequence[HloInstr],
) -> FocusSuggestion | None:
    """Convolution with unusual strides or window."""
    return next(
        (
            FocusSuggestion(
                priority=5,
                pattern=_PAT_CONV_LAYOUT,
                message=(
                    "convolution detected -- verify data layout matches hardware "
                    "preferred format (NHWC for GPU, channels-last) and check if "
                    "stride/dilation can be reduced"
                ),
            )
            for inst in instructions
            if isinstance(inst, ConvolutionInstr)
        ),
        None,
    )


_STRIDED_FACT_KINDS = frozenset({
    "contraction_on_major_axis",
    "strided_reduction",
    "non_contiguous_gather",
    "non_contiguous_spatial",
    "layout_conversion_copy",
})


def _check_loop_unroll_repetition(
    repetition_explanations: Sequence[RepetitionExplanation],
) -> FocusSuggestion | None:
    """Repeated ops from loop unrolling -> suggest scan/vmap."""
    return next(
        (
            FocusSuggestion(
                priority=3,
                pattern=_PAT_LOOP_UNROLL,
                message=(
                    f"{expl.count} repeated {expl.pattern} from loop unrolling -- "
                    "consider `jax.lax.scan` or `jax.vmap` to avoid "
                    "unrolling overhead and reduce compiled program size"
                ),
            )
            for expl in repetition_explanations
            if expl.likely_cause == "loop_unroll"
        ),
        None,
    )


def _check_strided_access(
    facts: Sequence[FocusFact],
) -> FocusSuggestion | None:
    """Memory-bound op with strided access pattern (layout-derived)."""
    strided_facts = [f for f in facts if f.kind in _STRIDED_FACT_KINDS]
    if not strided_facts:
        return None

    kinds = {f.kind for f in strided_facts}
    parts: list[str] = []
    if "contraction_on_major_axis" in kinds:
        parts.append("dot contraction along strided axis")
    if "strided_reduction" in kinds:
        parts.append("reduction along strided axis")
    if "non_contiguous_gather" in kinds:
        parts.append("gather with non-contiguous access")
    if "non_contiguous_spatial" in kinds:
        parts.append("convolution with non-contiguous spatial dims")
    if "layout_conversion_copy" in kinds:
        parts.append("explicit layout conversion copy")

    detail = "; ".join(parts)
    return FocusSuggestion(
        priority=2,
        pattern=_PAT_STRIDED_ACCESS,
        message=(
            f"strided memory access detected ({detail}) -- "
            "consider transposing input to align contraction/reduction "
            "dimension with contiguous memory layout"
        ),
    )


# ---------------------------------------------------------------------------


def _check_bitcast_reshape(
    instructions: Sequence[HloInstr],
) -> FocusSuggestion | None:
    """Multiple bitcasts alternating between shape pairs -> layout churn."""
    bitcasts = [i for i in instructions if isinstance(i, BitcastInstr)]
    if len(bitcasts) < _MIN_BITCASTS:
        return None

    # Collect (input_dims_from_context, output_dims) pairs by looking at output shapes
    # Since we don't have operand shapes directly, group bitcast output shapes
    shape_set: dict[tuple[int, ...], int] = {}
    for bc in bitcasts:
        dims = tuple(d for d in bc.shape.dims if isinstance(d, int))
        shape_set[dims] = shape_set.get(dims, 0) + 1

    # If there are exactly 2 distinct shapes and total >= 3, it's alternating
    if len(shape_set) == _BITCAST_SHAPE_COUNT:
        shapes = list(shape_set.keys())
        total = sum(shape_set.values())
        if total >= _BITCAST_MIN_TOTAL:
            shape_a = list(shapes[0])
            shape_b = list(shapes[1])
            return FocusSuggestion(
                priority=3,
                pattern=_PAT_BITCAST_RESHAPE,
                message=(
                    f"{total} bitcasts reshape between {shape_a} and {shape_b} -- "
                    "consider keeping tensors in a consistent shape to avoid layout churn"
                ),
            )
    return None


def _gather_strided_suggestion(
    inst: GatherInstr,
    instruction_map: dict[str, HloInstr],
) -> FocusSuggestion | None:
    """Check a single gather for non-contiguous access."""
    if not inst.operand_names:
        return None
    source = instruction_map.get(inst.operand_names[0])
    if not (inst.start_index_map and source and source.shape.layout):
        return None
    minor = source.shape.layout[-1]
    if minor in inst.start_index_map:
        return None
    source_shape = list(source.shape.dims)
    idx_shape: list[int | str] | None = None
    if len(inst.operand_names) >= _MIN_OPERANDS_FOR_IDX and (idx_inst := instruction_map.get(inst.operand_names[1])):
        idx_shape = list(idx_inst.shape.dims)
    dim_str = ", ".join(str(d) for d in inst.start_index_map)
    plural = len(inst.start_index_map) > 1
    return FocusSuggestion(
        priority=3,
        pattern=_PAT_STRIDED_GATHER_SCATTER,
        message=(
            f"gather from {source_shape} with indices {idx_shape} "
            f"-- dimension{'s' if plural else ''} "
            f"{dim_str} {'are' if plural else 'is'} "
            f"non-contiguous (contiguous dim is {minor})"
        ),
    )


def _scatter_strided_suggestion(
    inst: ScatterInstr,
    instruction_map: dict[str, HloInstr],
) -> FocusSuggestion | None:
    """Check a single scatter for non-contiguous access."""
    if not inst.operand_names:
        return None
    source = instruction_map.get(inst.operand_names[0])
    if not (inst.scatter_dims_to_operand_dims and source and source.shape.layout):
        return None
    minor = source.shape.layout[-1]
    if minor in inst.scatter_dims_to_operand_dims:
        return None
    source_shape = list(source.shape.dims)
    dim_str = ", ".join(str(d) for d in inst.scatter_dims_to_operand_dims)
    plural = len(inst.scatter_dims_to_operand_dims) > 1
    return FocusSuggestion(
        priority=3,
        pattern=_PAT_STRIDED_GATHER_SCATTER,
        message=(
            f"scatter into {source_shape} "
            f"-- dimension{'s' if plural else ''} "
            f"{dim_str} {'are' if plural else 'is'} "
            f"non-contiguous (contiguous dim is {minor})"
        ),
    )


def _check_strided_gather_scatter(
    instructions: Sequence[HloInstr],
    instruction_map: dict[str, HloInstr],
) -> FocusSuggestion | None:
    """Gather/scatter with non-contiguous access, noting specific operands."""
    for inst in instructions:
        if isinstance(inst, GatherInstr):
            if result := _gather_strided_suggestion(inst, instruction_map):
                return result
        elif isinstance(inst, ScatterInstr) and (result := _scatter_strided_suggestion(inst, instruction_map)):
            return result
    return None


def _check_small_dot_large_hw(
    instructions: Sequence[HloInstr],
    hw_spec: HardwareSpec | None,
) -> FocusSuggestion | None:
    """DotInstr with small output on high-FLOP hardware."""
    if hw_spec is None or hw_spec.peak_flops <= _TFLOP_THRESHOLD:
        return None

    for inst in instructions:
        if isinstance(inst, DotInstr):
            num_elements = inst.shape.num_elements
            if 0 < num_elements < _SMALL_OUTPUT_THRESHOLD:
                dims = list(inst.shape.dims)
                return FocusSuggestion(
                    priority=3,
                    pattern=_PAT_SMALL_DOT_LARGE_HW,
                    message=(
                        f"dot output {dims} is only {num_elements} elements -- "
                        "GPU cores will be underutilized. Consider batching multiple "
                        "small matmuls with vmap or padding to a multiple of 128"
                    ),
                )
    return None


def _check_dtype_widening_before_reduce(
    instructions: Sequence[HloInstr],
    instruction_map: dict[str, HloInstr],
) -> FocusSuggestion | None:
    """Convert widening (e.g. bf16->f32) feeding directly into reduce."""
    # Build set of reduce operand names
    reduce_operand_names: set[str] = set()
    for inst in instructions:
        if isinstance(inst, (ReduceInstr, ReduceWindowInstr)):
            reduce_operand_names.update(inst.operand_names)

    # Check for convert instructions that widen and feed into a reduce
    for inst in instructions:
        if isinstance(inst, ConvertInstr) and inst.name in reduce_operand_names and inst.operand_names:
            operand = instruction_map.get(inst.operand_names[0])
            # The convert output dtype is on inst.shape.dtype
            out_dtype = inst.shape.dtype
            if operand and operand.shape.dtype in _NARROW_DTYPES and out_dtype in _WIDE_DTYPES:
                return FocusSuggestion(
                    priority=4,
                    pattern=_PAT_DTYPE_WIDENING_BEFORE_REDUCE,
                    message=(
                        f"explicit widening ({operand.shape.dtype} -> {out_dtype}) before reduce -- "
                        "JAX handles this automatically with "
                        "`jnp.sum(x, dtype=jnp.float32)`, the manual convert may be redundant"
                    ),
                )
    return None


def _check_transpose_before_dot(
    instructions: Sequence[HloInstr],
    instruction_map: dict[str, HloInstr],
) -> FocusSuggestion | None:
    """Transpose or copy immediately precedes a dot operand."""
    for inst in instructions:
        if isinstance(inst, DotInstr):
            for op_name in inst.operand_names:
                operand = instruction_map.get(op_name)
                if isinstance(operand, TransposeInstr):
                    return FocusSuggestion(
                        priority=2,
                        pattern=_PAT_TRANSPOSE_BEFORE_DOT,
                        message=(
                            "transpose feeds into dot -- if this appears consistently, "
                            "consider transposing the weight matrix at initialization "
                            "rather than per-forward-pass"
                        ),
                    )
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_suggestions(
    instructions: Sequence[HloInstr],
    roofline_points: Sequence[RooflinePoint] | None = None,
    hw_spec: HardwareSpec | None = None,
    inside_fusion: bool = False,
    aggregate_bound: str | None = None,
    *,
    read_bytes_map: dict[str, int] | None = None,
    facts: Sequence[FocusFact] | None = None,
    repetition_explanations: Sequence[RepetitionExplanation] | None = None,
    instruction_map: dict[str, HloInstr] | None = None,
) -> list[FocusSuggestion]:
    """Generate ranked optimization suggestions from typed HLO objects.

    Parameters
    ----------
    instructions:
        The typed ``HloInstr`` objects for the target source line.
    roofline_points:
        Optional roofline classification per instruction.
    hw_spec:
        Hardware specification (for hardware-aware patterns).
    inside_fusion:
        Whether the instructions are inside a fusion computation.
    aggregate_bound:
        The aggregate roofline bound for the line ("compute", "memory", "mixed", or None).
    read_bytes_map:
        Mapping from instruction name to read bytes (for reduce size checks).
    facts:
        Typed ``FocusFact`` objects for strided access detection.
    repetition_explanations:
        Typed ``RepetitionExplanation`` objects for loop unroll detection.
    instruction_map:
        Full instruction map for resolving operands (needed by new patterns).

    Returns
    -------
    list[FocusSuggestion]
        Suggestions sorted by priority (lowest number = most important).
    """
    resolved_read_bytes_map = read_bytes_map or {}
    resolved_facts: Sequence[FocusFact] = facts or []
    resolved_rep_expls: Sequence[RepetitionExplanation] = repetition_explanations or []
    resolved_imap = instruction_map or {}

    suggestions: list[FocusSuggestion] = []

    checkers: list[Callable[[], FocusSuggestion | None]] = [
        lambda: _check_dot_f32_tensor_core(instructions, hw_spec),
        lambda: _check_memory_bound_data_movement(instructions, aggregate_bound),
        lambda: _check_gather_locality(instructions),
        lambda: _check_unfused_elementwise(instructions, inside_fusion),
        lambda: _check_compute_low_utilization(instructions, aggregate_bound, hw_spec),
        lambda: _check_large_reduce(instructions, resolved_read_bytes_map),
        lambda: _check_conv_layout(instructions),
        lambda: _check_strided_access(resolved_facts),
        lambda: _check_loop_unroll_repetition(resolved_rep_expls),
        lambda: _check_bitcast_reshape(instructions),
        lambda: _check_strided_gather_scatter(instructions, resolved_imap),
        lambda: _check_small_dot_large_hw(instructions, hw_spec),
        lambda: _check_dtype_widening_before_reduce(instructions, resolved_imap),
        lambda: _check_transpose_before_dot(instructions, resolved_imap),
    ]

    for checker in checkers:
        result = checker()
        if result is not None:
            suggestions.append(result)

    suggestions.sort(key=lambda s: s.priority)
    return suggestions
