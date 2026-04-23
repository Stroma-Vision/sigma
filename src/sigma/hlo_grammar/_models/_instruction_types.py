"""Generated typed instruction subclasses -- DO NOT EDIT.

Generated from opcode_attrs.toml by extract_attrs.py.
"""

from dataclasses import dataclass
from typing import Final, Literal, overload

from sigma.hlo_grammar._models._attrs import (
    CompareDirection,
    CompareType,
    ConvDimNumbers,
    FftType,
    FusionKind,
    PaddingConfig,
    RngAlgorithm,
    RngDistribution,
    Transpose,
    WindowConfig,
)
from sigma.hlo_grammar._models._base import HloInstr
from sigma.hlo_grammar._models._opcode import Opcode


@dataclass(frozen=True, slots=True)
class ElementwiseUnaryInstr(HloInstr):
    """Category base class for elementwise unary instructions."""


@dataclass(frozen=True, slots=True)
class ElementwiseBinaryInstr(HloInstr):
    """Category base class for elementwise binary instructions."""


@dataclass(frozen=True, slots=True)
class ElementwiseTernaryInstr(HloInstr):
    """Category base class for elementwise ternary instructions."""


@dataclass(frozen=True, slots=True)
class CollectiveInstr(HloInstr):
    """Category base class for collective instructions."""


@dataclass(frozen=True, slots=True)
class AsyncInstr(HloInstr):
    """Category base class for async instructions."""


@dataclass(frozen=True, slots=True)
class ControlFlowInstr(HloInstr):
    """Category base class for control flow instructions."""


@dataclass(frozen=True, slots=True)
class ReductionInstr(HloInstr):
    """Category base class for reduction instructions."""


@dataclass(frozen=True, slots=True)
class DataMovementInstr(HloInstr):
    """Category base class for data movement instructions."""


@dataclass(frozen=True, slots=True)
class LinearAlgebraInstr(HloInstr):
    """Category base class for linear algebra instructions."""


@dataclass(frozen=True, slots=True)
class NormalizationInstr(HloInstr):
    """Category base class for normalization instructions."""


@dataclass(frozen=True, slots=True)
class CreationInstr(HloInstr):
    """Category base class for creation instructions."""


@dataclass(frozen=True, slots=True)
class SystemInstr(HloInstr):
    """Category base class for system instructions."""


@dataclass(frozen=True, slots=True)
class AbsInstr(ElementwiseUnaryInstr):
    """Instruction for ``abs`` opcode."""


@dataclass(frozen=True, slots=True)
class AcosInstr(ElementwiseUnaryInstr):
    """Instruction for ``acos`` opcode."""


@dataclass(frozen=True, slots=True)
class AcoshInstr(ElementwiseUnaryInstr):
    """Instruction for ``acosh`` opcode."""


@dataclass(frozen=True, slots=True)
class AddInstr(ElementwiseBinaryInstr):
    """Instruction for ``add`` opcode."""


@dataclass(frozen=True, slots=True)
class AddDependencyInstr(SystemInstr):
    """Instruction for ``add-dependency`` opcode."""


@dataclass(frozen=True, slots=True)
class AfterAllInstr(SystemInstr):
    """Instruction for ``after-all`` opcode."""


@dataclass(frozen=True, slots=True)
class AllGatherInstr(CollectiveInstr):
    """Instruction for ``all-gather`` opcode."""

    dimensions: tuple[int, ...] = ()
    use_global_device_ids: bool | None = None
    channel_id: int | None = None


@dataclass(frozen=True, slots=True)
class AllGatherDoneInstr(CollectiveInstr):
    """Instruction for ``all-gather-done`` opcode."""


@dataclass(frozen=True, slots=True)
class AllGatherStartInstr(CollectiveInstr):
    """Instruction for ``all-gather-start`` opcode."""

    use_global_device_ids: bool | None = None
    dimensions: tuple[int, ...] | None = None
    channel_id: int | None = None


@dataclass(frozen=True, slots=True)
class AllReduceInstr(CollectiveInstr):
    """Instruction for ``all-reduce`` opcode."""

    to_apply: str = ""
    channel_id: int | None = None
    use_global_device_ids: bool | None = None


@dataclass(frozen=True, slots=True)
class AllReduceDoneInstr(CollectiveInstr):
    """Instruction for ``all-reduce-done`` opcode."""


@dataclass(frozen=True, slots=True)
class AllReduceStartInstr(CollectiveInstr):
    """Instruction for ``all-reduce-start`` opcode."""

    to_apply: str | None = None
    channel_id: int | None = None


@dataclass(frozen=True, slots=True)
class AllToAllInstr(CollectiveInstr):
    """Instruction for ``all-to-all`` opcode."""

    dimensions: tuple[int, ...] | None = None
    channel_id: int | None = None


@dataclass(frozen=True, slots=True)
class AndInstr(ElementwiseBinaryInstr):
    """Instruction for ``and`` opcode."""


@dataclass(frozen=True, slots=True)
class AsinInstr(ElementwiseUnaryInstr):
    """Instruction for ``asin`` opcode."""


@dataclass(frozen=True, slots=True)
class AsinhInstr(ElementwiseUnaryInstr):
    """Instruction for ``asinh`` opcode."""


@dataclass(frozen=True, slots=True)
class AsyncDoneInstr(AsyncInstr):
    """Instruction for ``async-done`` opcode."""


@dataclass(frozen=True, slots=True)
class AsyncStartInstr(AsyncInstr):
    """Instruction for ``async-start`` opcode."""


@dataclass(frozen=True, slots=True)
class AsyncUpdateInstr(AsyncInstr):
    """Instruction for ``async-update`` opcode."""


@dataclass(frozen=True, slots=True)
class Atan2Instr(ElementwiseBinaryInstr):
    """Instruction for ``atan2`` opcode."""


@dataclass(frozen=True, slots=True)
class AtanhInstr(ElementwiseUnaryInstr):
    """Instruction for ``atanh`` opcode."""


@dataclass(frozen=True, slots=True)
class BatchNormGradInstr(NormalizationInstr):
    """Instruction for ``batch-norm-grad`` opcode."""

    feature_index: int = 0
    epsilon: float = 0.0


@dataclass(frozen=True, slots=True)
class BatchNormInferenceInstr(NormalizationInstr):
    """Instruction for ``batch-norm-inference`` opcode."""

    feature_index: int = 0
    epsilon: float = 0.0


@dataclass(frozen=True, slots=True)
class BatchNormTrainingInstr(NormalizationInstr):
    """Instruction for ``batch-norm-training`` opcode."""

    feature_index: int = 0
    epsilon: float = 0.0


@dataclass(frozen=True, slots=True)
class BitcastInstr(DataMovementInstr):
    """Instruction for ``bitcast`` opcode."""


@dataclass(frozen=True, slots=True)
class BitcastConvertInstr(ElementwiseUnaryInstr):
    """Instruction for ``bitcast-convert`` opcode."""


@dataclass(frozen=True, slots=True)
class BroadcastInstr(DataMovementInstr):
    """Instruction for ``broadcast`` opcode."""

    dimensions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class CallInstr(ControlFlowInstr):
    """Instruction for ``call`` opcode."""

    to_apply: str = ""


@dataclass(frozen=True, slots=True)
class CbrtInstr(ElementwiseUnaryInstr):
    """Instruction for ``cbrt`` opcode."""


@dataclass(frozen=True, slots=True)
class CeilInstr(ElementwiseUnaryInstr):
    """Instruction for ``ceil`` opcode."""


@dataclass(frozen=True, slots=True)
class CholeskyInstr(LinearAlgebraInstr):
    """Instruction for ``cholesky`` opcode."""

    lower: bool | None = None


@dataclass(frozen=True, slots=True)
class ClampInstr(ElementwiseTernaryInstr):
    """Instruction for ``clamp`` opcode."""


@dataclass(frozen=True, slots=True)
class CollectiveBroadcastInstr(CollectiveInstr):
    """Instruction for ``collective-broadcast`` opcode."""

    channel_id: int | None = None


@dataclass(frozen=True, slots=True)
class CollectivePermuteInstr(CollectiveInstr):
    """Instruction for ``collective-permute`` opcode."""

    channel_id: int | None = None


@dataclass(frozen=True, slots=True)
class CollectivePermuteDoneInstr(CollectiveInstr):
    """Instruction for ``collective-permute-done`` opcode."""


@dataclass(frozen=True, slots=True)
class CollectivePermuteStartInstr(CollectiveInstr):
    """Instruction for ``collective-permute-start`` opcode."""

    channel_id: int | None = None


@dataclass(frozen=True, slots=True)
class CompareInstr(ElementwiseBinaryInstr):
    """Instruction for ``compare`` opcode."""

    direction: CompareDirection = CompareDirection.EQ
    compare_type: CompareType | None = None


@dataclass(frozen=True, slots=True)
class ComplexInstr(ElementwiseBinaryInstr):
    """Instruction for ``complex`` opcode."""


@dataclass(frozen=True, slots=True)
class ConcatenateInstr(DataMovementInstr):
    """Instruction for ``concatenate`` opcode."""

    dimensions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ConditionalInstr(ControlFlowInstr):
    """Instruction for ``conditional`` opcode."""

    branch_computations: str | None = None


@dataclass(frozen=True, slots=True)
class ConstantInstr(CreationInstr):
    """Instruction for ``constant`` opcode."""


@dataclass(frozen=True, slots=True)
class ConvertInstr(ElementwiseUnaryInstr):
    """Instruction for ``convert`` opcode."""


@dataclass(frozen=True, slots=True)
class ConvolutionInstr(LinearAlgebraInstr):
    """Instruction for ``convolution`` opcode."""

    feature_group_count: int | None = None
    batch_group_count: int | None = None
    window: WindowConfig | None = None
    dim_numbers: ConvDimNumbers | None = None


@dataclass(frozen=True, slots=True)
class CopyInstr(DataMovementInstr):
    """Instruction for ``copy`` opcode."""


@dataclass(frozen=True, slots=True)
class CopyDoneInstr(AsyncInstr):
    """Instruction for ``copy-done`` opcode."""


@dataclass(frozen=True, slots=True)
class CopyStartInstr(AsyncInstr):
    """Instruction for ``copy-start`` opcode."""


@dataclass(frozen=True, slots=True)
class CoshInstr(ElementwiseUnaryInstr):
    """Instruction for ``cosh`` opcode."""


@dataclass(frozen=True, slots=True)
class CosineInstr(ElementwiseUnaryInstr):
    """Instruction for ``cosine`` opcode."""


@dataclass(frozen=True, slots=True)
class CountLeadingZerosInstr(ElementwiseUnaryInstr):
    """Instruction for ``count-leading-zeros`` opcode."""


@dataclass(frozen=True, slots=True)
class CustomCallInstr(SystemInstr):
    """Instruction for ``custom-call`` opcode."""

    custom_call_target: str = ""
    feature_group_count: int | None = None
    batch_group_count: int | None = None
    api_version: str | None = None


@dataclass(frozen=True, slots=True)
class DivideInstr(ElementwiseBinaryInstr):
    """Instruction for ``divide`` opcode."""


@dataclass(frozen=True, slots=True)
class DomainInstr(SystemInstr):
    """Instruction for ``domain`` opcode."""


@dataclass(frozen=True, slots=True)
class DotInstr(LinearAlgebraInstr):
    """Instruction for ``dot`` opcode."""

    lhs_contracting_dims: tuple[int, ...] = ()
    rhs_contracting_dims: tuple[int, ...] = ()
    lhs_batch_dims: tuple[int, ...] | None = None
    rhs_batch_dims: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class DynamicReshapeInstr(DataMovementInstr):
    """Instruction for ``dynamic-reshape`` opcode."""


@dataclass(frozen=True, slots=True)
class DynamicSliceInstr(DataMovementInstr):
    """Instruction for ``dynamic-slice`` opcode."""

    dynamic_slice_sizes: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class DynamicUpdateSliceInstr(DataMovementInstr):
    """Instruction for ``dynamic-update-slice`` opcode."""


@dataclass(frozen=True, slots=True)
class ErfInstr(ElementwiseUnaryInstr):
    """Instruction for ``erf`` opcode."""


@dataclass(frozen=True, slots=True)
class ExponentialInstr(ElementwiseUnaryInstr):
    """Instruction for ``exponential`` opcode."""


@dataclass(frozen=True, slots=True)
class ExponentialMinusOneInstr(ElementwiseUnaryInstr):
    """Instruction for ``exponential-minus-one`` opcode."""


@dataclass(frozen=True, slots=True)
class FftInstr(LinearAlgebraInstr):
    """Instruction for ``fft`` opcode."""

    fft_type: FftType = FftType.FFT
    fft_length: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class FloorInstr(ElementwiseUnaryInstr):
    """Instruction for ``floor`` opcode."""


@dataclass(frozen=True, slots=True)
class FusionInstr(SystemInstr):
    """Instruction for ``fusion`` opcode."""

    kind: FusionKind = FusionKind.K_LOOP
    calls: str = ""


@dataclass(frozen=True, slots=True)
class GatherInstr(DataMovementInstr):
    """Instruction for ``gather`` opcode."""

    offset_dims: tuple[int, ...] = ()
    collapsed_slice_dims: tuple[int, ...] = ()
    start_index_map: tuple[int, ...] = ()
    index_vector_dim: int = 0
    slice_sizes: tuple[int, ...] = ()
    indices_are_sorted: bool | None = None


@dataclass(frozen=True, slots=True)
class GetDimensionSizeInstr(SystemInstr):
    """Instruction for ``get-dimension-size`` opcode."""

    dimensions: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class GetTupleElementInstr(DataMovementInstr):
    """Instruction for ``get-tuple-element`` opcode."""

    index: int = 0


@dataclass(frozen=True, slots=True)
class ImagInstr(ElementwiseUnaryInstr):
    """Instruction for ``imag`` opcode."""


@dataclass(frozen=True, slots=True)
class InfeedInstr(SystemInstr):
    """Instruction for ``infeed`` opcode."""

    infeed_config: str | None = None


@dataclass(frozen=True, slots=True)
class IotaInstr(CreationInstr):
    """Instruction for ``iota`` opcode."""

    iota_dimension: int = 0


@dataclass(frozen=True, slots=True)
class IsFiniteInstr(ElementwiseUnaryInstr):
    """Instruction for ``is-finite`` opcode."""


@dataclass(frozen=True, slots=True)
class LogInstr(ElementwiseUnaryInstr):
    """Instruction for ``log`` opcode."""


@dataclass(frozen=True, slots=True)
class LogPlusOneInstr(ElementwiseUnaryInstr):
    """Instruction for ``log-plus-one`` opcode."""


@dataclass(frozen=True, slots=True)
class LogisticInstr(ElementwiseUnaryInstr):
    """Instruction for ``logistic`` opcode."""


@dataclass(frozen=True, slots=True)
class MapInstr(ControlFlowInstr):
    """Instruction for ``map`` opcode."""

    to_apply: str = ""
    dimensions: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class MaximumInstr(ElementwiseBinaryInstr):
    """Instruction for ``maximum`` opcode."""


@dataclass(frozen=True, slots=True)
class MinimumInstr(ElementwiseBinaryInstr):
    """Instruction for ``minimum`` opcode."""


@dataclass(frozen=True, slots=True)
class MultiplyInstr(ElementwiseBinaryInstr):
    """Instruction for ``multiply`` opcode."""


@dataclass(frozen=True, slots=True)
class NegateInstr(ElementwiseUnaryInstr):
    """Instruction for ``negate`` opcode."""


@dataclass(frozen=True, slots=True)
class NotInstr(ElementwiseUnaryInstr):
    """Instruction for ``not`` opcode."""


@dataclass(frozen=True, slots=True)
class OptBarrierInstr(SystemInstr):
    """Instruction for ``opt-barrier`` opcode."""


@dataclass(frozen=True, slots=True)
class OrInstr(ElementwiseBinaryInstr):
    """Instruction for ``or`` opcode."""


@dataclass(frozen=True, slots=True)
class OutfeedInstr(SystemInstr):
    """Instruction for ``outfeed`` opcode."""

    outfeed_config: str | None = None


@dataclass(frozen=True, slots=True)
class PadInstr(DataMovementInstr):
    """Instruction for ``pad`` opcode."""

    padding: PaddingConfig | None = None


@dataclass(frozen=True, slots=True)
class ParameterInstr(CreationInstr):
    """Instruction for ``parameter`` opcode."""

    parameter_number: int = 0


@dataclass(frozen=True, slots=True)
class PartitionIdInstr(SystemInstr):
    """Instruction for ``partition-id`` opcode."""


@dataclass(frozen=True, slots=True)
class PopcntInstr(ElementwiseUnaryInstr):
    """Instruction for ``popcnt`` opcode."""


@dataclass(frozen=True, slots=True)
class PowerInstr(ElementwiseBinaryInstr):
    """Instruction for ``power`` opcode."""


@dataclass(frozen=True, slots=True)
class RaggedAllToAllInstr(CollectiveInstr):
    """Instruction for ``ragged-all-to-all`` opcode."""


@dataclass(frozen=True, slots=True)
class RaggedDotInstr(LinearAlgebraInstr):
    """Instruction for ``ragged-dot`` opcode."""


@dataclass(frozen=True, slots=True)
class RealInstr(ElementwiseUnaryInstr):
    """Instruction for ``real`` opcode."""


@dataclass(frozen=True, slots=True)
class RecvInstr(CollectiveInstr):
    """Instruction for ``recv`` opcode."""

    is_host_transfer: bool | None = None
    channel_id: int | None = None


@dataclass(frozen=True, slots=True)
class RecvDoneInstr(CollectiveInstr):
    """Instruction for ``recv-done`` opcode."""

    is_host_transfer: bool | None = None


@dataclass(frozen=True, slots=True)
class ReduceInstr(ReductionInstr):
    """Instruction for ``reduce`` opcode."""

    dimensions: tuple[int, ...] = ()
    to_apply: str = ""


@dataclass(frozen=True, slots=True)
class ReducePrecisionInstr(SystemInstr):
    """Instruction for ``reduce-precision`` opcode."""

    exponent_bits: int = 0
    mantissa_bits: int = 0


@dataclass(frozen=True, slots=True)
class ReduceScatterInstr(CollectiveInstr):
    """Instruction for ``reduce-scatter`` opcode."""

    dimensions: tuple[int, ...] = ()
    to_apply: str = ""
    scatter_dimension: int | None = None
    channel_id: int | None = None


@dataclass(frozen=True, slots=True)
class ReduceWindowInstr(ReductionInstr):
    """Instruction for ``reduce-window`` opcode."""

    to_apply: str = ""
    window: WindowConfig | None = None


@dataclass(frozen=True, slots=True)
class RemainderInstr(ElementwiseBinaryInstr):
    """Instruction for ``remainder`` opcode."""


@dataclass(frozen=True, slots=True)
class ReplicaIdInstr(SystemInstr):
    """Instruction for ``replica-id`` opcode."""


@dataclass(frozen=True, slots=True)
class ReshapeInstr(DataMovementInstr):
    """Instruction for ``reshape`` opcode."""

    inferred_dimension: int | None = None


@dataclass(frozen=True, slots=True)
class ReverseInstr(DataMovementInstr):
    """Instruction for ``reverse`` opcode."""

    dimensions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class RngInstr(CreationInstr):
    """Instruction for ``rng`` opcode."""

    distribution: RngDistribution = RngDistribution.RNG_UNIFORM


@dataclass(frozen=True, slots=True)
class RngBitGeneratorInstr(CreationInstr):
    """Instruction for ``rng-bit-generator`` opcode."""

    algorithm: RngAlgorithm | None = None


@dataclass(frozen=True, slots=True)
class RngGetAndUpdateStateInstr(SystemInstr):
    """Instruction for ``rng-get-and-update-state`` opcode."""


@dataclass(frozen=True, slots=True)
class RoundNearestAfzInstr(ElementwiseUnaryInstr):
    """Instruction for ``round-nearest-afz`` opcode."""


@dataclass(frozen=True, slots=True)
class RoundNearestEvenInstr(ElementwiseUnaryInstr):
    """Instruction for ``round-nearest-even`` opcode."""


@dataclass(frozen=True, slots=True)
class RsqrtInstr(ElementwiseUnaryInstr):
    """Instruction for ``rsqrt`` opcode."""


@dataclass(frozen=True, slots=True)
class ScaledDotInstr(LinearAlgebraInstr):
    """Instruction for ``scaled-dot`` opcode."""


@dataclass(frozen=True, slots=True)
class ScanInstr(ReductionInstr):
    """Instruction for ``scan`` opcode."""

    dimensions: tuple[int, ...] = ()
    to_apply: str = ""
    is_reverse: bool | None = None


@dataclass(frozen=True, slots=True)
class ScatterInstr(DataMovementInstr):
    """Instruction for ``scatter`` opcode."""

    update_window_dims: tuple[int, ...] = ()
    inserted_window_dims: tuple[int, ...] = ()
    scatter_dims_to_operand_dims: tuple[int, ...] = ()
    index_vector_dim: int = 0
    to_apply: str = ""
    indices_are_sorted: bool | None = None
    unique_indices: bool | None = None


@dataclass(frozen=True, slots=True)
class SelectInstr(ElementwiseTernaryInstr):
    """Instruction for ``select`` opcode."""


@dataclass(frozen=True, slots=True)
class SelectAndScatterInstr(ReductionInstr):
    """Instruction for ``select-and-scatter`` opcode."""

    select: str = ""
    scatter: str = ""


@dataclass(frozen=True, slots=True)
class SendInstr(CollectiveInstr):
    """Instruction for ``send`` opcode."""

    is_host_transfer: bool | None = None
    channel_id: int | None = None


@dataclass(frozen=True, slots=True)
class SendDoneInstr(CollectiveInstr):
    """Instruction for ``send-done`` opcode."""

    is_host_transfer: bool | None = None


@dataclass(frozen=True, slots=True)
class SetDimensionSizeInstr(SystemInstr):
    """Instruction for ``set-dimension-size`` opcode."""

    dimensions: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class ShiftLeftInstr(ElementwiseBinaryInstr):
    """Instruction for ``shift-left`` opcode."""


@dataclass(frozen=True, slots=True)
class ShiftRightArithmeticInstr(ElementwiseBinaryInstr):
    """Instruction for ``shift-right-arithmetic`` opcode."""


@dataclass(frozen=True, slots=True)
class ShiftRightLogicalInstr(ElementwiseBinaryInstr):
    """Instruction for ``shift-right-logical`` opcode."""


@dataclass(frozen=True, slots=True)
class SignInstr(ElementwiseUnaryInstr):
    """Instruction for ``sign`` opcode."""


@dataclass(frozen=True, slots=True)
class SineInstr(ElementwiseUnaryInstr):
    """Instruction for ``sine`` opcode."""


@dataclass(frozen=True, slots=True)
class SinhInstr(ElementwiseUnaryInstr):
    """Instruction for ``sinh`` opcode."""


@dataclass(frozen=True, slots=True)
class SliceInstr(DataMovementInstr):
    """Instruction for ``slice`` opcode."""

    slice: str | None = None


@dataclass(frozen=True, slots=True)
class SortInstr(SystemInstr):
    """Instruction for ``sort`` opcode."""

    dimensions: tuple[int, ...] = ()
    to_apply: str = ""
    is_stable: bool | None = None


@dataclass(frozen=True, slots=True)
class SqrtInstr(ElementwiseUnaryInstr):
    """Instruction for ``sqrt`` opcode."""


@dataclass(frozen=True, slots=True)
class StochasticConvertInstr(ElementwiseBinaryInstr):
    """Instruction for ``stochastic-convert`` opcode."""


@dataclass(frozen=True, slots=True)
class SubtractInstr(ElementwiseBinaryInstr):
    """Instruction for ``subtract`` opcode."""


@dataclass(frozen=True, slots=True)
class TanInstr(ElementwiseUnaryInstr):
    """Instruction for ``tan`` opcode."""


@dataclass(frozen=True, slots=True)
class TanhInstr(ElementwiseUnaryInstr):
    """Instruction for ``tanh`` opcode."""


@dataclass(frozen=True, slots=True)
class TopkInstr(SystemInstr):
    """Instruction for ``topk`` opcode."""

    k: int = 0
    largest: bool | None = None


@dataclass(frozen=True, slots=True)
class TransposeInstr(DataMovementInstr):
    """Instruction for ``transpose`` opcode."""

    dimensions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class TriangularSolveInstr(LinearAlgebraInstr):
    """Instruction for ``triangular-solve`` opcode."""

    left_side: bool | None = None
    lower: bool | None = None
    transpose_a: Transpose | None = None


@dataclass(frozen=True, slots=True)
class TupleInstr(CreationInstr):
    """Instruction for ``tuple`` opcode."""


@dataclass(frozen=True, slots=True)
class WhileInstr(ControlFlowInstr):
    """Instruction for ``while`` opcode."""

    condition: str = ""
    body: str = ""


@dataclass(frozen=True, slots=True)
class XorInstr(ElementwiseBinaryInstr):
    """Instruction for ``xor`` opcode."""


OPCODE_CLASS_MAP: Final[dict[Opcode, type[HloInstr]]] = {
    Opcode.ABS: AbsInstr,
    Opcode.ACOS: AcosInstr,
    Opcode.ACOSH: AcoshInstr,
    Opcode.ADD: AddInstr,
    Opcode.ADD_DEPENDENCY: AddDependencyInstr,
    Opcode.AFTER_ALL: AfterAllInstr,
    Opcode.ALL_GATHER: AllGatherInstr,
    Opcode.ALL_GATHER_DONE: AllGatherDoneInstr,
    Opcode.ALL_GATHER_START: AllGatherStartInstr,
    Opcode.ALL_REDUCE: AllReduceInstr,
    Opcode.ALL_REDUCE_DONE: AllReduceDoneInstr,
    Opcode.ALL_REDUCE_START: AllReduceStartInstr,
    Opcode.ALL_TO_ALL: AllToAllInstr,
    Opcode.AND: AndInstr,
    Opcode.ASIN: AsinInstr,
    Opcode.ASINH: AsinhInstr,
    Opcode.ASYNC_DONE: AsyncDoneInstr,
    Opcode.ASYNC_START: AsyncStartInstr,
    Opcode.ASYNC_UPDATE: AsyncUpdateInstr,
    Opcode.ATAN2: Atan2Instr,
    Opcode.ATANH: AtanhInstr,
    Opcode.BATCH_NORM_GRAD: BatchNormGradInstr,
    Opcode.BATCH_NORM_INFERENCE: BatchNormInferenceInstr,
    Opcode.BATCH_NORM_TRAINING: BatchNormTrainingInstr,
    Opcode.BITCAST: BitcastInstr,
    Opcode.BITCAST_CONVERT: BitcastConvertInstr,
    Opcode.BROADCAST: BroadcastInstr,
    Opcode.CALL: CallInstr,
    Opcode.CBRT: CbrtInstr,
    Opcode.CEIL: CeilInstr,
    Opcode.CHOLESKY: CholeskyInstr,
    Opcode.CLAMP: ClampInstr,
    Opcode.COLLECTIVE_BROADCAST: CollectiveBroadcastInstr,
    Opcode.COLLECTIVE_PERMUTE: CollectivePermuteInstr,
    Opcode.COLLECTIVE_PERMUTE_DONE: CollectivePermuteDoneInstr,
    Opcode.COLLECTIVE_PERMUTE_START: CollectivePermuteStartInstr,
    Opcode.COMPARE: CompareInstr,
    Opcode.COMPLEX: ComplexInstr,
    Opcode.CONCATENATE: ConcatenateInstr,
    Opcode.CONDITIONAL: ConditionalInstr,
    Opcode.CONSTANT: ConstantInstr,
    Opcode.CONVERT: ConvertInstr,
    Opcode.CONVOLUTION: ConvolutionInstr,
    Opcode.COPY: CopyInstr,
    Opcode.COPY_DONE: CopyDoneInstr,
    Opcode.COPY_START: CopyStartInstr,
    Opcode.COSH: CoshInstr,
    Opcode.COSINE: CosineInstr,
    Opcode.COUNT_LEADING_ZEROS: CountLeadingZerosInstr,
    Opcode.CUSTOM_CALL: CustomCallInstr,
    Opcode.DIVIDE: DivideInstr,
    Opcode.DOMAIN: DomainInstr,
    Opcode.DOT: DotInstr,
    Opcode.DYNAMIC_RESHAPE: DynamicReshapeInstr,
    Opcode.DYNAMIC_SLICE: DynamicSliceInstr,
    Opcode.DYNAMIC_UPDATE_SLICE: DynamicUpdateSliceInstr,
    Opcode.ERF: ErfInstr,
    Opcode.EXPONENTIAL: ExponentialInstr,
    Opcode.EXPONENTIAL_MINUS_ONE: ExponentialMinusOneInstr,
    Opcode.FFT: FftInstr,
    Opcode.FLOOR: FloorInstr,
    Opcode.FUSION: FusionInstr,
    Opcode.GATHER: GatherInstr,
    Opcode.GET_DIMENSION_SIZE: GetDimensionSizeInstr,
    Opcode.GET_TUPLE_ELEMENT: GetTupleElementInstr,
    Opcode.IMAG: ImagInstr,
    Opcode.INFEED: InfeedInstr,
    Opcode.IOTA: IotaInstr,
    Opcode.IS_FINITE: IsFiniteInstr,
    Opcode.LOG: LogInstr,
    Opcode.LOG_PLUS_ONE: LogPlusOneInstr,
    Opcode.LOGISTIC: LogisticInstr,
    Opcode.MAP: MapInstr,
    Opcode.MAXIMUM: MaximumInstr,
    Opcode.MINIMUM: MinimumInstr,
    Opcode.MULTIPLY: MultiplyInstr,
    Opcode.NEGATE: NegateInstr,
    Opcode.NOT: NotInstr,
    Opcode.OPT_BARRIER: OptBarrierInstr,
    Opcode.OR: OrInstr,
    Opcode.OUTFEED: OutfeedInstr,
    Opcode.PAD: PadInstr,
    Opcode.PARAMETER: ParameterInstr,
    Opcode.PARTITION_ID: PartitionIdInstr,
    Opcode.POPCNT: PopcntInstr,
    Opcode.POWER: PowerInstr,
    Opcode.RAGGED_ALL_TO_ALL: RaggedAllToAllInstr,
    Opcode.RAGGED_DOT: RaggedDotInstr,
    Opcode.REAL: RealInstr,
    Opcode.RECV: RecvInstr,
    Opcode.RECV_DONE: RecvDoneInstr,
    Opcode.REDUCE: ReduceInstr,
    Opcode.REDUCE_PRECISION: ReducePrecisionInstr,
    Opcode.REDUCE_SCATTER: ReduceScatterInstr,
    Opcode.REDUCE_WINDOW: ReduceWindowInstr,
    Opcode.REMAINDER: RemainderInstr,
    Opcode.REPLICA_ID: ReplicaIdInstr,
    Opcode.RESHAPE: ReshapeInstr,
    Opcode.REVERSE: ReverseInstr,
    Opcode.RNG: RngInstr,
    Opcode.RNG_BIT_GENERATOR: RngBitGeneratorInstr,
    Opcode.RNG_GET_AND_UPDATE_STATE: RngGetAndUpdateStateInstr,
    Opcode.ROUND_NEAREST_AFZ: RoundNearestAfzInstr,
    Opcode.ROUND_NEAREST_EVEN: RoundNearestEvenInstr,
    Opcode.RSQRT: RsqrtInstr,
    Opcode.SCALED_DOT: ScaledDotInstr,
    Opcode.SCAN: ScanInstr,
    Opcode.SCATTER: ScatterInstr,
    Opcode.SELECT: SelectInstr,
    Opcode.SELECT_AND_SCATTER: SelectAndScatterInstr,
    Opcode.SEND: SendInstr,
    Opcode.SEND_DONE: SendDoneInstr,
    Opcode.SET_DIMENSION_SIZE: SetDimensionSizeInstr,
    Opcode.SHIFT_LEFT: ShiftLeftInstr,
    Opcode.SHIFT_RIGHT_ARITHMETIC: ShiftRightArithmeticInstr,
    Opcode.SHIFT_RIGHT_LOGICAL: ShiftRightLogicalInstr,
    Opcode.SIGN: SignInstr,
    Opcode.SINE: SineInstr,
    Opcode.SINH: SinhInstr,
    Opcode.SLICE: SliceInstr,
    Opcode.SORT: SortInstr,
    Opcode.SQRT: SqrtInstr,
    Opcode.STOCHASTIC_CONVERT: StochasticConvertInstr,
    Opcode.SUBTRACT: SubtractInstr,
    Opcode.TAN: TanInstr,
    Opcode.TANH: TanhInstr,
    Opcode.TOPK: TopkInstr,
    Opcode.TRANSPOSE: TransposeInstr,
    Opcode.TRIANGULAR_SOLVE: TriangularSolveInstr,
    Opcode.TUPLE: TupleInstr,
    Opcode.WHILE: WhileInstr,
    Opcode.XOR: XorInstr,
}


@overload
def opcode_to_instr(opcode: Literal[Opcode.ABS]) -> type[AbsInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ACOS]) -> type[AcosInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ACOSH]) -> type[AcoshInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ADD]) -> type[AddInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ADD_DEPENDENCY]) -> type[AddDependencyInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.AFTER_ALL]) -> type[AfterAllInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ALL_GATHER]) -> type[AllGatherInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ALL_GATHER_DONE]) -> type[AllGatherDoneInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ALL_GATHER_START]) -> type[AllGatherStartInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ALL_REDUCE]) -> type[AllReduceInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ALL_REDUCE_DONE]) -> type[AllReduceDoneInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ALL_REDUCE_START]) -> type[AllReduceStartInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ALL_TO_ALL]) -> type[AllToAllInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.AND]) -> type[AndInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ASIN]) -> type[AsinInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ASINH]) -> type[AsinhInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ASYNC_DONE]) -> type[AsyncDoneInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ASYNC_START]) -> type[AsyncStartInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ASYNC_UPDATE]) -> type[AsyncUpdateInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ATAN2]) -> type[Atan2Instr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ATANH]) -> type[AtanhInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.BATCH_NORM_GRAD]) -> type[BatchNormGradInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.BATCH_NORM_INFERENCE]) -> type[BatchNormInferenceInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.BATCH_NORM_TRAINING]) -> type[BatchNormTrainingInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.BITCAST]) -> type[BitcastInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.BITCAST_CONVERT]) -> type[BitcastConvertInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.BROADCAST]) -> type[BroadcastInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CALL]) -> type[CallInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CBRT]) -> type[CbrtInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CEIL]) -> type[CeilInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CHOLESKY]) -> type[CholeskyInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CLAMP]) -> type[ClampInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COLLECTIVE_BROADCAST]) -> type[CollectiveBroadcastInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COLLECTIVE_PERMUTE]) -> type[CollectivePermuteInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COLLECTIVE_PERMUTE_DONE]) -> type[CollectivePermuteDoneInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COLLECTIVE_PERMUTE_START]) -> type[CollectivePermuteStartInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COMPARE]) -> type[CompareInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COMPLEX]) -> type[ComplexInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CONCATENATE]) -> type[ConcatenateInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CONDITIONAL]) -> type[ConditionalInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CONSTANT]) -> type[ConstantInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CONVERT]) -> type[ConvertInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CONVOLUTION]) -> type[ConvolutionInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COPY]) -> type[CopyInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COPY_DONE]) -> type[CopyDoneInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COPY_START]) -> type[CopyStartInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COSH]) -> type[CoshInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COSINE]) -> type[CosineInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.COUNT_LEADING_ZEROS]) -> type[CountLeadingZerosInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.CUSTOM_CALL]) -> type[CustomCallInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.DIVIDE]) -> type[DivideInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.DOMAIN]) -> type[DomainInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.DOT]) -> type[DotInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.DYNAMIC_RESHAPE]) -> type[DynamicReshapeInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.DYNAMIC_SLICE]) -> type[DynamicSliceInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.DYNAMIC_UPDATE_SLICE]) -> type[DynamicUpdateSliceInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ERF]) -> type[ErfInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.EXPONENTIAL]) -> type[ExponentialInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.EXPONENTIAL_MINUS_ONE]) -> type[ExponentialMinusOneInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.FFT]) -> type[FftInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.FLOOR]) -> type[FloorInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.FUSION]) -> type[FusionInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.GATHER]) -> type[GatherInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.GET_DIMENSION_SIZE]) -> type[GetDimensionSizeInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.GET_TUPLE_ELEMENT]) -> type[GetTupleElementInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.IMAG]) -> type[ImagInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.INFEED]) -> type[InfeedInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.IOTA]) -> type[IotaInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.IS_FINITE]) -> type[IsFiniteInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.LOG]) -> type[LogInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.LOG_PLUS_ONE]) -> type[LogPlusOneInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.LOGISTIC]) -> type[LogisticInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.MAP]) -> type[MapInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.MAXIMUM]) -> type[MaximumInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.MINIMUM]) -> type[MinimumInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.MULTIPLY]) -> type[MultiplyInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.NEGATE]) -> type[NegateInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.NOT]) -> type[NotInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.OPT_BARRIER]) -> type[OptBarrierInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.OR]) -> type[OrInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.OUTFEED]) -> type[OutfeedInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.PAD]) -> type[PadInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.PARAMETER]) -> type[ParameterInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.PARTITION_ID]) -> type[PartitionIdInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.POPCNT]) -> type[PopcntInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.POWER]) -> type[PowerInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.RAGGED_ALL_TO_ALL]) -> type[RaggedAllToAllInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.RAGGED_DOT]) -> type[RaggedDotInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.REAL]) -> type[RealInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.RECV]) -> type[RecvInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.RECV_DONE]) -> type[RecvDoneInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.REDUCE]) -> type[ReduceInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.REDUCE_PRECISION]) -> type[ReducePrecisionInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.REDUCE_SCATTER]) -> type[ReduceScatterInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.REDUCE_WINDOW]) -> type[ReduceWindowInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.REMAINDER]) -> type[RemainderInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.REPLICA_ID]) -> type[ReplicaIdInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.RESHAPE]) -> type[ReshapeInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.REVERSE]) -> type[ReverseInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.RNG]) -> type[RngInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.RNG_BIT_GENERATOR]) -> type[RngBitGeneratorInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.RNG_GET_AND_UPDATE_STATE]) -> type[RngGetAndUpdateStateInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ROUND_NEAREST_AFZ]) -> type[RoundNearestAfzInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.ROUND_NEAREST_EVEN]) -> type[RoundNearestEvenInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.RSQRT]) -> type[RsqrtInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SCALED_DOT]) -> type[ScaledDotInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SCAN]) -> type[ScanInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SCATTER]) -> type[ScatterInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SELECT]) -> type[SelectInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SELECT_AND_SCATTER]) -> type[SelectAndScatterInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SEND]) -> type[SendInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SEND_DONE]) -> type[SendDoneInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SET_DIMENSION_SIZE]) -> type[SetDimensionSizeInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SHIFT_LEFT]) -> type[ShiftLeftInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SHIFT_RIGHT_ARITHMETIC]) -> type[ShiftRightArithmeticInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SHIFT_RIGHT_LOGICAL]) -> type[ShiftRightLogicalInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SIGN]) -> type[SignInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SINE]) -> type[SineInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SINH]) -> type[SinhInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SLICE]) -> type[SliceInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SORT]) -> type[SortInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SQRT]) -> type[SqrtInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.STOCHASTIC_CONVERT]) -> type[StochasticConvertInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.SUBTRACT]) -> type[SubtractInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.TAN]) -> type[TanInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.TANH]) -> type[TanhInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.TOPK]) -> type[TopkInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.TRANSPOSE]) -> type[TransposeInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.TRIANGULAR_SOLVE]) -> type[TriangularSolveInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.TUPLE]) -> type[TupleInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.WHILE]) -> type[WhileInstr]: ...
@overload
def opcode_to_instr(opcode: Literal[Opcode.XOR]) -> type[XorInstr]: ...
@overload
def opcode_to_instr(opcode: Opcode) -> type[HloInstr]: ...
def opcode_to_instr(opcode: Opcode) -> type[HloInstr]:
    """Return the subclass for an opcode, or base HloInstr if unknown."""
    return OPCODE_CLASS_MAP.get(opcode, HloInstr)


__all__ = [
    "OPCODE_CLASS_MAP",
    "AbsInstr",
    "AcosInstr",
    "AcoshInstr",
    "AddDependencyInstr",
    "AddInstr",
    "AfterAllInstr",
    "AllGatherDoneInstr",
    "AllGatherInstr",
    "AllGatherStartInstr",
    "AllReduceDoneInstr",
    "AllReduceInstr",
    "AllReduceStartInstr",
    "AllToAllInstr",
    "AndInstr",
    "AsinInstr",
    "AsinhInstr",
    "AsyncDoneInstr",
    "AsyncInstr",
    "AsyncStartInstr",
    "AsyncUpdateInstr",
    "Atan2Instr",
    "AtanhInstr",
    "BatchNormGradInstr",
    "BatchNormInferenceInstr",
    "BatchNormTrainingInstr",
    "BitcastConvertInstr",
    "BitcastInstr",
    "BroadcastInstr",
    "CallInstr",
    "CbrtInstr",
    "CeilInstr",
    "CholeskyInstr",
    "ClampInstr",
    "CollectiveBroadcastInstr",
    "CollectiveInstr",
    "CollectivePermuteDoneInstr",
    "CollectivePermuteInstr",
    "CollectivePermuteStartInstr",
    "CompareInstr",
    "ComplexInstr",
    "ConcatenateInstr",
    "ConditionalInstr",
    "ConstantInstr",
    "ControlFlowInstr",
    "ConvertInstr",
    "ConvolutionInstr",
    "CopyDoneInstr",
    "CopyInstr",
    "CopyStartInstr",
    "CoshInstr",
    "CosineInstr",
    "CountLeadingZerosInstr",
    "CreationInstr",
    "CustomCallInstr",
    "DataMovementInstr",
    "DivideInstr",
    "DomainInstr",
    "DotInstr",
    "DynamicReshapeInstr",
    "DynamicSliceInstr",
    "DynamicUpdateSliceInstr",
    "ElementwiseBinaryInstr",
    "ElementwiseTernaryInstr",
    "ElementwiseUnaryInstr",
    "ErfInstr",
    "ExponentialInstr",
    "ExponentialMinusOneInstr",
    "FftInstr",
    "FloorInstr",
    "FusionInstr",
    "GatherInstr",
    "GetDimensionSizeInstr",
    "GetTupleElementInstr",
    "ImagInstr",
    "InfeedInstr",
    "IotaInstr",
    "IsFiniteInstr",
    "LinearAlgebraInstr",
    "LogInstr",
    "LogPlusOneInstr",
    "LogisticInstr",
    "MapInstr",
    "MaximumInstr",
    "MinimumInstr",
    "MultiplyInstr",
    "NegateInstr",
    "NormalizationInstr",
    "NotInstr",
    "OptBarrierInstr",
    "OrInstr",
    "OutfeedInstr",
    "PadInstr",
    "ParameterInstr",
    "PartitionIdInstr",
    "PopcntInstr",
    "PowerInstr",
    "RaggedAllToAllInstr",
    "RaggedDotInstr",
    "RealInstr",
    "RecvDoneInstr",
    "RecvInstr",
    "ReduceInstr",
    "ReducePrecisionInstr",
    "ReduceScatterInstr",
    "ReduceWindowInstr",
    "ReductionInstr",
    "RemainderInstr",
    "ReplicaIdInstr",
    "ReshapeInstr",
    "ReverseInstr",
    "RngBitGeneratorInstr",
    "RngGetAndUpdateStateInstr",
    "RngInstr",
    "RoundNearestAfzInstr",
    "RoundNearestEvenInstr",
    "RsqrtInstr",
    "ScaledDotInstr",
    "ScanInstr",
    "ScatterInstr",
    "SelectAndScatterInstr",
    "SelectInstr",
    "SendDoneInstr",
    "SendInstr",
    "SetDimensionSizeInstr",
    "ShiftLeftInstr",
    "ShiftRightArithmeticInstr",
    "ShiftRightLogicalInstr",
    "SignInstr",
    "SineInstr",
    "SinhInstr",
    "SliceInstr",
    "SortInstr",
    "SqrtInstr",
    "StochasticConvertInstr",
    "SubtractInstr",
    "SystemInstr",
    "TanInstr",
    "TanhInstr",
    "TopkInstr",
    "TransposeInstr",
    "TriangularSolveInstr",
    "TupleInstr",
    "WhileInstr",
    "XorInstr",
    "opcode_to_instr",
]
