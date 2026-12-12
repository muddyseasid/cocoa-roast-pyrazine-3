"""Exponential-decay gradient accumulator with L2 clipping and epoch fencing."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import List, Sequence, Tuple

from cocoa_roast_pyrazine.alkali_shard_merge.contracts import GRAD_DIM, MergedShardReduction
from cocoa_roast_pyrazine.alkali_shard_merge.service import reduce_pairwise_decimal
from cocoa_roast_pyrazine.aroma_grad_step.contracts import (
    AromaStepConfig,
    AromaStepResult,
    EpochFenceError,
    GradTuple,
    GradientStepState,
    StagedMicroGrad,
)

DEFAULT_INITIAL_WEIGHTS: GradTuple = (
    Decimal("-1.250000000000"),
    Decimal("0.600000000000"),
    Decimal("1.800000000000"),
    Decimal("0.950000000000"),
    Decimal("42.000000000000"),
)
ZERO_VECTOR: GradTuple = (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"))


def l2_norm_decimal(vector: Sequence[Decimal], precision: int = 28) -> Decimal:
    """Compute exact L2 norm of a Decimal vector."""
    with localcontext() as ctx:
        ctx.prec = precision
        sq_sum = reduce_pairwise_decimal([val * val for val in vector], precision=precision)
        return Decimal("0") if sq_sum <= Decimal("0") else sq_sum.sqrt()


def clip_l2_decimal(
    vector: GradTuple, max_norm: Decimal, precision: int = 28
) -> Tuple[GradTuple, Decimal, Decimal, bool]:
    """Clip a 5D gradient vector by its L2 norm if it exceeds max_norm."""
    with localcontext() as ctx:
        ctx.prec = precision
        norm = l2_norm_decimal(vector, precision=precision)
        if max_norm <= Decimal("0") or norm <= max_norm or norm == Decimal("0"):
            return vector, norm, norm, False
        ratio = max_norm / norm
        clipped: GradTuple = tuple(vector[i] * ratio for i in range(GRAD_DIM))  # type: ignore[assignment]
        return clipped, norm, l2_norm_decimal(clipped, precision=precision), True


class AromaGradStepper:
    """Manages staged micro-batch gradients and exponential-decay weight steps."""

    def __init__(
        self,
        config: AromaStepConfig | None = None,
        initial_weights: GradTuple | None = None,
        initial_epoch: int = 0,
    ) -> None:
        self._config = config or AromaStepConfig()
        if not (Decimal("0") <= self._config.decay_beta < Decimal("1")):
            raise ValueError("decay_beta must satisfy 0 <= decay_beta < 1")
        if self._config.learning_rate <= Decimal("0"):
            raise ValueError("learning_rate must be positive")
        self._recipe_epoch = int(initial_epoch)
        self._weights: GradTuple = initial_weights or DEFAULT_INITIAL_WEIGHTS
        self._velocity: GradTuple = ZERO_VECTOR
        self._step_count = 0
        self._staged: List[StagedMicroGrad] = []

    @property
    def recipe_epoch(self) -> int:
        return self._recipe_epoch

    @property
    def weights(self) -> GradTuple:
        return self._weights

    @property
    def velocity(self) -> GradTuple:
        return self._velocity

    @property
    def staged_count(self) -> int:
        return len(self._staged)

    def snapshot_state(self) -> GradientStepState:
        """Return immutable snapshot of current committed state."""
        return GradientStepState(
            self._recipe_epoch, self._weights, self._velocity, self._step_count, len(self._staged)
        )

    def stage_reduction(self, stage_id: str, reduction: MergedShardReduction) -> StagedMicroGrad:
        """Stage a merged micro-batch reduction after verifying recipe-epoch fence."""
        if reduction.recipe_epoch != self._recipe_epoch:
            raise EpochFenceError(
                f"stale micro-grad rejected: epoch {reduction.recipe_epoch} != active {self._recipe_epoch}"
            )
        entry = StagedMicroGrad(
            stage_id, reduction.recipe_epoch, reduction.sample_count, reduction.grad_sum, reduction.canonical_digest
        )
        self._staged.append(entry)
        return entry

    def commit_staged(self, expected_epoch: int | None = None) -> AromaStepResult:
        """Combine all staged micro-gradients via balanced pairwise sum and apply step."""
        target = self._recipe_epoch if expected_epoch is None else int(expected_epoch)
        if target != self._recipe_epoch:
            raise EpochFenceError(f"commit epoch mismatch: expected {target}, active {self._recipe_epoch}")
        if not self._staged:
            raise ValueError("no staged micro-gradients available to commit")

        total_samples = sum(item.sample_count for item in self._staged)
        if total_samples <= 0:
            self._staged.clear()
            return self._apply_mean_gradient(ZERO_VECTOR, 0)

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            cols = [
                self._quantize(
                    reduce_pairwise_decimal([s.grad_sum[d] for s in self._staged], self._config.decimal_precision)
                    / Decimal(total_samples)
                )
                for d in range(GRAD_DIM)
            ]
            mean_grad: GradTuple = (cols[0], cols[1], cols[2], cols[3], cols[4])

        self._staged.clear()
        return self._apply_mean_gradient(mean_grad, total_samples)

    def apply_reduction(self, reduction: MergedShardReduction) -> AromaStepResult:
        """Apply a complete merged shard reduction directly in a single epoch step."""
        if reduction.recipe_epoch != self._recipe_epoch:
            raise EpochFenceError(
                f"stale reduction rejected: epoch {reduction.recipe_epoch} != active {self._recipe_epoch}"
            )
        self._staged.clear()
        return self._apply_mean_gradient(reduction.grad_mean, reduction.sample_count)

    def reset_to_epoch(
        self,
        target_epoch: int,
        weights: Sequence[Decimal | str],
        velocity: Sequence[Decimal | str],
        step_count: int = 0,
    ) -> GradientStepState:
        """Atomically wipe all staged gradients and restore committed epoch state."""
        if len(weights) != GRAD_DIM or len(velocity) != GRAD_DIM:
            raise ValueError(f"weights and velocity must have length {GRAD_DIM}")
        self._staged.clear()
        self._recipe_epoch = int(target_epoch)
        self._weights = tuple(self._quantize(Decimal(str(v))) for v in weights)  # type: ignore[assignment]
        self._velocity = tuple(self._quantize(Decimal(str(v))) for v in velocity)  # type: ignore[assignment]
        self._step_count = int(step_count)
        return self.snapshot_state()

    def _apply_mean_gradient(self, mean_grad: GradTuple, sample_count: int) -> AromaStepResult:
        weights_before, from_epoch = self._weights, self._recipe_epoch
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            reg_grad: GradTuple = tuple(  # type: ignore[assignment]
                mean_grad[d] + (self._config.l2_weight_decay * weights_before[d] if d < GRAD_DIM - 1 else Decimal("0"))
                for d in range(GRAD_DIM)
            )
            beta, one_minus = self._config.decay_beta, Decimal("1") - self._config.decay_beta
            raw_vel: GradTuple = tuple(  # type: ignore[assignment]
                beta * self._velocity[d] + one_minus * reg_grad[d] for d in range(GRAD_DIM)
            )
            clipped_vel, raw_norm, clipped_norm, was_clipped = clip_l2_decimal(
                raw_vel, self._config.max_grad_norm, self._config.decimal_precision
            )
            quant_vel: GradTuple = tuple(self._quantize(clipped_vel[d]) for d in range(GRAD_DIM))  # type: ignore[assignment]
            next_weights: GradTuple = tuple(  # type: ignore[assignment]
                self._quantize(weights_before[d] - self._config.learning_rate * quant_vel[d]) for d in range(GRAD_DIM)
            )

        self._velocity, self._weights = quant_vel, next_weights
        self._recipe_epoch = from_epoch + 1
        self._step_count += 1
        return AromaStepResult(
            from_epoch, self._recipe_epoch, sample_count,
            self._quantize(raw_norm), self._quantize(clipped_norm), was_clipped,
            weights_before, self._weights, self._velocity, mean_grad,
        )

    def _quantize(self, value: Decimal) -> Decimal:
        return value.quantize(self._config.quantize_exponent, rounding=ROUND_HALF_EVEN)
