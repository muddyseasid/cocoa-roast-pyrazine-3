"""Cross-batch astringency drift monitoring, stable confidence weights, and quarantine."""

from __future__ import annotations

import math
from statistics import median
from typing import Dict, List, Mapping, Sequence, Tuple

from cocoa_roast_pyrazine.alkali_shard_merge.contracts import MergedShardReduction
from cocoa_roast_pyrazine.astringent_gate.contracts import (
    AstringencyGateConfig,
    AstringencyGateDecision,
    GateEpochFenceError,
    PotConfidenceEntry,
)


def stable_confidence_weights(
    raw_scores: Mapping[str, float],
    temperature: float = 1.0,
) -> Dict[str, float]:
    """Compute overflow- and underflow-safe normalized confidence weights over sorted keys."""
    if not raw_scores:
        return {}
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be a finite positive float")

    ordered_keys = sorted(raw_scores)
    scaled: Dict[str, float] = {}
    for key in ordered_keys:
        val = float(raw_scores[key])
        if not math.isfinite(val):
            raise ValueError(f"non-finite score for key '{key}'")
        scaled[key] = val / temperature

    max_val = max(scaled.values())
    shifted_exp: Dict[str, float] = {}
    total = 0.0
    for key in ordered_keys:
        diff = scaled[key] - max_val
        # Clamp extreme negative differences cleanly to 0.0 without underflow warnings.
        weight = 0.0 if diff < -700.0 else math.exp(diff)
        shifted_exp[key] = weight
        total += weight

    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / float(len(ordered_keys))
        return {key: uniform for key in ordered_keys}

    return {key: shifted_exp[key] / total for key in ordered_keys}


class AstringentDriftGate:
    """Evaluates cross-batch astringency drift and quarantines outlier roaster pots."""

    def __init__(
        self,
        config: AstringencyGateConfig | None = None,
        initial_epoch: int = 0,
    ) -> None:
        self._config = config or AstringencyGateConfig()
        self._recipe_epoch = int(initial_epoch)
        self._history: List[float] = []
        self._quarantined: Dict[str, str] = {}
        self._last_decision: AstringencyGateDecision | None = None

    @property
    def recipe_epoch(self) -> int:
        """Return active recipe epoch fence."""
        return self._recipe_epoch

    @property
    def quarantined_pots(self) -> Tuple[str, ...]:
        """Return canonically sorted quarantined pot identifiers."""
        return tuple(sorted(self._quarantined))

    @property
    def last_decision(self) -> AstringencyGateDecision | None:
        """Return most recent gate decision if available."""
        return self._last_decision

    def evaluate_reduction(
        self,
        reduction: MergedShardReduction,
        advance_epoch_to: int | None = None,
    ) -> AstringencyGateDecision:
        """Monitor per-pot astringency, quarantine outliers, and score cross-batch drift."""
        if reduction.recipe_epoch != self._recipe_epoch:
            raise GateEpochFenceError(
                f"drift gate epoch mismatch: reduction epoch {reduction.recipe_epoch} != active {self._recipe_epoch}"
            )

        pot_metrics = reduction.pot_metrics
        if not pot_metrics:
            baseline = self._current_baseline(0.0)
            decision = AstringencyGateDecision(
                recipe_epoch=self._recipe_epoch,
                status="EMPTY",
                consensus_astringency=0.0,
                baseline_astringency=baseline,
                drift_delta=0.0,
                drift_alert=False,
                quarantined_pots=self.quarantined_pots,
                pot_entries={},
            )
            self._last_decision = decision
            if advance_epoch_to is not None:
                self._recipe_epoch = int(advance_epoch_to)
            return decision

        sorted_pots = sorted(pot_metrics)
        scores = {pot: float(pot_metrics[pot].mean_astringency) for pot in sorted_pots}
        med_score, robust_limit = self._compute_robust_upper_bound(scores)

        healthy_scores: Dict[str, float] = {}
        pot_quarantine_reasons: Dict[str, str] = {}

        for pot in sorted_pots:
            score = scores[pot]
            if score > self._config.hard_astringency_limit:
                reason = f"hard_limit_exceeded({score:.3f}>{self._config.hard_astringency_limit:.3f})"
                pot_quarantine_reasons[pot] = reason
                self._quarantined[pot] = reason
            elif len(sorted_pots) >= 3 and score > robust_limit:
                reason = f"robust_outlier({score:.3f}>{robust_limit:.3f},med={med_score:.3f})"
                pot_quarantine_reasons[pot] = reason
                self._quarantined[pot] = reason
            else:
                # Negative astringency -> higher confidence for cleaner, less astringent pots.
                healthy_scores[pot] = -score

        weights = stable_confidence_weights(
            healthy_scores,
            temperature=self._config.confidence_temperature,
        )

        pot_entries: Dict[str, PotConfidenceEntry] = {}
        for pot in sorted_pots:
            metric = pot_metrics[pot]
            is_quarantined = pot in pot_quarantine_reasons
            pot_entries[pot] = PotConfidenceEntry(
                roaster_pot=pot,
                mean_astringency=scores[pot],
                mean_target_pyrazine=float(metric.mean_target_pyrazine),
                quarantined=is_quarantined,
                quarantine_reason=pot_quarantine_reasons.get(pot, ""),
                confidence_weight=0.0 if is_quarantined else weights.get(pot, 0.0),
            )

        if healthy_scores:
            consensus = sum(
                scores[pot] * weights[pot] for pot in sorted(healthy_scores)
            )
        else:
            consensus = float(median(scores.values()))

        baseline = self._current_baseline(consensus)
        drift_delta = consensus - baseline
        drift_alert = drift_delta > self._config.drift_delta_limit

        self._history.append(consensus)
        if len(self._history) > self._config.history_window:
            self._history = self._history[-self._config.history_window :]

        if not healthy_scores:
            status = "ALL_POTS_QUARANTINED"
        elif drift_alert:
            status = "DRIFT_ALERT"
        elif pot_quarantine_reasons:
            status = "QUARANTINED_ISOLATED"
        else:
            status = "HEALTHY"

        decision = AstringencyGateDecision(
            recipe_epoch=self._recipe_epoch,
            status=status,
            consensus_astringency=consensus,
            baseline_astringency=baseline,
            drift_delta=drift_delta,
            drift_alert=drift_alert,
            quarantined_pots=tuple(sorted(self._quarantined)),
            pot_entries=pot_entries,
        )
        self._last_decision = decision
        if advance_epoch_to is not None:
            self._recipe_epoch = int(advance_epoch_to)
        return decision

    def snapshot_state(self) -> Dict[str, object]:
        """Export serializable drift history and quarantine map for ledger persistence."""
        return {
            "recipe_epoch": self._recipe_epoch,
            "history": [round(v, 10) for v in self._history],
            "quarantined": dict(sorted(self._quarantined.items())),
        }

    def reset_to_epoch(
        self,
        target_epoch: int,
        state_payload: Mapping[str, object] | None = None,
    ) -> None:
        """Atomically wipe rolled-back drift windows and quarantined pots."""
        self._recipe_epoch = int(target_epoch)
        self._history.clear()
        self._quarantined.clear()
        self._last_decision = None
        if not state_payload:
            return
        raw_history = state_payload.get("history")
        if isinstance(raw_history, Sequence) and not isinstance(raw_history, (str, bytes)):
            self._history = [float(item) for item in raw_history]
        raw_quarantined = state_payload.get("quarantined")
        if isinstance(raw_quarantined, Mapping):
            self._quarantined = {
                str(pot): str(reason) for pot, reason in raw_quarantined.items()
            }

    def _compute_robust_upper_bound(self, scores: Mapping[str, float]) -> Tuple[float, float]:
        vals = sorted(scores.values())
        med = float(median(vals))
        abs_devs = [abs(v - med) for v in vals]
        mad = float(median(abs_devs))
        eff_mad = max(mad, self._config.min_mad_floor)
        return med, med + self._config.robust_mad_multiplier * eff_mad

    def _current_baseline(self, fallback: float) -> float:
        if not self._history:
            return fallback
        return sum(self._history) / float(len(self._history))
