"""Winsorized-anchor shift-invariant normalization service."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Dict, List, Mapping, Sequence, Tuple

from cocoa_roast_pyrazine.nibs_roast_slice.contracts import CleanedRoastSample
from cocoa_roast_pyrazine.pyrazine_shift_norm.contracts import (
    FEATURE_NAMES,
    NormalizedRoastSample,
    OriginFeatureMoments,
    OriginScalingProfile,
    ShiftNormConfig,
)

DEFAULT_ANCHORS: Dict[str, Tuple[Decimal, Decimal]] = {
    "k2co3_pct": (Decimal("2.20"), Decimal("0.85")),
    "moisture_pct": (Decimal("6.50"), Decimal("2.00")),
    "pot_temp_c": (Decimal("132.00"), Decimal("10.00")),
    "dwell_sec": (Decimal("1100.00"), Decimal("240.00")),
}


def _to_decimal(value: float | Decimal | str) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _pairwise_decimal_sum(values: Sequence[Decimal], precision: int) -> Decimal:
    """Balanced pairwise summation in high-precision Decimal."""
    if not values:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = precision
        level = list(values)
        while len(level) > 1:
            nxt: List[Decimal] = []
            for idx in range(0, len(level) - 1, 2):
                nxt.append(level[idx] + level[idx + 1])
            if len(level) % 2 == 1:
                nxt.append(level[-1])
            level = nxt
        return level[0]


def compute_winsorized_moments(
    feature_name: str,
    values: Sequence[float | Decimal],
    config: ShiftNormConfig | None = None,
) -> OriginFeatureMoments:
    """Compute shift-invariant feature moments anchored by a Winsorized center."""
    cfg = config or ShiftNormConfig()
    count = len(values)
    if count == 0:
        return OriginFeatureMoments(
            feature_name=feature_name,
            sample_count=0,
            winsor_anchor=Decimal("0"),
            mean_offset=Decimal("0"),
            variance=Decimal("0"),
            scale=Decimal("1"),
            zero_variance_guarded=True,
            empty_origin_guarded=True,
        )

    with localcontext() as ctx:
        ctx.prec = cfg.decimal_precision
        dec_vals = sorted(_to_decimal(v) for v in values)
        trim_k = int(count * cfg.winsor_fraction)
        if trim_k * 2 >= count:
            trim_k = 0
        low_cap, high_cap = dec_vals[trim_k], dec_vals[count - 1 - trim_k]
        pivot = dec_vals[count // 2]
        winsor_deltas = [
            (low_cap if v < low_cap else (high_cap if v > high_cap else v)) - pivot
            for v in dec_vals
        ]
        winsor_anchor = pivot + _pairwise_decimal_sum(winsor_deltas, cfg.decimal_precision) / Decimal(count)
        shifted = [v - winsor_anchor for v in dec_vals]
        mean_offset = _pairwise_decimal_sum(shifted, cfg.decimal_precision) / Decimal(count)
        sq_devs = [(u - mean_offset) * (u - mean_offset) for u in shifted]
        variance = max(Decimal("0"), _pairwise_decimal_sum(sq_devs, cfg.decimal_precision) / Decimal(count))
        std_dev = variance.sqrt()
        zero_guarded = std_dev <= cfg.min_scale_floor
        return OriginFeatureMoments(
            feature_name=feature_name,
            sample_count=count,
            winsor_anchor=winsor_anchor,
            mean_offset=mean_offset,
            variance=variance,
            scale=Decimal("1") if zero_guarded else std_dev,
            zero_variance_guarded=zero_guarded,
            empty_origin_guarded=False,
        )


class PyrazineShiftNormalizer:
    """Epoch-fenced feature normalizer using Winsorized-anchor shift invariance."""

    def __init__(self, config: ShiftNormConfig | None = None, initial_epoch: int = 0) -> None:
        self._config = config or ShiftNormConfig()
        self._recipe_epoch = int(initial_epoch)
        self._profiles: Dict[str, OriginScalingProfile] = {}

    @property
    def recipe_epoch(self) -> int:
        return self._recipe_epoch

    @property
    def config(self) -> ShiftNormConfig:
        return self._config

    def fit_origin_profile(
        self,
        bean_origin: str,
        samples: Sequence[CleanedRoastSample],
        recipe_epoch: int | None = None,
    ) -> OriginScalingProfile:
        """Fit a shift-invariant Winsorized profile for a bean origin."""
        origin = bean_origin.strip().lower()
        target_epoch = self._recipe_epoch if recipe_epoch is None else int(recipe_epoch)
        if target_epoch != self._recipe_epoch:
            raise ValueError(f"epoch fence mismatch: expected {self._recipe_epoch}, got {target_epoch}")
        origin_samples = [s for s in samples if s.key.bean_origin == origin]
        moments = {
            feat: compute_winsorized_moments(feat, [getattr(s, feat) for s in origin_samples], self._config)
            for feat in FEATURE_NAMES
        }
        profile = OriginScalingProfile(origin, self._recipe_epoch, len(origin_samples), moments)
        self._profiles[origin] = profile
        return profile

    def fit_all_origins(
        self, samples: Sequence[CleanedRoastSample], recipe_epoch: int | None = None
    ) -> Dict[str, OriginScalingProfile]:
        """Fit Winsorized profiles for every distinct bean origin present in samples."""
        origins = sorted({s.key.bean_origin for s in samples})
        return {o: self.fit_origin_profile(o, samples, recipe_epoch=recipe_epoch) for o in origins}

    def get_profile(self, bean_origin: str) -> OriginScalingProfile | None:
        return self._profiles.get(bean_origin.strip().lower())

    def normalize_sample(
        self, sample: CleanedRoastSample, recipe_epoch: int | None = None
    ) -> NormalizedRoastSample:
        """Normalize a single sample deterministically against its origin profile."""
        target_epoch = self._recipe_epoch if recipe_epoch is None else int(recipe_epoch)
        if target_epoch != self._recipe_epoch:
            raise ValueError(f"epoch fence mismatch: expected {self._recipe_epoch}, got {target_epoch}")
        profile = self._profiles.get(sample.key.bean_origin)
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            norm_vals: List[Decimal] = []
            bound = self._config.z_clip_bound
            for feat in FEATURE_NAMES:
                raw_dec = _to_decimal(getattr(sample, feat))
                if profile is not None and feat in profile.moments and not profile.moments[feat].empty_origin_guarded:
                    mom = profile.moments[feat]
                    z_val = Decimal("0") if mom.zero_variance_guarded else ((raw_dec - mom.winsor_anchor) - mom.mean_offset) / mom.scale
                else:
                    default_anchor, default_scale = DEFAULT_ANCHORS[feat]
                    z_val = (raw_dec - default_anchor) / default_scale
                norm_vals.append(max(-bound, min(bound, z_val)))
            return NormalizedRoastSample(
                key=sample.key,
                lot_id=sample.lot_id,
                event_ts=sample.event_ts,
                recipe_epoch=self._recipe_epoch,
                features=(norm_vals[0], norm_vals[1], norm_vals[2], norm_vals[3]),
                target_pyrazine=_to_decimal(sample.pyrazine_ppm),
                raw_k2co3_pct=_to_decimal(sample.k2co3_pct),
                raw_pot_temp_c=_to_decimal(sample.pot_temp_c),
                raw_dwell_sec=_to_decimal(sample.dwell_sec),
            )

    def normalize_batch(
        self, samples: Sequence[CleanedRoastSample], recipe_epoch: int | None = None
    ) -> Tuple[NormalizedRoastSample, ...]:
        """Normalize a batch of cleaned samples in canonical key order."""
        return tuple(self.normalize_sample(s, recipe_epoch=recipe_epoch) for s in sorted(samples, key=lambda r: r.key))

    def snapshot_state(self) -> Dict[str, object]:
        """Export serializable epoch normalization state for ledger persistence."""
        return {
            "recipe_epoch": self._recipe_epoch,
            "profiles": {o: self._profiles[o].to_dict() for o in sorted(self._profiles)},
        }

    def advance_epoch(self, new_epoch: int) -> None:
        self._recipe_epoch = int(new_epoch)

    def reset_to_epoch(
        self, target_epoch: int, state_payload: Mapping[str, object] | None = None
    ) -> None:
        """Atomically fence and restore normalization profiles on version rollback."""
        self._recipe_epoch = int(target_epoch)
        self._profiles.clear()
        raw_profiles = state_payload.get("profiles") if isinstance(state_payload, Mapping) else None
        if not isinstance(raw_profiles, Mapping):
            return
        for origin, pdata in raw_profiles.items():
            if not isinstance(pdata, Mapping) or not isinstance(pdata.get("moments"), Mapping):
                continue
            restored = {
                str(fname): OriginFeatureMoments(
                    feature_name=str(m["feature_name"]),
                    sample_count=int(m["sample_count"]),
                    winsor_anchor=Decimal(str(m["winsor_anchor"])),
                    mean_offset=Decimal(str(m["mean_offset"])),
                    variance=Decimal(str(m["variance"])),
                    scale=Decimal(str(m["scale"])),
                    zero_variance_guarded=bool(m["zero_variance_guarded"]),
                    empty_origin_guarded=bool(m["empty_origin_guarded"]),
                )
                for fname, m in pdata["moments"].items()
                if isinstance(m, Mapping)
            }
            self._profiles[str(origin)] = OriginScalingProfile(
                str(pdata["bean_origin"]), self._recipe_epoch, int(pdata["sample_count"]), restored
            )
