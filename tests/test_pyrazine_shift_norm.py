"""Unit tests for Winsorized-anchor shift-invariant normalization."""

from __future__ import annotations

from decimal import Decimal
import unittest

from cocoa_roast_pyrazine.nibs_roast_slice import (
    CanonicalRoastKey,
    CleanedRoastSample,
)
from cocoa_roast_pyrazine.pyrazine_shift_norm import (
    PyrazineShiftNormalizer,
    ShiftNormConfig,
    compute_winsorized_moments,
)


class TestPyrazineShiftNorm(unittest.TestCase):
    """Verify shift invariance, Winsorized outlier resistance, guards, and rollback reset."""

    def _sample(self, seq: int, temp_c: float, origin: str = "ghana_forastero", k2co3: float = 2.2) -> CleanedRoastSample:
        return CleanedRoastSample(
            key=CanonicalRoastKey("POT-A1", origin, seq),
            lot_id="LOT-01",
            event_ts=float(100 + seq),
            k2co3_pct=k2co3,
            moisture_pct=6.0 + seq * 0.1,
            pot_temp_c=temp_c,
            dwell_sec=1000.0 + seq * 10.0,
            pyrazine_ppm=45.0,
        )

    def test_large_offset_shift_invariance_avoids_catastrophic_cancellation(self) -> None:
        base_vals = [Decimal("130.1"), Decimal("131.4"), Decimal("132.7"), Decimal("133.2"), Decimal("134.8")]
        shift = Decimal("1000000000000")
        shifted_vals = [v + shift for v in base_vals]

        m_base = compute_winsorized_moments("pot_temp_c", base_vals)
        m_shift = compute_winsorized_moments("pot_temp_c", shifted_vals)

        self.assertEqual(m_base.variance, m_shift.variance)
        self.assertEqual(m_base.scale, m_shift.scale)
        self.assertEqual(m_shift.effective_mean() - m_base.effective_mean(), shift)

    def test_winsorized_anchor_resists_extreme_single_tail_spike(self) -> None:
        clean = [130.0, 131.0, 132.0, 133.0, 134.0, 135.0, 136.0, 137.0, 138.0, 139.0]
        spiked = clean[:-1] + [9999.0]
        cfg = ShiftNormConfig(winsor_fraction=0.10)
        m_clean = compute_winsorized_moments("pot_temp_c", clean, cfg)
        m_spiked = compute_winsorized_moments("pot_temp_c", spiked, cfg)
        self.assertLess(abs(m_spiked.winsor_anchor - m_clean.winsor_anchor), Decimal("0.2"))

    def test_zero_variance_guard_prevents_division_by_zero(self) -> None:
        samples = [self._sample(i, temp_c=135.0, k2co3=2.5) for i in range(1, 6)]
        norm = PyrazineShiftNormalizer(initial_epoch=0)
        profile = norm.fit_origin_profile("ghana_forastero", samples)
        self.assertTrue(profile.moments["pot_temp_c"].zero_variance_guarded)
        self.assertEqual(profile.moments["pot_temp_c"].scale, Decimal("1"))
        out = norm.normalize_sample(samples[0])
        self.assertEqual(out.features[0], Decimal("0"))
        self.assertEqual(out.features[2], Decimal("0"))

    def test_empty_origin_guard_returns_neutral_profile(self) -> None:
        samples = [self._sample(1, temp_c=131.0, origin="ghana_forastero")]
        norm = PyrazineShiftNormalizer(initial_epoch=0)
        empty_prof = norm.fit_origin_profile("peru_trinitario", samples)
        self.assertEqual(empty_prof.sample_count, 0)
        self.assertTrue(empty_prof.moments["pot_temp_c"].empty_origin_guarded)
        self.assertEqual(empty_prof.moments["pot_temp_c"].scale, Decimal("1"))

    def test_normalized_z_scores_identical_under_high_baseline_offset(self) -> None:
        base_temps = [128.0, 130.0, 132.0, 134.0, 136.0]
        offset = 1e9
        s_base = [self._sample(i, t) for i, t in enumerate(base_temps, start=1)]
        s_off = [self._sample(i, t + offset) for i, t in enumerate(base_temps, start=1)]

        n1, n2 = PyrazineShiftNormalizer(initial_epoch=0), PyrazineShiftNormalizer(initial_epoch=0)
        n1.fit_all_origins(s_base)
        n2.fit_all_origins(s_off)
        out1 = n1.normalize_batch(s_base)
        out2 = n2.normalize_batch(s_off)
        for a, b in zip(out1, out2):
            self.assertEqual(a.features[2].quantize(Decimal("1E-12")), b.features[2].quantize(Decimal("1E-12")))

    def test_epoch_fence_rejects_stale_fit_and_normalize(self) -> None:
        norm = PyrazineShiftNormalizer(initial_epoch=2)
        sample = self._sample(1, 132.0)
        with self.assertRaises(ValueError):
            norm.fit_origin_profile("ghana_forastero", [sample], recipe_epoch=1)
        with self.assertRaises(ValueError):
            norm.normalize_sample(sample, recipe_epoch=1)

    def test_snapshot_and_reset_to_epoch_restores_prior_profiles(self) -> None:
        norm = PyrazineShiftNormalizer(initial_epoch=0)
        snap0 = norm.snapshot_state()
        norm.fit_all_origins([self._sample(1, 131.0), self._sample(2, 135.0)], recipe_epoch=0)
        norm.advance_epoch(1)
        self.assertIsNotNone(norm.get_profile("ghana_forastero"))

        norm.reset_to_epoch(0, snap0)
        self.assertEqual(norm.recipe_epoch, 0)
        self.assertIsNone(norm.get_profile("ghana_forastero"))


if __name__ == "__main__":
    unittest.main()
