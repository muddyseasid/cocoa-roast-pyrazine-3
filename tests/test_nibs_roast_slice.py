"""Unit tests for multi-pot cocoa nibs alkalizing & roasting telemetry slicing."""

from __future__ import annotations

import math
import unittest

from cocoa_roast_pyrazine.nibs_roast_slice import (
    NibsRoastSlicer,
    RoastSlicePolicy,
    RoastTelemetryRow,
    build_canonical_key,
    partition_by_pot,
)


class TestNibsRoastSlice(unittest.TestCase):
    """Verify causal cutoff, padding/sentinel filtering, and canonical sharding."""

    def _row(self, pot: str = "POT-A1", origin: str = "ghana_forastero", seq: int = 1, ts: float = 100.0, **kw) -> RoastTelemetryRow:
        defaults = dict(
            k2co3_pct=2.2, moisture_pct=6.1, pot_temp_c=133.5, dwell_sec=1050.0,
            pyrazine_ppm=44.2, lot_id="LOT-01", is_padding=False,
        )
        defaults.update(kw)
        return RoastTelemetryRow(pot, origin, seq, ts, **defaults)

    def test_causal_cutoff_blocks_future_window_leakage(self) -> None:
        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=200.0))
        rows = [self._row(seq=1, ts=199.5), self._row(seq=2, ts=200.0), self._row(seq=3, ts=200.1)]
        report = slicer.slice_batch(rows)
        self.assertEqual(len(report.accepted), 2)
        self.assertEqual(report.causal_dropped, 1)
        self.assertEqual(report.rejections[0].reason, "future_window_leakage")

    def test_padding_and_empty_pot_slots_are_isolated(self) -> None:
        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=500.0))
        rows = [
            self._row(seq=1, is_padding=False),
            self._row(pot="POT-PAD", seq=2, is_padding=True),
            self._row(pot="   ", seq=3, is_padding=False),
        ]
        report = slicer.slice_batch(rows)
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.padding_dropped, 1)
        self.assertEqual(report.sentinel_dropped, 1)

    def test_non_finite_and_out_of_bound_sentinels_rejected(self) -> None:
        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=500.0))
        rows = [
            self._row(seq=1, pot_temp_c=math.nan),
            self._row(seq=2, k2co3_pct=math.inf),
            self._row(seq=3, moisture_pct=-1.0),
            self._row(seq=4, pyrazine_ppm=-0.5),
            self._row(seq=5, k2co3_pct=2.4),
        ]
        report = slicer.slice_batch(rows)
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.sentinel_dropped, 4)
        self.assertEqual(report.accepted[0].key.sample_seq, 5)

    def test_canonical_sorting_and_deduplication_invariant_to_input_order(self) -> None:
        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=500.0))
        rows = [
            self._row(pot="pot-b2", origin="Ecuador_Arriba", seq=5),
            self._row(pot="POT-A1", origin="ghana_forastero", seq=2),
            self._row(pot="POT-A1", origin="GHANA_FORASTERO", seq=2),
            self._row(pot="POT-A1", origin="ghana_forastero", seq=1),
        ]
        report = slicer.slice_batch(rows)
        self.assertEqual(report.duplicate_dropped, 1)
        keys = [s.key.as_tuple() for s in report.accepted]
        self.assertEqual(
            keys,
            [
                ("POT-A1", "ghana_forastero", 1),
                ("POT-A1", "ghana_forastero", 2),
                ("POT-B2", "ecuador_arriba", 5),
            ],
        )

    def test_partition_by_pot_and_micro_batch_slicing(self) -> None:
        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=500.0))
        rows = [
            self._row(pot="POT-B2", seq=2),
            self._row(pot="POT-A1", seq=1),
            self._row(pot="POT-B2", seq=3),
            self._row(pot="POT-A1", seq=4),
        ]
        cleaned = slicer.slice_batch(rows).accepted
        grouped = partition_by_pot(cleaned)
        self.assertEqual(list(grouped.keys()), ["POT-A1", "POT-B2"])
        self.assertEqual(len(grouped["POT-A1"]), 2)
        batches = slicer.build_micro_batches(cleaned, batch_size=2)
        self.assertEqual(len(batches), 2)
        self.assertEqual(len(batches[0]), 2)

    def test_parse_raw_payload_and_with_cutoff(self) -> None:
        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=150.0))
        raw = [
            {"roaster_pot": "pot-c3", "bean_origin": "Madagascar_Criollo", "sample_seq": 7, "event_ts": 180.0, "k2co3_pct": 2.1, "moisture_pct": 5.5, "pot_temp_c": 131.0, "dwell_sec": 980.0, "pyrazine_ppm": 47.0}
        ]
        parsed = slicer.parse_raw_payload(raw, default_lot_id="LOT-RAW")
        self.assertEqual(build_canonical_key(parsed[0]).as_tuple(), ("POT-C3", "madagascar_criollo", 7))
        self.assertEqual(len(slicer.slice_batch(parsed).accepted), 0)
        relaxed = slicer.with_cutoff(200.0)
        self.assertEqual(len(relaxed.slice_batch(parsed).accepted), 1)

    def test_invalid_cutoff_or_batch_size_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=math.nan))
        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=100.0))
        with self.assertRaises(ValueError):
            slicer.build_micro_batches((), batch_size=0)


if __name__ == "__main__":
    unittest.main()
