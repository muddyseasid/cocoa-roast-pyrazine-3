"""Telemetry slicing, causal cutoff enforcement, and canonical sharding."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from cocoa_roast_pyrazine.nibs_roast_slice.contracts import (
    CanonicalRoastKey,
    CleanedRoastSample,
    RoastSlicePolicy,
    RoastSliceReport,
    RoastTelemetryRow,
    SliceRejection,
)


def build_canonical_key(row: RoastTelemetryRow) -> CanonicalRoastKey:
    """Normalize identifiers and construct a canonical shard key."""
    return CanonicalRoastKey(
        roaster_pot=row.roaster_pot.strip().upper(),
        bean_origin=row.bean_origin.strip().lower(),
        sample_seq=int(row.sample_seq),
    )


def partition_by_pot(
    samples: Sequence[CleanedRoastSample],
) -> Dict[str, Tuple[CleanedRoastSample, ...]]:
    """Group cleaned samples deterministically by roaster pot in canonical order."""
    grouped: Dict[str, List[CleanedRoastSample]] = {}
    for item in sorted(samples, key=lambda rec: rec.key):
        grouped.setdefault(item.key.roaster_pot, []).append(item)
    return {pot: tuple(grouped[pot]) for pot in sorted(grouped)}


class NibsRoastSlicer:
    """Filters raw cocoa nibs roast telemetry into causally clean canonical slices."""

    def __init__(self, policy: RoastSlicePolicy) -> None:
        if not math.isfinite(policy.cutoff_ts):
            raise ValueError("cutoff_ts must be a finite timestamp")
        self._policy = policy

    @property
    def policy(self) -> RoastSlicePolicy:
        return self._policy

    def with_cutoff(self, cutoff_ts: float) -> "NibsRoastSlicer":
        """Create a new slicer instance with an updated causal cutoff."""
        p = self._policy
        return NibsRoastSlicer(
            RoastSlicePolicy(
                cutoff_ts=cutoff_ts,
                min_k2co3_pct=p.min_k2co3_pct,
                max_k2co3_pct=p.max_k2co3_pct,
                min_moisture_pct=p.min_moisture_pct,
                max_moisture_pct=p.max_moisture_pct,
                min_dwell_sec=p.min_dwell_sec,
                max_dwell_sec=p.max_dwell_sec,
                deduplicate_keys=p.deduplicate_keys,
            )
        )

    def slice_batch(self, rows: Iterable[RoastTelemetryRow]) -> RoastSliceReport:
        """Validate, filter, deduplicate, and canonically sort telemetry rows."""
        accepted_map: Dict[CanonicalRoastKey, CleanedRoastSample] = {}
        accepted_list: List[CleanedRoastSample] = []
        rejections: List[SliceRejection] = []
        padding_dropped = causal_dropped = sentinel_dropped = duplicate_dropped = 0

        for row in rows:
            hint = f"{row.roaster_pot}:{row.bean_origin}:{row.sample_seq}"
            safe_ts = row.event_ts if math.isfinite(row.event_ts) else -1.0
            if row.is_padding:
                padding_dropped += 1
                rejections.append(SliceRejection(hint, "padding_slot", safe_ts))
                continue
            if not row.roaster_pot.strip() or not row.bean_origin.strip():
                sentinel_dropped += 1
                rejections.append(SliceRejection(hint, "empty_pot_or_origin", safe_ts))
                continue
            if not self._all_numeric_finite(row):
                sentinel_dropped += 1
                rejections.append(SliceRejection(hint, "non_finite_sentinel", safe_ts))
                continue
            if row.event_ts > self._policy.cutoff_ts:
                causal_dropped += 1
                rejections.append(SliceRejection(hint, "future_window_leakage", row.event_ts))
                continue
            bound_err = self._check_physical_bounds(row)
            if bound_err is not None:
                sentinel_dropped += 1
                rejections.append(SliceRejection(hint, bound_err, row.event_ts))
                continue

            key = build_canonical_key(row)
            cleaned = CleanedRoastSample(
                key=key,
                lot_id=row.lot_id.strip() or "LOT-001",
                event_ts=float(row.event_ts),
                k2co3_pct=float(row.k2co3_pct),
                moisture_pct=float(row.moisture_pct),
                pot_temp_c=float(row.pot_temp_c),
                dwell_sec=float(row.dwell_sec),
                pyrazine_ppm=float(row.pyrazine_ppm),
            )
            if self._policy.deduplicate_keys:
                if key in accepted_map:
                    duplicate_dropped += 1
                    rejections.append(SliceRejection(key.as_string(), "duplicate_canonical_key", row.event_ts))
                    continue
                accepted_map[key] = cleaned
            else:
                accepted_list.append(cleaned)

        ordered = (
            tuple(accepted_map[k] for k in sorted(accepted_map))
            if self._policy.deduplicate_keys
            else tuple(sorted(accepted_list, key=lambda rec: rec.key))
        )
        pot_counts: Dict[str, int] = {}
        for item in ordered:
            pot_counts[item.key.roaster_pot] = pot_counts.get(item.key.roaster_pot, 0) + 1

        return RoastSliceReport(
            accepted=ordered,
            rejections=tuple(rejections),
            padding_dropped=padding_dropped,
            causal_dropped=causal_dropped,
            sentinel_dropped=sentinel_dropped,
            duplicate_dropped=duplicate_dropped,
            pot_counts=pot_counts,
        )

    def build_micro_batches(
        self, samples: Sequence[CleanedRoastSample], batch_size: int
    ) -> Tuple[Tuple[CleanedRoastSample, ...], ...]:
        """Partition ordered samples into deterministic fixed-size micro-batches."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        ordered = tuple(sorted(samples, key=lambda rec: rec.key))
        return tuple(ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size))

    def filter_for_origin(
        self, samples: Sequence[CleanedRoastSample], bean_origin: str
    ) -> Tuple[CleanedRoastSample, ...]:
        """Select samples for a single bean origin in canonical key order."""
        target = bean_origin.strip().lower()
        return tuple(s for s in sorted(samples, key=lambda r: r.key) if s.key.bean_origin == target)

    def parse_raw_payload(
        self, records: Sequence[Mapping[str, object]], default_lot_id: str = "LOT-001"
    ) -> Tuple[RoastTelemetryRow, ...]:
        """Parse JSON-compatible dictionaries into typed telemetry rows."""
        return tuple(
            RoastTelemetryRow(
                roaster_pot=str(rec.get("roaster_pot", "")),
                bean_origin=str(rec.get("bean_origin", "")),
                sample_seq=int(rec.get("sample_seq", idx)),
                event_ts=float(rec.get("event_ts", 0.0)),
                k2co3_pct=float(rec.get("k2co3_pct", 0.0)),
                moisture_pct=float(rec.get("moisture_pct", 0.0)),
                pot_temp_c=float(rec.get("pot_temp_c", 0.0)),
                dwell_sec=float(rec.get("dwell_sec", 0.0)),
                pyrazine_ppm=float(rec.get("pyrazine_ppm", 0.0)),
                lot_id=str(rec.get("lot_id", default_lot_id)),
                is_padding=bool(rec.get("is_padding", False)),
            )
            for idx, rec in enumerate(records)
        )

    def _all_numeric_finite(self, row: RoastTelemetryRow) -> bool:
        vals = (row.event_ts, row.k2co3_pct, row.moisture_pct, row.pot_temp_c, row.dwell_sec, row.pyrazine_ppm)
        return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)

    def _check_physical_bounds(self, row: RoastTelemetryRow) -> str | None:
        p = self._policy
        if not (p.min_k2co3_pct <= row.k2co3_pct <= p.max_k2co3_pct):
            return "k2co3_out_of_bounds"
        if not (p.min_moisture_pct <= row.moisture_pct <= p.max_moisture_pct):
            return "moisture_out_of_bounds"
        if not (p.min_dwell_sec <= row.dwell_sec <= p.max_dwell_sec):
            return "dwell_out_of_bounds"
        if row.pyrazine_ppm < 0.0:
            return "negative_pyrazine_sentinel"
        return None
