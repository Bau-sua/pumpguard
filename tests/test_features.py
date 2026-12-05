"""Invariants for the causal feature builder.

The important properties are: nothing looks into the future, baselines are
per asset, offline rows do not poison the statistics, and maintenance recency
is measured from the real event log.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pumpguard.features import (
    EQUIPMENT_COL,
    SENSOR_COLUMNS,
    TIMESTAMP_COL,
    build_features,
    feature_columns,
)

START = pd.Timestamp("2025-01-01 00:00:00")
HOURS = 400


def _readings(
    equipment_id: str,
    *,
    hours: int = HOURS,
    vibration_base: float = 2.0,
    vibration_step: float = 0.01,
) -> pd.DataFrame:
    """Deterministic hourly readings for one asset (no random noise)."""
    steps = np.arange(hours, dtype="float64")
    frame = pd.DataFrame(
        {
            EQUIPMENT_COL: equipment_id,
            TIMESTAMP_COL: START + pd.to_timedelta(steps, unit="h"),
            "temperature": 70.0 + 0.02 * steps,
            "vibration": vibration_base + vibration_step * steps,
            "pressure": 12.0 + 0.001 * steps,
            "motor_current": 40.0 + 0.01 * steps,
            "flow_rate": 90.0 + 0.005 * steps,
            "operating_hours": 10_000.0 + steps,
            "failure_in_7d": np.int8(0),
            "failure_in_30d": np.int8(0),
            "time_to_failure_hours": np.inf,
        }
    )
    return frame


@pytest.fixture
def readings() -> pd.DataFrame:
    return pd.concat(
        [_readings("PUMP-001"), _readings("PUMP-002", vibration_base=6.0)],
        ignore_index=True,
    )


@pytest.fixture
def maintenance() -> pd.DataFrame:
    return pd.DataFrame(
        {
            EQUIPMENT_COL: ["PUMP-001"],
            TIMESTAMP_COL: [START + pd.Timedelta(hours=100)],
            "event_type": ["preventive"],
        }
    )


def test_no_future_leakage(readings, maintenance) -> None:
    """Changing the future must not change any feature before the cut."""
    cutoff = START + pd.Timedelta(hours=250)

    base = build_features(readings, maintenance, min_baseline_hours=24)
    tampered_input = readings.copy()
    future = tampered_input[TIMESTAMP_COL] > cutoff
    for sensor in SENSOR_COLUMNS:
        tampered_input.loc[future, sensor] = tampered_input.loc[future, sensor] * 50.0
    tampered = build_features(tampered_input, maintenance, min_baseline_hours=24)

    key = [EQUIPMENT_COL, TIMESTAMP_COL]
    columns = feature_columns(base)
    left = base[base[TIMESTAMP_COL] <= cutoff][key + columns].reset_index(drop=True)
    right = tampered[tampered[TIMESTAMP_COL] <= cutoff][key + columns].reset_index(drop=True)

    pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-9, atol=1e-9)


def test_baseline_is_per_equipment(readings) -> None:
    """Two identical assets with different levels normalise separately."""
    out = build_features(readings, pd.DataFrame(), min_baseline_hours=24)
    late = out[out[TIMESTAMP_COL] == START + pd.Timedelta(hours=300)]

    first = late[late[EQUIPMENT_COL] == "PUMP-001"]["vibration_z"].iloc[0]
    second = late[late[EQUIPMENT_COL] == "PUMP-002"]["vibration_z"].iloc[0]

    # Vibration rises linearly from each asset's own base, so both read as
    # "unusually high for this pump" even though their absolute levels differ.
    assert first > 0
    assert second > 0
    assert np.isfinite(first) and np.isfinite(second)


def test_warmup_rows_have_no_baseline(readings) -> None:
    out = build_features(readings, pd.DataFrame(), min_baseline_hours=24, drop_warmup=False)
    early = out[out[TIMESTAMP_COL] < START + pd.Timedelta(hours=24)]
    assert early["temperature_z"].isna().all()

    kept = build_features(readings, pd.DataFrame(), min_baseline_hours=24)
    per_asset = kept.groupby(EQUIPMENT_COL).size()
    assert (per_asset == HOURS - 24).all()


def test_hours_since_maintenance(readings, maintenance) -> None:
    out = build_features(readings, maintenance, min_baseline_hours=24)

    after = out[
        (out[EQUIPMENT_COL] == "PUMP-001")
        & (out[TIMESTAMP_COL] == START + pd.Timedelta(hours=150))
    ]["hours_since_maintenance"].iloc[0]
    assert after == pytest.approx(50.0)

    before = out[
        (out[EQUIPMENT_COL] == "PUMP-001")
        & (out[TIMESTAMP_COL] == START + pd.Timedelta(hours=50))
    ]["hours_since_maintenance"].iloc[0]
    assert before == pytest.approx(50.0)

    never = out[out[EQUIPMENT_COL] == "PUMP-002"]["hours_since_maintenance"]
    assert never.min() == pytest.approx(24.0)


def test_offline_rows_are_flagged_and_masked(readings) -> None:
    offline_hours = pd.date_range(START + pd.Timedelta(hours=200), periods=30, freq="h")
    readings.loc[readings[TIMESTAMP_COL].isin(offline_hours), "flow_rate"] = 0.0
    readings.loc[readings[TIMESTAMP_COL].isin(offline_hours), "motor_current"] = 0.0

    out = build_features(readings, pd.DataFrame(), min_baseline_hours=24)

    down = out[out[TIMESTAMP_COL].isin(offline_hours)]
    assert (down["is_offline"] == 1).all()
    # A stopped pump must not report an anomaly score for its dead sensors.
    assert down["vibration_z"].isna().all()

    after = out[out[TIMESTAMP_COL] == START + pd.Timedelta(hours=223)]
    assert (after["offline_hours_24"] == 24.0).all()


def test_slope_tracks_a_ramp(readings) -> None:
    out = build_features(readings, pd.DataFrame(), min_baseline_hours=24)
    row = out[
        (out[EQUIPMENT_COL] == "PUMP-001")
        & (out[TIMESTAMP_COL] == START + pd.Timedelta(hours=300))
    ].iloc[0]
    # Vibration was built with a +0.01 per hour ramp.
    assert row["vibration_slope_72"] == pytest.approx(0.01, rel=1e-6)


def test_feature_columns_exclude_keys_and_targets(readings, maintenance) -> None:
    out = build_features(readings, maintenance, min_baseline_hours=24)
    columns = feature_columns(out)

    excluded = {EQUIPMENT_COL, TIMESTAMP_COL, *SENSOR_COLUMNS, "failure_in_7d"}
    assert not excluded.intersection(columns)
    assert "vibration_z" in columns
    assert "hours_since_maintenance" in columns
