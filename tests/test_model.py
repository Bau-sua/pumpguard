"""Invariants for the risk-model plumbing.

What matters here: one snapshot per asset-day taken while running, temporal
splits that never mix past and future, and decision metrics that score each
day separately instead of pooling every hour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pumpguard.model import (
    TARGET_COLUMN,
    calendar_score,
    choose_threshold,
    daily_snapshots,
    evaluate,
    temporal_split,
)

DAY = pd.Timestamp("2025-03-01 00:00:00")


def _frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    if "failure_in_7d" not in frame:
        frame["failure_in_7d"] = np.int8(0)
    if "hours_since_maintenance" not in frame:
        frame["hours_since_maintenance"] = 100.0
    if "vibration_z" not in frame:
        frame["vibration_z"] = 0.0
    return frame


def test_snapshot_is_one_row_per_asset_day() -> None:
    rows = []
    for equipment in ("PUMP-001", "PUMP-002"):
        for hour in range(24):
            rows.append(
                {
                    "equipment_id": equipment,
                    "timestamp": DAY + pd.Timedelta(hours=hour),
                    "is_offline": 0,
                }
            )
    snapshots = daily_snapshots(_frame(rows))

    assert len(snapshots) == 2
    assert snapshots.groupby("equipment_id").size().eq(1).all()


def test_snapshot_prefers_the_last_running_hour() -> None:
    rows = [
        {"equipment_id": "PUMP-001", "timestamp": DAY + pd.Timedelta(hours=9), "is_offline": 1},
        {"equipment_id": "PUMP-001", "timestamp": DAY + pd.Timedelta(hours=15), "is_offline": 0},
        {"equipment_id": "PUMP-001", "timestamp": DAY + pd.Timedelta(hours=23), "is_offline": 1},
    ]
    snapshots = daily_snapshots(_frame(rows))

    assert len(snapshots) == 1
    assert snapshots.iloc[0]["timestamp"] == DAY + pd.Timedelta(hours=15)
    assert snapshots.iloc[0]["is_offline"] == 0


def test_snapshot_keeps_the_outage_when_the_pump_never_ran() -> None:
    rows = [
        {"equipment_id": "PUMP-001", "timestamp": DAY + pd.Timedelta(hours=5), "is_offline": 1},
        {"equipment_id": "PUMP-001", "timestamp": DAY + pd.Timedelta(hours=20), "is_offline": 1},
    ]
    snapshots = daily_snapshots(_frame(rows))

    assert len(snapshots) == 1
    assert snapshots.iloc[0]["timestamp"] == DAY + pd.Timedelta(hours=20)
    assert snapshots.iloc[0]["is_offline"] == 1


def test_temporal_split_never_mixes_past_and_future() -> None:
    snapshots = _frame(
        [
            {
                "equipment_id": "PUMP-001",
                "timestamp": DAY + pd.Timedelta(days=offset),
                "is_offline": 0,
            }
            for offset in range(0, 60, 5)
        ]
    )
    parts = temporal_split(
        snapshots,
        train_end=DAY + pd.Timedelta(days=20),
        val_end=DAY + pd.Timedelta(days=40),
    )

    assert parts["train"]["timestamp"].max() < DAY + pd.Timedelta(days=20)
    assert parts["val"]["timestamp"].min() >= DAY + pd.Timedelta(days=20)
    assert parts["val"]["timestamp"].max() < DAY + pd.Timedelta(days=40)
    assert parts["test"]["timestamp"].min() >= DAY + pd.Timedelta(days=40)
    assert sum(len(part) for part in parts.values()) == len(snapshots)


def test_temporal_split_rejects_empty_block() -> None:
    snapshots = _frame(
        [
            {"equipment_id": "PUMP-001", "timestamp": DAY, "is_offline": 0},
            {"equipment_id": "PUMP-001", "timestamp": DAY + pd.Timedelta(days=1), "is_offline": 0},
        ]
    )
    with pytest.raises(ValueError, match="empty split"):
        temporal_split(
            snapshots,
            train_end=DAY + pd.Timedelta(days=30),
            val_end=DAY + pd.Timedelta(days=60),
        )


def test_precision_at_k_is_scored_day_by_day() -> None:
    days = pd.Series(["d1", "d1", "d1", "d2", "d2", "d2"])
    y = np.array([1, 0, 0, 0, 1, 1], dtype="int8")
    scores = np.array([0.9, 0.8, 0.7, 0.9, 0.8, 0.7])

    metrics = evaluate(y, scores, days=days, k_values=(1,))

    # Day 1: the top pick fails -> hit. Day 2: the top pick is healthy -> miss.
    assert metrics["precision_at_1"] == pytest.approx(0.5)
    assert metrics["recall_at_1"] == pytest.approx(0.5)
    assert metrics["days_at_1"] == 2


def test_perfect_ranking_reaches_the_top() -> None:
    y = np.array([0, 0, 0, 1, 1], dtype="int8")
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    days = pd.Series(["d1"] * 5)

    metrics = evaluate(y, scores, days=days, k_values=(2,))

    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["precision_at_2"] == pytest.approx(1.0)
    assert metrics["recall_at_2"] == pytest.approx(1.0)


def test_evaluate_rejects_single_class() -> None:
    with pytest.raises(ValueError, match="both classes"):
        evaluate(np.zeros(10, dtype="int8"), np.linspace(0, 1, 10))


def test_choose_threshold_separates_the_classes() -> None:
    y = np.array([0, 0, 1, 1], dtype="int8")
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    threshold = choose_threshold(y, scores)

    assert 0.2 < threshold <= 0.8
    predicted = scores >= threshold
    assert predicted.tolist() == [False, False, True, True]


def test_calendar_score_is_time_since_maintenance() -> None:
    frame = _frame(
        [
            {"equipment_id": "PUMP-001", "timestamp": DAY, "is_offline": 0,
             "hours_since_maintenance": 40.0},
            {"equipment_id": "PUMP-002", "timestamp": DAY, "is_offline": 0,
             "hours_since_maintenance": np.nan},
        ]
    )
    scores = calendar_score(frame)

    assert scores[0] == pytest.approx(40.0)
    assert scores[1] == pytest.approx(0.0)


def test_target_column_name_is_the_forward_label() -> None:
    assert TARGET_COLUMN == "failure_in_7d"
