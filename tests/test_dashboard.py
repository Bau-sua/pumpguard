"""Invariants for the dashboard's ranking, alerting and prioritisation.

These functions decide what a planner sees, so they are tested without
starting Streamlit: order, threshold inclusivity, criticality policy, history
windowing and the driver summary.
"""

from __future__ import annotations

import pandas as pd
import pytest

from pumpguard.dashboard import (
    alerts,
    degradation_window,
    driver_text,
    drivers_for,
    evaluation_summary,
    flag_alerts,
    fleet_for_day,
    priority_ranking,
    rank_fleet,
)


def _scores() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "equipment_id": ["P-1", "P-2", "P-3", "P-4", "P-1", "P-2", "P-3", "P-4"],
            "snapshot_date": pd.to_datetime(
                ["2025-12-01"] * 4 + ["2025-12-02"] * 4
            ),
            "risk_7d": [0.9, 0.2, 0.5, 0.05, 0.1, 0.8, 0.3, 0.7],
            "criticality": ["C", "A", "B", "B", "A", "C", "A", "B"],
        }
    )


def test_rank_fleet_orders_one_day_and_assigns_ranks() -> None:
    ranked = rank_fleet(_scores(), date="2025-12-02")

    assert ranked["equipment_id"].tolist() == ["P-2", "P-4", "P-3", "P-1"]
    assert ranked["rank"].tolist() == [1, 2, 3, 4]
    assert ranked["snapshot_date"].dt.strftime("%Y-%m-%d").nunique() == 1


def test_rank_fleet_top_n_keeps_the_riskiest() -> None:
    ranked = rank_fleet(_scores(), date="2025-12-02", top_n=2)

    assert ranked["equipment_id"].tolist() == ["P-2", "P-4"]


def test_fleet_for_day_rejects_unknown_date() -> None:
    with pytest.raises(ValueError, match="no scored assets"):
        fleet_for_day(_scores(), "2025-12-03")


def test_flag_alerts_is_inclusive_at_threshold() -> None:
    ranked = rank_fleet(_scores(), date="2025-12-02")

    flagged = flag_alerts(ranked, threshold=0.8)
    assert flagged["alert"].tolist() == [True, False, False, False]

    inclusive = alerts(ranked, threshold=0.3)
    assert inclusive["equipment_id"].tolist() == ["P-2", "P-4", "P-3"]


def test_priority_ranking_promotes_critical_assets() -> None:
    ranked = rank_fleet(_scores(), date="2025-12-02")
    prioritised = priority_ranking(ranked)

    # P-2 is riskiest but "C"; P-4 is slightly less risky and "B".
    assert prioritised["equipment_id"].tolist() == ["P-4", "P-2", "P-3", "P-1"]
    assert prioritised["priority_rank"].tolist() == [1, 2, 3, 4]
    assert prioritised.loc[0, "priority_score"] == pytest.approx(0.7 * 1.0)
    assert prioritised.loc[1, "priority_score"] == pytest.approx(0.8 * 0.6)


def test_priority_ranking_accepts_custom_weights() -> None:
    ranked = rank_fleet(_scores(), date="2025-12-02")
    prioritised = priority_ranking(ranked, weights={"A": 3.0})

    assert prioritised["equipment_id"].iloc[0] == "P-3"
    assert prioritised.loc[0, "criticality_weight"] == pytest.approx(3.0)


def test_degradation_window_filters_asset_and_range() -> None:
    stamps = pd.date_range("2025-12-01 00:00", "2025-12-02 23:00", freq="h")
    history = pd.DataFrame(
        {
            "equipment_id": ["P-1"] * len(stamps) + ["P-2"] * len(stamps),
            "timestamp": list(stamps) * 2,
            "vibration": range(2 * len(stamps)),
        }
    )

    window = degradation_window(history, "P-1", end="2025-12-02", days=1)

    assert len(window) == 24
    assert window["equipment_id"].unique().tolist() == ["P-1"]
    assert window["timestamp"].min().strftime("%Y-%m-%d %H") == "2025-12-02 00"
    assert window["timestamp"].is_monotonic_increasing


def test_degradation_window_rejects_unknown_asset() -> None:
    history = pd.DataFrame(
        {
            "equipment_id": ["P-1"],
            "timestamp": pd.to_datetime(["2025-12-02 00:00"]),
            "vibration": [1.0],
        }
    )
    with pytest.raises(ValueError, match="no history"):
        degradation_window(history, "P-9", end="2025-12-02", days=7)


def test_drivers_for_selects_asset_day_and_driver_text_formats_it() -> None:
    drivers = pd.DataFrame(
        {
            "equipment_id": ["P-1", "P-1", "P-1", "P-2"],
            "snapshot_date": pd.to_datetime(["2025-12-02"] * 4),
            "rank": [2, 1, 3, 1],
            "feature": [
                "vibration_ma24",
                "vibration_ma168",
                "hours_since_maintenance",
                "temperature_ma168",
            ],
            "feature_value": [16.15, 17.11, 1427.0, 99.3],
            "contribution": [3.878, 8.106, 1.773, 1.808],
        }
    )

    selected = drivers_for(drivers, "P-1", date="2025-12-02")
    assert selected["feature"].tolist() == [
        "vibration_ma168",
        "vibration_ma24",
        "hours_since_maintenance",
    ]

    text = driver_text(selected, top=1)
    assert "Vibration (7-day avg) 17.1 (+8.11)" == text
    assert "Hours since maintenance 1,427 (+1.77)" in driver_text(selected, top=3)


def test_evaluation_summary_reads_nested_test_metrics() -> None:
    payload = {
        "test_metrics": {
            "calendar": {"pr_auc": 0.096, "precision_at_5": 0.125},
            "lightgbm": {"pr_auc": 0.657, "pr_auc_lift": 19.4, "brier": 0.0169},
            "unused": {"pr_auc": 1.0},
        }
    }

    summary = evaluation_summary(payload)

    assert set(summary) == {"calendar", "lightgbm"}
    assert summary["lightgbm"]["pr_auc"] == pytest.approx(0.657)
    assert "recall_at_5" not in summary["calendar"]


def test_evaluation_summary_accepts_flat_payload() -> None:
    payload = {"lightgbm": {"pr_auc": 0.5}, "calendar": {"pr_auc": 0.1}}

    assert evaluation_summary(payload) == {
        "calendar": {"pr_auc": 0.1},
        "lightgbm": {"pr_auc": 0.5},
    }


def test_evaluation_summary_tolerates_missing_metrics() -> None:
    assert evaluation_summary({}) == {}
    assert evaluation_summary({"test_metrics": {"other": {"pr_auc": 1.0}}}) == {}
