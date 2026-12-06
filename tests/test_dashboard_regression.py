"""End-to-end dashboard probes for S7 (T8).

They need the precomputed artifacts, so they skip on a fresh clone until
``scripts/build_dashboard_data.py`` has run:

    uv run python scripts/build_dashboard_data.py
    uv run pytest tests/test_dashboard_regression.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pumpguard.dashboard import CRITICALITY_WEIGHTS, priority_ranking, rank_fleet

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "data" / "processed" / "dashboard"
needs_data = pytest.mark.skipif(
    not (DASHBOARD / "manifest.json").exists(),
    reason="dashboard artifacts not built",
)


def _app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    # app.py resolves data/processed/dashboard from the working directory.
    monkeypatch.chdir(ROOT)
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()


@needs_data
def test_manifest_carries_model_test_metrics() -> None:
    manifest = json.loads((DASHBOARD / "manifest.json").read_text(encoding="utf-8"))

    evaluation = manifest["evaluation"]

    assert set(evaluation) == {"calendar", "logistic", "lightgbm"}
    assert evaluation["lightgbm"]["pr_auc"] > evaluation["calendar"]["pr_auc"]


@needs_data
def test_default_app_has_no_nan_and_shows_fleet(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(monkeypatch)

    assert not at.exception
    assert "nan" not in at.caption[0].value
    kpi = {metric.label: metric.value for metric in at.metric}
    assert kpi["Assets in scope"] == "60"
    assert kpi["Alerts"] == "1"
    assert kpi["Mean risk"] == "1.7%"
    assert kpi["Highest risk"] == "PUMP-053"


@needs_data
def test_threshold_zero_alerts_every_asset(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(monkeypatch)

    next(s for s in at.slider if s.label == "Alert threshold (probability)").set_value(0)
    at.run()

    assert not at.exception
    assert {metric.label: metric.value for metric in at.metric}["Alerts"] == "60"


@needs_data
def test_older_day_and_other_asset_render(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(monkeypatch)

    day = next(s for s in at.selectbox if s.label == "Snapshot day")
    day.set_value(list(day.options)[-1])
    at.run()
    asset = next(s for s in at.selectbox if s.label == "Asset")
    asset.set_value(list(asset.options)[-1])
    at.run()

    assert not at.exception


@needs_data
def test_priority_policy_and_test_split_only() -> None:
    fleet = pd.read_parquet(DASHBOARD / "fleet_risk.parquet")
    fleet["snapshot_date"] = pd.to_datetime(fleet["snapshot_date"])

    assert fleet["snapshot_date"].min() >= pd.Timestamp("2025-11-01")
    assert fleet["snapshot_date"].max() <= pd.Timestamp("2025-12-31")
    assert fleet["snapshot_date"].nunique() == 61
    assert fleet.groupby("snapshot_date").size().eq(60).all()

    ranked = rank_fleet(fleet, date=fleet["snapshot_date"].max())
    prioritised = priority_ranking(ranked)
    assert CRITICALITY_WEIGHTS == {"A": 1.5, "B": 1.0, "C": 0.6}

    by_risk = ranked.set_index("equipment_id")
    by_priority = prioritised.set_index("equipment_id")
    assert int(by_risk.loc["PUMP-047", "rank"]) == 10
    assert int(by_priority.loc["PUMP-047", "priority_rank"]) == 6
