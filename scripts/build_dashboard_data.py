"""Materialise everything the maintenance dashboard reads.

The Streamlit app is deliberately dumb: it renders precomputed tables. This
script owns the expensive part (train, calibrate, score, explain) and writes
small Parquet files into ``data/processed/dashboard/``:

* ``fleet_risk.parquet`` -- calibrated 7-day risk per asset-day on the test
  block, with the calendar and logistic rivals kept as reference.
* ``drivers.parquet`` -- the strongest positive TreeSHAP push per asset-day.
* ``history.parquet`` -- hourly telemetry and trend features for the charts.
* ``events.parquet`` -- maintenance and failures inside the chart window.
* ``manifest.json`` -- threshold, date range and test metrics for captions.

Run it after ``build_features.py``:

    uv run python scripts/build_dashboard_data.py
    uv run streamlit run app.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pumpguard.dashboard import evaluation_summary
from pumpguard.explain import explain_rows, tree_contributions
from pumpguard.model import (
    TARGET_COLUMN,
    available_features,
    daily_snapshots,
    fit_models,
    temporal_split,
)

EQUIPMENT_COL = "equipment_id"
TIMESTAMP_COL = "timestamp"

HISTORY_COLUMNS: tuple[str, ...] = (
    "vibration",
    "temperature",
    "motor_current",
    "flow_rate",
    "pressure",
    "vibration_z",
    "temperature_z",
    "pressure_z",
    "vibration_ma168",
    "temperature_ma168",
    "hours_since_maintenance",
    "is_offline",
    "failure_in_7d",
)


def _fleet_frame(
    test: pd.DataFrame,
    scores: dict[str, np.ndarray],
    equipment: pd.DataFrame,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            EQUIPMENT_COL: test[EQUIPMENT_COL].to_numpy(),
            "snapshot_date": pd.to_datetime(test["_snapshot_date"]).to_numpy(),
            "risk_7d": scores["lightgbm"],
            "calendar": scores["calendar"],
            "logistic": scores["logistic"],
            TARGET_COLUMN: test[TARGET_COLUMN].to_numpy(dtype="int8"),
        }
    )
    static = equipment[[EQUIPMENT_COL, "site", "pump_type", "criticality"]]
    return frame.merge(static, on=EQUIPMENT_COL, how="left", validate="many_to_one")


def _drivers_frame(test: pd.DataFrame, contributions: pd.DataFrame, *, top_k: int) -> pd.DataFrame:
    features = test[contributions.columns.drop("_base_value")].reset_index(drop=True)
    explained = explain_rows(features, contributions, top_k=top_k, positive_only=True)
    if explained.empty:
        return pd.DataFrame(
            columns=[
                EQUIPMENT_COL,
                "snapshot_date",
                "rank",
                "feature",
                "feature_value",
                "contribution",
                "direction",
            ]
        )
    positions = explained["row_index"].to_numpy(dtype="int64")
    explained.insert(0, "snapshot_date", test["_snapshot_date"].to_numpy()[positions])
    explained.insert(0, EQUIPMENT_COL, test[EQUIPMENT_COL].to_numpy()[positions])
    return explained


def _history_frame(
    features: pd.DataFrame,
    *,
    start: pd.Timestamp,
    stop: pd.Timestamp,
) -> pd.DataFrame:
    stamps = pd.to_datetime(features[TIMESTAMP_COL])
    mask = (stamps >= start) & (stamps < stop)
    columns = [EQUIPMENT_COL, TIMESTAMP_COL, *HISTORY_COLUMNS]
    return features.loc[mask, columns].sort_values(
        [EQUIPMENT_COL, TIMESTAMP_COL], kind="mergesort"
    ).reset_index(drop=True)


def _events_frame(
    maintenance: pd.DataFrame,
    failures: pd.DataFrame,
    *,
    start: pd.Timestamp,
    stop: pd.Timestamp,
) -> pd.DataFrame:
    events = pd.concat(
        [
            pd.DataFrame(
                {
                    EQUIPMENT_COL: maintenance[EQUIPMENT_COL],
                    TIMESTAMP_COL: pd.to_datetime(maintenance[TIMESTAMP_COL]),
                    "kind": "maintenance",
                    "label": maintenance["event_type"],
                    "downtime_hours": maintenance["downtime_hours"],
                    "cost_usd": maintenance["cost_usd"],
                }
            ),
            pd.DataFrame(
                {
                    EQUIPMENT_COL: failures[EQUIPMENT_COL],
                    TIMESTAMP_COL: pd.to_datetime(failures["failure_timestamp"]),
                    "kind": "failure",
                    "label": failures["failure_mode_label"],
                    "downtime_hours": failures["downtime_hours"],
                    "cost_usd": failures["repair_cost_usd"],
                }
            ),
        ],
        ignore_index=True,
    )
    mask = (events[TIMESTAMP_COL] >= start) & (events[TIMESTAMP_COL] < stop)
    return events.loc[mask].sort_values(TIMESTAMP_COL, kind="mergesort").reset_index(drop=True)


def _metrics(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="data/processed/features_hourly.parquet")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed/dashboard")
    parser.add_argument("--metrics", default="data/processed/model_metrics.json")
    parser.add_argument("--history-days", type=int, default=120)
    parser.add_argument("--top-k", type=int, default=5, help="Drivers stored per asset-day")
    parser.add_argument("--train-end", default="2025-09-01")
    parser.add_argument("--val-end", default="2025-11-01")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    raw = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet(args.features)
    equipment = pd.read_csv(raw / "dim_equipment.csv")
    maintenance = pd.read_parquet(raw / "fact_maintenance_events.parquet")
    failures = pd.read_parquet(raw / "fact_failures.parquet")

    snapshots = daily_snapshots(features, target=TARGET_COLUMN)
    feature_names = available_features(snapshots)
    parts = temporal_split(snapshots, train_end=args.train_end, val_end=args.val_end)
    fitted = fit_models(parts, feature_names, seed=args.seed)

    test = parts["test"].reset_index(drop=True)
    X_test = fitted["X"]["test"].reset_index(drop=True)
    calibrated = fitted["calibrated"]
    scores = {
        "lightgbm": calibrated["lightgbm"].predict_proba(X_test)[:, 1],
        "logistic": calibrated["logistic"].predict_proba(X_test)[:, 1],
        "calendar": parts["test"]["hours_since_maintenance"].fillna(0.0).to_numpy(),
    }

    fleet = _fleet_frame(test, scores, equipment)
    contributions = tree_contributions(fitted["raw"]["lightgbm"], X_test)
    drivers = _drivers_frame(test, contributions, top_k=args.top_k)

    last_day = pd.to_datetime(test["_snapshot_date"]).max().normalize()
    history_start = last_day - pd.Timedelta(days=args.history_days - 1)
    stop = last_day + pd.Timedelta(days=1)
    history = _history_frame(features, start=history_start, stop=stop)
    events = _events_frame(maintenance, failures, start=history_start, stop=stop)

    fleet.to_parquet(out_dir / "fleet_risk.parquet", index=False)
    drivers.to_parquet(out_dir / "drivers.parquet", index=False)
    history.to_parquet(out_dir / "history.parquet", index=False)
    events.to_parquet(out_dir / "events.parquet", index=False)

    metrics = _metrics(Path(args.metrics))
    manifest = {
        "generated_by": "scripts/build_dashboard_data.py",
        "model": "lightgbm",
        "horizon_days": 7,
        "threshold": float(fitted["thresholds"]["lightgbm"]),
        "test_start": pd.to_datetime(test["_snapshot_date"]).min().strftime("%Y-%m-%d"),
        "test_end": last_day.strftime("%Y-%m-%d"),
        "history_start": history_start.strftime("%Y-%m-%d"),
        "history_end": last_day.strftime("%Y-%m-%d"),
        "assets": int(fleet[EQUIPMENT_COL].nunique()),
        "scored_days": int(fleet["snapshot_date"].nunique()),
        "drivers_per_asset_day": int(args.top_k),
        "evaluation": evaluation_summary(metrics),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"fleet rows      : {len(fleet):,} over {manifest['scored_days']} days")
    print(f"drivers rows    : {len(drivers):,} (top {args.top_k} per asset-day)")
    print(f"history rows    : {len(history):,} ({history_start.date()} -> {last_day.date()})")
    print(f"events rows     : {len(events):,}")
    print(f"alert threshold : {manifest['threshold']:.3f}")
    print(f"wrote           : {out_dir}")


if __name__ == "__main__":
    main()
