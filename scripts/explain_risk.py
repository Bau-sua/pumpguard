"""Explain why the risk model flags each pump on a given day.

Loads the feature matrix, retrains the same LightGBM model used by
``train_model.py`` (shared ``fit_models`` path), scores one day of the test
block, and writes the per-asset drivers behind each risk score.

Run it after ``build_features.py``:

    uv run python scripts/explain_risk.py --date 2025-12-15 --top-assets 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pumpguard.explain import explain_rows, tree_contributions
from pumpguard.model import (
    TARGET_COLUMN,
    available_features,
    daily_snapshots,
    fit_models,
    temporal_split,
)


def _selection(
    fitted: dict, parts: dict, date: str | None
) -> tuple[pd.Timestamp, pd.DataFrame, np.ndarray]:
    test = parts["test"].reset_index(drop=True)
    scores = fitted["calibrated"]["lightgbm"].predict_proba(fitted["X"]["test"])[:, 1]
    dates = test["_snapshot_date"]
    target = pd.Timestamp(date) if date else dates.max()
    mask = (dates == target).to_numpy()
    if not mask.any():
        available = sorted(dates.dt.strftime("%Y-%m-%d").unique())
        raise SystemExit(
            f"no rows for {target.date()}; available dates include {available[:3]} ..."
        )
    return target, test, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="data/processed/features_hourly.parquet")
    parser.add_argument("--out", default="data/processed/risk_explanations.json")
    parser.add_argument(
        "--date", default=None, help="Asset-day to explain (default: latest test day)"
    )
    parser.add_argument("--top-assets", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--train-end", default="2025-09-01")
    parser.add_argument("--val-end", default="2025-11-01")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    features = pd.read_parquet(args.features)
    snapshots = daily_snapshots(features, target=TARGET_COLUMN)
    feature_names = available_features(snapshots)
    parts = temporal_split(snapshots, train_end=args.train_end, val_end=args.val_end)
    fitted = fit_models(parts, feature_names, seed=args.seed)

    target, test, scores = _selection(fitted, parts, args.date)
    mask = (test["_snapshot_date"] == target).to_numpy()
    positions = np.flatnonzero(mask)
    ranked = positions[np.argsort(scores[positions])[::-1]]
    selected = ranked[: args.top_assets]

    X_test = fitted["X"]["test"].reset_index(drop=True)
    contributions = tree_contributions(fitted["raw"]["lightgbm"], X_test)
    explained = explain_rows(
        X_test.iloc[selected].reset_index(drop=True),
        contributions.iloc[selected].reset_index(drop=True),
        top_k=args.top_k,
        positive_only=True,
    )

    threshold = float(fitted["thresholds"]["lightgbm"])
    payload_assets = []
    for local_index, position in enumerate(selected):
        drivers = explained[explained["row_index"] == local_index]
        asset = {
            "equipment_id": str(test.iloc[position]["equipment_id"]),
            "snapshot_date": target.strftime("%Y-%m-%d"),
            "risk_7d": float(scores[position]),
            "raw_score": float(drivers["raw_score"].iloc[0]) if len(drivers) else float("nan"),
            "base_value": float(drivers["base_value"].iloc[0]) if len(drivers) else float("nan"),
            "drivers": [
                {
                    "feature": str(row.feature),
                    "value": None if pd.isna(row.feature_value) else float(row.feature_value),
                    "contribution": float(row.contribution),
                }
                for row in drivers.itertuples(index=False)
            ],
        }
        payload_assets.append(asset)

    payload = {
        "generated_by": "scripts/explain_risk.py",
        "date": target.strftime("%Y-%m-%d"),
        "model": "lightgbm",
        "threshold": threshold,
        "assets": payload_assets,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"date {target.date()}  alert threshold {threshold:.3f}")
    for asset in payload_assets:
        flag = "ALERT" if asset["risk_7d"] >= threshold else "below"
        print(f"\n{asset['equipment_id']}  risk_7d {asset['risk_7d']:.1%}  ({flag})")
        for driver in asset["drivers"]:
            value = "nan" if driver["value"] is None else f"{driver['value']:.2f}"
            print(f"  {driver['feature']:26s} {value:>10s}  {driver['contribution']:+.3f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
