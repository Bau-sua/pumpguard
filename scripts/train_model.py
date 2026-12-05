"""Train and evaluate the 7-day pump-failure risk models.

Three competitors, same temporal split and same decision metrics:

* ``calendar`` -- hours since the last maintenance, nothing else. The honest
  rival: if a learned model cannot beat it, the telemetry is not adding value.
* ``logistic`` -- interpretable linear baseline.
* ``lightgbm`` -- main model: trees that capture interactions and degradation
  slopes.

Probabilities are calibrated on the validation block (Platt scaling) so the
decision dashboard can show a probability, and the alert threshold is chosen
there too. The test block is touched exactly once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from pumpguard.model import (
    TARGET_COLUMN,
    available_features,
    build_gradient_boosting,
    build_logistic,
    calendar_score,
    choose_threshold,
    daily_snapshots,
    evaluate,
    snapshot_matrix,
    temporal_split,
)


def _top_importance(model: CalibratedClassifierCV, feature_names: list[str], top: int = 15):
    base = model.calibrated_classifiers_[0].estimator
    raw = getattr(base, "estimator", base)
    importances = getattr(raw, "feature_importances_", None)
    if importances is None:
        return []
    order = np.argsort(importances)[::-1][:top]
    total = float(np.sum(importances)) or 1.0
    return [
        {"feature": feature_names[i], "gain_share": float(importances[i] / total)}
        for i in order
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="data/processed/features_hourly.parquet")
    parser.add_argument("--out", default="data/processed/model_metrics.json")
    parser.add_argument("--train-end", default="2025-09-01")
    parser.add_argument("--val-end", default="2025-11-01")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    features = pd.read_parquet(args.features)
    snapshots = daily_snapshots(features, target=TARGET_COLUMN)
    feature_names = available_features(snapshots)

    parts = temporal_split(
        snapshots,
        train_end=args.train_end,
        val_end=args.val_end,
    )
    X = {name: snapshot_matrix(part, feature_names)[0] for name, part in parts.items()}
    y = {name: snapshot_matrix(part, feature_names)[1] for name, part in parts.items()}
    days = {name: parts[name]["_snapshot_date"].reset_index(drop=True) for name in parts}

    print(f"snapshots: {len(snapshots):,}  features: {len(feature_names)}")
    for name in ("train", "val", "test"):
        rate = y[name].mean() if len(y[name]) else float("nan")
        print(f"  {name:5s}: {len(y[name]):6,} rows  {int(y[name].sum()):3d} positives  {rate:.2%}")

    train_rate = float(y["train"].mean())
    models: dict[str, object] = {
        "calendar": None,
        "logistic": build_logistic(seed=args.seed),
        "lightgbm": build_gradient_boosting(
            seed=args.seed, scale_pos_weight=(1 - train_rate) / max(train_rate, 1e-6)
        ),
    }

    results: dict[str, dict] = {}
    thresholds: dict[str, float] = {}
    test_scores: dict[str, np.ndarray] = {}

    # The calendar rival is not fitted; it ranks directly.
    test_scores["calendar"] = calendar_score(parts["test"])
    results["calendar"] = evaluate(
        y["test"], test_scores["calendar"], days=days["test"], probabilities=False
    )

    for name in ("logistic", "lightgbm"):
        model = models[name]
        model.fit(X["train"], y["train"])  # type: ignore[union-attr]

        calibrated = CalibratedClassifierCV(
            FrozenEstimator(model), method="sigmoid"
        ).fit(X["val"], y["val"])

        val_scores = calibrated.predict_proba(X["val"])[:, 1]
        threshold = choose_threshold(y["val"], val_scores)
        thresholds[name] = float(threshold)

        test_scores[name] = calibrated.predict_proba(X["test"])[:, 1]
        results[name] = evaluate(
            y["test"], test_scores[name], days=days["test"], probabilities=True
        )
        if name == "lightgbm":
            results[name]["importance"] = _top_importance(calibrated, feature_names)

    header = f"{'model':10s} {'PR-AUC':>7s} {'lift':>6s} {'P@5':>6s} {'R@5':>6s} {'Brier':>7s}"
    print("\n" + header)
    print("-" * len(header))
    for name, metrics in results.items():
        print(
            f"{name:10s} {metrics['pr_auc']:7.3f} {metrics['pr_auc_lift']:6.2f} "
            f"{metrics['precision_at_5']:6.3f} {metrics['recall_at_5']:6.3f} "
            f"{metrics.get('brier', float('nan')):7.4f}"
        )

    payload = {
        "generated_by": "scripts/train_model.py",
        "target": TARGET_COLUMN,
        "features": len(feature_names),
        "snapshots": int(len(snapshots)),
        "split": {
            "train_end": args.train_end,
            "val_end": args.val_end,
            "rows": {name: int(len(y[name])) for name in parts},
            "positives": {name: int(y[name].sum()) for name in parts},
            "base_rate": {name: float(y[name].mean()) for name in parts},
        },
        "thresholds": thresholds,
        "test_metrics": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    predictions = pd.DataFrame(
        {
            "equipment_id": parts["test"]["equipment_id"].to_numpy(),
            "snapshot_date": days["test"].to_numpy(),
            "y": y["test"],
            "calendar": test_scores["calendar"],
            "logistic": test_scores["logistic"],
            "lightgbm": test_scores["lightgbm"],
        }
    )
    pred_path = out.with_name("test_predictions.parquet")
    predictions.to_parquet(pred_path, index=False)
    print(f"\nwrote {out}")
    print(f"wrote {pred_path}")


if __name__ == "__main__":
    main()
