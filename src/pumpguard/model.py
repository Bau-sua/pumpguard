"""Risk model plumbing: daily snapshots, temporal splits and decision metrics.

The business decision is daily ("which pumps do I inspect today?"), while the
telemetry is hourly. Two consequences shape this module:

* Features are collapsed to **one snapshot per asset-day**, which matches the
  decision cadence and removes most of the autocorrelation between hours.
* Evaluation is **temporal** (train on the past, test on the future) and
  **decision-oriented** (precision@k per day), never plain accuracy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pumpguard.features import EQUIPMENT_COL, TIMESTAMP_COL, feature_columns

TARGET_COLUMN = "failure_in_7d"
DATE_COLUMN = "_snapshot_date"


def daily_snapshots(
    features: pd.DataFrame,
    *,
    target: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Collapse asset-hours into one row per asset-day.

    The snapshot is taken at the last hour in which the pump was running that
    day; when it never ran, the last available row is kept so the model still
    sees the outage. This keeps the "inspect today" cadence of a planner.
    """
    required = {EQUIPMENT_COL, TIMESTAMP_COL, "is_offline", target}
    missing = required.difference(features.columns)
    if missing:
        raise KeyError(f"features is missing required columns: {sorted(missing)}")

    frame = features.copy()
    frame[DATE_COLUMN] = frame[TIMESTAMP_COL].dt.floor("D")
    frame["_running"] = (frame["is_offline"].to_numpy() == 0).astype("int8")

    frame = frame.sort_values(
        [EQUIPMENT_COL, DATE_COLUMN, "_running", TIMESTAMP_COL],
        kind="mergesort",
    )
    snapshots = frame.groupby([EQUIPMENT_COL, DATE_COLUMN], sort=True).tail(1)
    snapshots = snapshots.drop(columns=["_running"]).reset_index(drop=True)
    return snapshots


def temporal_split(
    snapshots: pd.DataFrame,
    *,
    train_end: str | pd.Timestamp,
    val_end: str | pd.Timestamp,
    time_col: str = TIMESTAMP_COL,
) -> dict[str, pd.DataFrame]:
    """Split by time: everything before ``train_end`` trains, the next block
    validates, the rest tests. No row is ever split across blocks."""
    train_end = pd.Timestamp(train_end)
    val_end = pd.Timestamp(val_end)
    if not train_end < val_end:
        raise ValueError("train_end must be earlier than val_end")

    stamps = snapshots[time_col]
    parts = {
        "train": snapshots[stamps < train_end],
        "val": snapshots[(stamps >= train_end) & (stamps < val_end)],
        "test": snapshots[stamps >= val_end],
    }
    empty = [name for name, part in parts.items() if part.empty]
    if empty:
        raise ValueError(f"empty split(s): {empty}")
    return {name: part.copy() for name, part in parts.items()}


def calendar_score(snapshots: pd.DataFrame) -> np.ndarray:
    """The rival to beat: risk rises only with time since maintenance."""
    return snapshots["hours_since_maintenance"].fillna(0.0).to_numpy(dtype="float64")


def build_logistic(*, seed: int = 0) -> Pipeline:
    """Interpretable baseline: impute, scale, then a weighted logistic model."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def build_gradient_boosting(*, seed: int = 0, scale_pos_weight: float = 1.0) -> LGBMClassifier:
    """Main model: gradient-boosted trees, which handle NaN and interactions."""
    return LGBMClassifier(
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def _k_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    days: pd.Series,
    k: int,
) -> dict[str, float]:
    """Mean precision@k and recall@k, computed day by day.

    Precision counts every slot: flagging a healthy pump on a quiet day is a
    real false alarm. Recall is only defined on days that actually had a
    positive, so those days alone enter its average.
    """
    frame = pd.DataFrame({"y": y_true, "score": scores, "day": days.to_numpy()})
    precisions: list[float] = []
    recalls: list[float] = []

    for _, group in frame.groupby("day", sort=False):
        if len(group) < k:
            continue
        top = group.nlargest(k, "score")
        hits = float(top["y"].sum())
        positives = float(group["y"].sum())
        precisions.append(hits / k)
        if positives > 0:
            recalls.append(hits / positives)

    return {
        f"precision_at_{k}": float(np.mean(precisions)) if precisions else float("nan"),
        f"recall_at_{k}": float(np.mean(recalls)) if recalls else float("nan"),
        f"days_at_{k}": float(len(precisions)),
    }


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    days: pd.Series | None = None,
    k_values: tuple[int, ...] = (1, 5, 10),
    probabilities: bool = False,
) -> dict[str, float]:
    """Ranking and (optionally) calibration metrics for one score vector."""
    y_true = np.asarray(y_true, dtype="int8")
    scores = np.asarray(scores, dtype="float64")
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores must have the same length")
    if y_true.min() == y_true.max():
        raise ValueError("metrics need both classes present")

    result: dict[str, float] = {
        "n_rows": float(len(y_true)),
        "n_positives": float(y_true.sum()),
        "base_rate": float(y_true.mean()),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }
    result["pr_auc_lift"] = result["pr_auc"] / result["base_rate"]

    if probabilities:
        result["brier"] = float(brier_score_loss(y_true, np.clip(scores, 0.0, 1.0)))

    if days is not None:
        for k in k_values:
            result.update(_k_metrics(y_true, scores, days, k))
            result[f"precision_lift_at_{k}"] = result[f"precision_at_{k}"] / result["base_rate"]

    return result


def choose_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> float:
    """Probability threshold that maximises F1 on the validation block."""
    y_true = np.asarray(y_true, dtype="int8")
    scores = np.asarray(scores, dtype="float64")
    candidates = np.unique(np.round(scores, 4))
    best_threshold, best_f1 = float(candidates[0]), -1.0

    for threshold in candidates:
        predicted = scores >= threshold
        tp = float(np.sum(predicted & (y_true == 1)))
        fp = float(np.sum(predicted & (y_true == 0)))
        fn = float(np.sum(~predicted & (y_true == 1)))
        if tp == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_f1, best_threshold = f1, float(threshold)
    return best_threshold


def snapshot_matrix(
    snapshots: pd.DataFrame,
    feature_names: list[str],
    *,
    target: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return ``(X, y)`` for a snapshot block."""
    missing = [column for column in feature_names if column not in snapshots.columns]
    if missing:
        raise KeyError(f"snapshot block is missing features: {missing}")
    return snapshots[feature_names].copy(), snapshots[target].to_numpy(dtype="int8")


def available_features(snapshots: pd.DataFrame) -> list[str]:
    """Feature columns present in the snapshot frame."""
    return feature_columns(snapshots)


def fit_models(
    parts: dict[str, pd.DataFrame],
    feature_names: list[str],
    *,
    seed: int = 0,
) -> dict[str, object]:
    """Fit the two learned competitors and calibrate them on validation.

    Returns the matrices, raw models, calibrated models and the validation
    thresholds, so training, evaluation and explanation share one code path.
    """
    X = {name: snapshot_matrix(part, feature_names)[0] for name, part in parts.items()}
    y = {name: snapshot_matrix(part, feature_names)[1] for name, part in parts.items()}
    train_rate = float(y["train"].mean())

    raw_models = {
        "logistic": build_logistic(seed=seed),
        "lightgbm": build_gradient_boosting(
            seed=seed, scale_pos_weight=(1 - train_rate) / max(train_rate, 1e-6)
        ),
    }
    calibrated: dict[str, CalibratedClassifierCV] = {}
    thresholds: dict[str, float] = {}

    for name, model in raw_models.items():
        model.fit(X["train"], y["train"])
        model_calibrated = CalibratedClassifierCV(
            FrozenEstimator(model), method="sigmoid"
        ).fit(X["val"], y["val"])
        calibrated[name] = model_calibrated
        thresholds[name] = float(
            choose_threshold(y["val"], model_calibrated.predict_proba(X["val"])[:, 1])
        )

    return {
        "X": X,
        "y": y,
        "raw": raw_models,
        "calibrated": calibrated,
        "thresholds": thresholds,
        "train_rate": train_rate,
    }
