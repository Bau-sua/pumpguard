"""Per-asset risk drivers for the LightGBM failure-risk model.

The dashboard needs more than a score: it needs to answer "why is this pump
risky today?". We compute exact tree contributions (TreeSHAP, via LightGBM's
``pred_contrib=True``) so each feature gets a signed push on the model's raw
score for one specific asset-day.

Contributions are in the model's raw score space (log-odds), not in calibrated
probability space. Calibration is monotonic, so the ranking and the direction of
each driver remain faithful; the dashboard shows the calibrated probability as
the risk number and these contributions as the explanation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

BASE_VALUE_COLUMN = "_base_value"


def tree_contributions(model: LGBMClassifier, features: pd.DataFrame) -> pd.DataFrame:
    """Return one signed contribution per feature, plus the model base value.

    The last column is LightGBM's base value. For every row,
    ``contributions.sum(axis=1)`` equals ``model.predict(features, raw_score=True)``.
    """
    if not hasattr(model, "booster_"):
        raise ValueError("model must be a fitted LGBMClassifier")
    feature_names = list(features.columns)
    raw = model.predict(features, pred_contrib=True)
    columns = [*feature_names, BASE_VALUE_COLUMN]
    contributions = pd.DataFrame(raw, columns=columns, index=features.index)
    return contributions


def top_drivers(
    contributions: pd.DataFrame,
    *,
    top_k: int = 5,
    positive_only: bool = False,
) -> pd.DataFrame:
    """Rank features by absolute contribution for each row.

    Returns one row per (input row, driver rank) with the feature name, its
    contribution, and the feature value when provided through ``feature_values``.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    feature_columns = [column for column in contributions.columns if column != BASE_VALUE_COLUMN]
    rows: list[dict[str, object]] = []

    values = contributions[feature_columns].to_numpy(dtype="float64")
    for row_index, (index, _) in enumerate(contributions.iterrows()):
        row = values[row_index]
        order = np.argsort(np.abs(row))[::-1]
        chosen: list[int] = []
        for feature_index in order:
            contribution = float(row[feature_index])
            if positive_only and contribution <= 0:
                continue
            chosen.append(int(feature_index))
            if len(chosen) == top_k:
                break

        for rank, feature_index in enumerate(chosen, start=1):
            rows.append(
                {
                    "row_index": index,
                    "rank": rank,
                    "feature": feature_columns[feature_index],
                    "contribution": float(row[feature_index]),
                    "direction": "increases_risk"
                    if row[feature_index] > 0
                    else "decreases_risk",
                }
            )

    return pd.DataFrame(rows)


def explain_rows(
    features: pd.DataFrame,
    contributions: pd.DataFrame,
    *,
    top_k: int = 5,
    positive_only: bool = False,
) -> pd.DataFrame:
    """Attach feature values to the top drivers for each explained row."""
    drivers = top_drivers(contributions, top_k=top_k, positive_only=positive_only)
    if drivers.empty:
        return drivers

    feat = features.reset_index(drop=True)
    contrib = contributions.reset_index(drop=True)
    raw_score = contrib.drop(columns=[BASE_VALUE_COLUMN]).sum(axis=1) + contrib[BASE_VALUE_COLUMN]

    out = drivers.copy()
    position_map = {index: pos for pos, index in enumerate(contributions.index)}
    mapped = out["row_index"].map(position_map)
    if mapped.isna().any():
        # Positional index (e.g. RangeIndex) may already be the position.
        mapped = out["row_index"]
    positions = mapped.astype("int64").to_numpy()

    out["feature_value"] = [
        float(feat.iloc[pos][feature]) if pd.notna(feat.iloc[pos][feature]) else np.nan
        for pos, feature in zip(positions, out["feature"], strict=True)
    ]
    out["base_value"] = contrib.iloc[positions][BASE_VALUE_COLUMN].to_numpy(dtype="float64")
    out["raw_score"] = raw_score.iloc[positions].to_numpy(dtype="float64")
    return out
