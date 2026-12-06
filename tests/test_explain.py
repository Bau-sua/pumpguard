"""Invariants for per-asset risk-driver explanations.

The key property: the explanation must add up. Each feature's contribution plus
LightGBM's base value must reconstruct the raw score that produced the risk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pumpguard.explain import BASE_VALUE_COLUMN, explain_rows, top_drivers, tree_contributions
from pumpguard.model import build_gradient_boosting


def _toy_frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "vibration_ma168": rng.normal(0, 1, 120),
            "hours_since_maintenance": rng.uniform(0, 2000, 120),
            "motor_current_ma168": rng.normal(0, 1, 120),
            "flow_rate_ma168": rng.normal(0, 1, 120),
        }
    )
    return frame


def _fitted_model(frame: pd.DataFrame):
    # A simple separable target so the tree has something real to learn.
    target = (
        (frame["vibration_ma168"] > 0.2).astype(int)
        + (frame["hours_since_maintenance"] > 1200).astype(int)
    )
    y = (target >= 1).astype("int8")
    model = build_gradient_boosting(seed=0, scale_pos_weight=1.0)
    model.fit(frame, y)
    return model


def test_contributions_reconstruct_raw_score() -> None:
    frame = _toy_frame()
    model = _fitted_model(frame)

    contributions = tree_contributions(model, frame)
    rebuilt = contributions.drop(columns=[BASE_VALUE_COLUMN]).sum(axis=1) + contributions[
        BASE_VALUE_COLUMN
    ]
    raw = pd.Series(model.predict(frame, raw_score=True), index=frame.index)

    assert list(contributions.columns) == [*frame.columns, BASE_VALUE_COLUMN]
    pd.testing.assert_series_equal(rebuilt, raw, check_names=False, rtol=1e-5, atol=1e-5)


def test_top_drivers_returns_requested_count_and_direction() -> None:
    frame = _toy_frame()
    model = _fitted_model(frame)
    contributions = tree_contributions(model, frame)

    drivers = top_drivers(contributions, top_k=2)

    assert set(drivers["rank"]) == {1, 2}
    assert drivers.groupby("row_index").size().eq(2).all()
    assert set(drivers["direction"]).issubset({"increases_risk", "decreases_risk"})


def test_explain_rows_attaches_feature_values() -> None:
    frame = _toy_frame().reset_index(drop=True)
    model = _fitted_model(frame)
    contributions = tree_contributions(model, frame)

    explained = explain_rows(frame, contributions, top_k=3)

    assert len(explained) == len(frame) * 3
    assert {"feature", "feature_value", "contribution", "base_value", "raw_score"}.issubset(
        explained.columns
    )
    # The reported feature value must match the actual row.
    sample = explained.iloc[0]
    row = int(sample["row_index"])
    assert sample["feature_value"] == frame.loc[row, sample["feature"]]


def test_positive_only_filters_negative_pushes() -> None:
    frame = _toy_frame()
    model = _fitted_model(frame)
    contributions = tree_contributions(model, frame)

    drivers = top_drivers(contributions, top_k=5, positive_only=True)

    assert (drivers["contribution"] > 0).all()
