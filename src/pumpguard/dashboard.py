"""Dashboard-facing decisions: ranking, alerting, prioritisation and history.

The Streamlit app is a thin view. Everything that decides *what* it shows lives
here, so it can be tested without starting a server:

* ``rank_fleet`` orders the fleet by calibrated risk for one asset-day.
* ``flag_alerts`` and ``alerts`` apply the operating threshold.
* ``priority_ranking`` turns risk into an inspection order using criticality.
* ``degradation_window`` and ``drivers_for`` slice the history and the "why".

The risk number is the Platt-calibrated probability of a failure in the next
seven days. The priority score is **not** a model output: it is an explicit
business policy that trades risk against production criticality, documented in
``CRITICALITY_WEIGHTS`` so a planner can argue with it.
"""

from __future__ import annotations

import pandas as pd

EQUIPMENT_COL = "equipment_id"
DATE_COLUMN = "snapshot_date"
RISK_COLUMN = "risk_7d"
CRITICALITY_COLUMN = "criticality"

# A failure on a critical asset costs production, not just a repair. The
# weights are policy, not physics: they are easy to change and easy to defend.
CRITICALITY_WEIGHTS: dict[str, float] = {"A": 1.5, "B": 1.0, "C": 0.6}
DEFAULT_CRITICALITY_WEIGHT = 1.0

# Short, operator-facing names for the model features shown as risk drivers.
FEATURE_LABELS: dict[str, str] = {
    "vibration_ma168": "Vibration (7-day avg)",
    "vibration_ma24": "Vibration (24 h avg)",
    "vibration_z": "Vibration vs baseline (z)",
    "vibration_resid": "Vibration vs baseline",
    "temperature_ma168": "Temperature (7-day avg)",
    "temperature_ma24": "Temperature (24 h avg)",
    "temperature_z": "Temperature vs baseline (z)",
    "temperature_resid": "Temperature vs baseline",
    "motor_current_ma168": "Motor current (7-day avg)",
    "motor_current_ma24": "Motor current (24 h avg)",
    "flow_rate_ma168": "Flow rate (7-day avg)",
    "flow_rate_ma24": "Flow rate (24 h avg)",
    "flow_cv_24": "Flow instability (24 h)",
    "pressure_ma168": "Pressure (7-day avg)",
    "pressure_ratio": "Pressure vs rated",
    "hours_since_maintenance": "Hours since maintenance",
    "offline_hours_24": "Offline hours (24 h)",
    "load_proxy": "Load trend (24 h vs 7 days)",
}


EVALUATION_KEYS: tuple[str, ...] = (
    "pr_auc",
    "pr_auc_lift",
    "precision_at_5",
    "recall_at_5",
    "brier",
)


def feature_label(name: str) -> str:
    """Operator-facing label for a feature, falling back to its raw name."""
    return FEATURE_LABELS.get(name, name)


def evaluation_summary(metrics: dict[str, object]) -> dict[str, dict[str, float]]:
    """Test metrics the dashboard captions need, read from ``model_metrics.json``.

    ``train_model.py`` nests the test block under ``test_metrics``; a flat
    payload is also accepted so the dashboard does not silently lose its
    context if the training output shape changes.
    """
    block = metrics.get("test_metrics")
    if not isinstance(block, dict):
        block = metrics

    summary: dict[str, dict[str, float]] = {}
    for name in ("calendar", "logistic", "lightgbm"):
        values = block.get(name)
        if not isinstance(values, dict):
            continue
        summary[name] = {
            key: float(values[key]) for key in EVALUATION_KEYS if key in values
        }
    return summary


def fleet_for_day(scores: pd.DataFrame, date: str | pd.Timestamp) -> pd.DataFrame:
    """All asset rows for one snapshot day, unsorted and index-reset."""
    missing = {EQUIPMENT_COL, DATE_COLUMN, RISK_COLUMN}.difference(scores.columns)
    if missing:
        raise KeyError(f"scores is missing required columns: {sorted(missing)}")

    frame = scores.copy()
    stamps = pd.to_datetime(frame[DATE_COLUMN])
    target = pd.Timestamp(date).normalize()
    day = frame[stamps.dt.normalize() == target]
    if day.empty:
        raise ValueError(f"no scored assets for {target.date()}")
    return day.reset_index(drop=True)


def rank_fleet(
    scores: pd.DataFrame,
    *,
    date: str | pd.Timestamp,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Order one day's fleet by risk, highest first, with a 1-based ``rank``."""
    day = fleet_for_day(scores, date)
    day = day.sort_values(
        [RISK_COLUMN, EQUIPMENT_COL], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    day.insert(0, "rank", range(1, len(day) + 1))
    if top_n is not None:
        if top_n < 1:
            raise ValueError("top_n must be >= 1")
        day = day.head(top_n).copy()
    return day


def flag_alerts(ranked: pd.DataFrame, *, threshold: float) -> pd.DataFrame:
    """Add an ``alert`` flag: risk at or above the operating threshold."""
    out = ranked.copy()
    out["alert"] = out[RISK_COLUMN] >= float(threshold)
    return out


def alerts(ranked: pd.DataFrame, *, threshold: float) -> pd.DataFrame:
    """The alert list for one day: flagged assets, riskiest first."""
    flagged = flag_alerts(ranked, threshold=threshold)
    return flagged[flagged["alert"]].reset_index(drop=True)


def priority_ranking(
    ranked: pd.DataFrame,
    *,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Inspection order: calibrated risk scaled by asset criticality.

    ``priority_score = risk_7d × criticality_weight``. Ties fall back to raw
    risk, then to the asset id, so the order is deterministic.
    """
    merged_weights = {**CRITICALITY_WEIGHTS, **(weights or {})}
    out = ranked.copy()
    if CRITICALITY_COLUMN in out.columns:
        out["criticality_weight"] = (
            out[CRITICALITY_COLUMN].map(merged_weights).fillna(DEFAULT_CRITICALITY_WEIGHT)
        )
    else:
        out["criticality_weight"] = DEFAULT_CRITICALITY_WEIGHT
    out["priority_score"] = out[RISK_COLUMN] * out["criticality_weight"]
    out = out.sort_values(
        ["priority_score", RISK_COLUMN, EQUIPMENT_COL],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    out.insert(0, "priority_rank", range(1, len(out) + 1))
    return out


def degradation_window(
    history: pd.DataFrame,
    equipment_id: str,
    *,
    end: str | pd.Timestamp,
    days: int,
    timestamp_column: str = "timestamp",
) -> pd.DataFrame:
    """Hourly history for one asset in ``(end - days, end]``, oldest first."""
    if days < 1:
        raise ValueError("days must be >= 1")
    frame = history[history[EQUIPMENT_COL] == equipment_id].copy()
    if frame.empty:
        raise ValueError(f"no history for {equipment_id}")

    stamps = pd.to_datetime(frame[timestamp_column])
    stop = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
    start = stop - pd.Timedelta(days=days)
    mask = (stamps >= start) & (stamps < stop)
    return (
        frame.loc[mask]
        .sort_values(timestamp_column, kind="mergesort")
        .reset_index(drop=True)
    )


def drivers_for(
    drivers: pd.DataFrame,
    equipment_id: str,
    *,
    date: str | pd.Timestamp,
    top: int | None = None,
) -> pd.DataFrame:
    """The stored risk drivers for one asset-day, strongest push first."""
    target = pd.Timestamp(date).normalize()
    stamps = pd.to_datetime(drivers[DATE_COLUMN]).dt.normalize()
    mask = (drivers[EQUIPMENT_COL] == equipment_id) & (stamps == target)
    selected = drivers.loc[mask].sort_values("rank", kind="mergesort")
    if top is not None:
        selected = selected.head(top)
    return selected.reset_index(drop=True)


def driver_text(drivers: pd.DataFrame, *, top: int = 3) -> str:
    """One-line, human-readable driver summary for a table cell."""
    if drivers.empty:
        return "no positive drivers"
    parts: list[str] = []
    for row in drivers.head(top).itertuples(index=False):
        if pd.isna(row.feature_value):
            value = "n/a"
        elif abs(row.feature_value) >= 100:
            value = f"{row.feature_value:,.0f}"
        else:
            value = f"{row.feature_value:,.1f}"
        parts.append(
            f"{feature_label(str(row.feature))} {value} ({row.contribution:+.2f})"
        )
    return " · ".join(parts)
