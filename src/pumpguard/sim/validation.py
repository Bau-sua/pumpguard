"""Validate the synthetic fleet before anyone builds a model on top of it.

A simulation is only useful if it is (a) physically plausible and (b)
learnable. This module answers both questions with numbers instead of vibes:

1. Data quality: coverage, duplicates, missing values, impossible readings.
2. Failure process: how often the fleet fails, how, and how much it costs.
3. Warning horizon: how many failures carry a precursor at least 7 days early.
4. Discriminative power: how far the sensors move before a failure, per mode.
5. Univariate baselines: the AUC a single sensor already achieves.

That last point matters for the portfolio narrative: it separates "the data is
easy" from "the model is good".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pumpguard.sim.failure_modes import SENSOR_KEYS

PRE_FAILURE_WINDOW_HOURS = 48.0
HEALTHY_WEAR_LEVEL = 0.15


def _quantile_or_none(series: pd.Series, q: float) -> float | None:
    if series.empty:
        return None
    return round(float(series.quantile(q)), 1)


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC so validation does not need a modelling dependency."""
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    valid = ~np.isnan(scores)
    labels, scores = labels[valid], scores[valid]
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def build_validation_report(
    readings: pd.DataFrame,
    latent: pd.DataFrame,
    failures: pd.DataFrame,
    fleet_truth: pd.DataFrame,
    horizon_hours: int = 168,
) -> dict[str, object]:
    label_col = f"failure_in_{horizon_hours // 24}d"
    equipment_timeline = readings.groupby("equipment_id").size()

    merged = readings.merge(
        latent[["equipment_id", "timestamp", "wear_level", "machine_state"]],
        on=["equipment_id", "timestamp"],
        how="left",
    ).merge(
        fleet_truth[["equipment_id", "failure_mode", "failure_mode_label"]],
        on="equipment_id",
        how="left",
    )

    running = merged[merged["machine_state"] == 1]
    healthy = merged[(merged["wear_level"] < HEALTHY_WEAR_LEVEL) & (merged["machine_state"] == 1)]
    pre_failure = merged[
        (merged["time_to_failure_hours"] > 0)
        & (merged["time_to_failure_hours"] <= PRE_FAILURE_WINDOW_HOURS)
        & (merged["machine_state"] == 1)
    ]

    drift: dict[str, dict[str, float]] = {}
    for mode_key, mode_healthy in healthy.groupby("failure_mode"):
        mode_pre = pre_failure[pre_failure["failure_mode"] == mode_key]
        if mode_pre.empty:
            continue
        entry: dict[str, float] = {}
        for sensor in SENSOR_KEYS:
            sigma = float(mode_healthy[sensor].std())
            if sigma <= 0 or np.isnan(sigma):
                continue
            delta = float(mode_pre[sensor].mean() - mode_healthy[sensor].mean())
            entry[sensor] = round(delta / sigma, 2)
        drift[str(mode_key)] = dict(
            sorted(entry.items(), key=lambda item: abs(item[1]), reverse=True)
        )

    lead_times = failures.loc[
        failures["warning_lead_time_hours"].notna(), "warning_lead_time_hours"
    ].astype(float)

    report: dict[str, object] = {
        "data_quality": {
            "rows": int(len(readings)),
            "equipment": int(readings["equipment_id"].nunique()),
            "start": str(readings["timestamp"].min()),
            "end": str(readings["timestamp"].max()),
            "missing_fraction": round(float(readings[list(SENSOR_KEYS)].isna().mean().mean()), 5),
            "duplicate_keys": int(readings.duplicated(["equipment_id", "timestamp"]).sum()),
            "hours_per_equipment_min": int(equipment_timeline.min()),
            "hours_per_equipment_max": int(equipment_timeline.max()),
        },
        "failure_process": {
            "n_failures": int(len(failures)),
            "failures_by_mode": {
                str(k): int(v) for k, v in failures.groupby("failure_mode").size().items()
            },
            "failures_by_equipment": int(failures["equipment_id"].nunique()),
            "detectable_precursor_share": round(
                float(failures["detectable_precursor"].mean()), 4
            ),
            "total_downtime_hours": round(float(failures["downtime_hours"].sum()), 1),
            "total_repair_cost_usd": round(float(failures["repair_cost_usd"].sum()), 0),
            "median_repair_cost_usd": round(float(failures["repair_cost_usd"].median()), 0),
        },
        "warning_horizon": {
            "lead_time_p25_h": _quantile_or_none(lead_times, 0.25),
            "lead_time_median_h": _quantile_or_none(lead_times, 0.50),
            "lead_time_p75_h": _quantile_or_none(lead_times, 0.75),
        },
        "label_balance": {
            label_col: round(float(readings[label_col].mean()), 5),
            "rows_positive": int(readings[label_col].sum()),
        },
        "sensor_drift_vs_healthy_z": drift,
        "univariate_auc": {
            sensor: round(
                _roc_auc(running[label_col].to_numpy(), running[sensor].to_numpy()), 4
            )
            for sensor in SENSOR_KEYS
        },
        "univariate_auc_scope": (
            "running hours only; values below 0.5 mean the sensor falls before failure"
        ),
    }
    return report


def print_report(report: dict[str, object]) -> None:
    dq = report["data_quality"]
    fp = report["failure_process"]
    wh = report["warning_horizon"]
    lb = report["label_balance"]

    print("\n== Data quality ==")
    print(f"  rows={dq['rows']:,} equipment={dq['equipment']} ({dq['start']} -> {dq['end']})")
    print(f"  missing={dq['missing_fraction']:.2%} duplicates={dq['duplicate_keys']}")
    print(f"  hours/equipment: {dq['hours_per_equipment_min']}..{dq['hours_per_equipment_max']}")

    print("\n== Failure process ==")
    print(f"  failures={fp['n_failures']} on {fp['failures_by_equipment']} equipment")
    print(f"  detectable precursor={fp['detectable_precursor_share']:.1%}")
    downtime = fp["total_downtime_hours"]
    cost = fp["total_repair_cost_usd"]
    print(f"  downtime={downtime:,.0f} h  repair cost=USD {cost:,.0f}")
    for mode, count in fp["failures_by_mode"].items():
        print(f"    {mode:<24} {count}")

    print("\n== Warning horizon ==")
    print(
        f"  lead time (h) p25={wh['lead_time_p25_h']} median={wh['lead_time_median_h']}"
        f" p75={wh['lead_time_p75_h']}"
    )
    label = next(iter(lb))
    print(f"\n== Label ==\n  {label}: {lb[label]:.3%} positive ({lb['rows_positive']:,} rows)")

    print("\n== Sensor drift before failure (z vs healthy, per mode) ==")
    for mode, sensors in report["sensor_drift_vs_healthy_z"].items():
        top = list(sensors.items())[:3]
        pretty = ", ".join(f"{name} {value:+.2f}" for name, value in top)
        print(f"  {mode:<24} {pretty}")

    print("\n== Univariate AUC (single sensor, 7-day label, running hours) ==")
    print("   <0.5 means the sensor drops before failure")
    for sensor, auc in report["univariate_auc"].items():
        print(f"  {sensor:<15} {auc:.3f}")
