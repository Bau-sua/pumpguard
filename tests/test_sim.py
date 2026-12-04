"""Invariants the synthetic fleet must always satisfy.

These are not model tests. They protect the physics: if an invariant breaks,
every downstream number in the project becomes meaningless.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pumpguard.sim.config import SimulationConfig
from pumpguard.sim.failure_modes import SENSOR_KEYS
from pumpguard.sim.generator import build_timeline, generate_fleet_dataset
from pumpguard.sim.labels import add_failure_labels


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    cfg = SimulationConfig(
        n_equipment=4,
        months=2,
        seed=7,
        out_dir=tmp_path_factory.mktemp("raw"),
    )
    return cfg, generate_fleet_dataset(cfg)


def test_small_fleet_produces_all_tables(small_run):
    cfg, bundle = small_run
    readings = bundle["readings"]

    assert len(readings) == cfg.n_equipment * len(build_timeline(cfg))
    assert set(SENSOR_KEYS).issubset(readings.columns)
    assert {"operating_hours", "failure_in_7d", "failure_in_30d"}.issubset(readings.columns)
    assert readings["equipment_id"].nunique() == cfg.n_equipment
    assert (cfg.out_dir / "fact_sensor_readings.parquet").exists()
    assert (cfg.out_dir / "dim_equipment.csv").exists()
    assert (cfg.out_dir / "ground_truth" / "sim_latent_health.parquet").exists()


def test_sensor_values_are_physically_possible(small_run):
    _, bundle = small_run
    readings = bundle["readings"]

    for sensor in ("vibration", "pressure", "motor_current", "flow_rate"):
        assert readings[sensor].dropna().ge(0.0).all(), sensor
    assert readings["temperature"].dropna().between(-30.0, 220.0).all()


def test_operating_hours_are_monotonic(small_run):
    _, bundle = small_run
    readings = bundle["readings"].sort_values(["equipment_id", "timestamp"])

    for _, group in readings.groupby("equipment_id"):
        hours = group["operating_hours"].to_numpy()
        assert np.all(np.diff(hours) >= 0.0)


def test_equipment_is_down_right_after_a_failure(small_run):
    _, bundle = small_run
    failures = bundle["failures"]
    latent = bundle["latent"]

    for _, failure in failures.iterrows():
        after = latent[
            (latent["equipment_id"] == failure["equipment_id"])
            & (latent["timestamp"] > failure["failure_timestamp"])
            & (latent["timestamp"] <= failure["failure_timestamp"] + pd.Timedelta(hours=4))
        ]
        if not after.empty:
            assert (after["machine_state"] != 1).all()


def test_label_marks_only_the_window_before_failure():
    timestamps = pd.date_range("2026-01-01", periods=10, freq="h")
    readings = pd.DataFrame({"equipment_id": "PUMP-001", "timestamp": timestamps})
    failures = pd.DataFrame(
        {
            "equipment_id": ["PUMP-001"],
            "failure_timestamp": [pd.Timestamp("2026-01-01 05:00")],
        }
    )

    labelled = add_failure_labels(readings, failures, horizon_hours=3)
    positives = labelled.index[labelled["failure_in_0d"] == 1].tolist()

    # horizon_hours=3 -> the column is named failure_in_0d; rows are 2, 3, 4.
    assert positives == [2, 3, 4]
    assert labelled.loc[5, "failure_in_0d"] == 0
    assert labelled.loc[4, "time_to_failure_hours"] == pytest.approx(1.0)


def test_label_is_zero_between_two_failure_windows():
    timestamps = pd.date_range("2026-01-01", periods=400, freq="h")
    readings = pd.DataFrame({"equipment_id": "PUMP-001", "timestamp": timestamps})
    failures = pd.DataFrame(
        {
            "equipment_id": ["PUMP-001", "PUMP-001"],
            "failure_timestamp": [timestamps[100], timestamps[300]],
        }
    )

    labelled = add_failure_labels(readings, failures, horizon_hours=48)

    # Failure at t=100 is warned from t=52 to t=99; the second from 252 to 299.
    assert labelled.loc[52:99, "failure_in_2d"].eq(1).all()
    assert labelled.loc[252:299, "failure_in_2d"].eq(1).all()
    # After the first repair and before the second warning window: no warning.
    assert labelled.loc[100:251, "failure_in_2d"].eq(0).all()
