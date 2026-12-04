"""Run the whole synthetic fleet and write the tables.

Output layout mirrors how the data would actually arrive:

    data/raw/
        dim_equipment.csv              asset master data (CMMS)
        fact_sensor_readings.parquet   hourly SCADA telemetry
        fact_maintenance_events.parquet work orders (preventive + corrective)
        fact_failures.parquet          failure log
        simulation_summary.json        config + headline stats
        ground_truth/                  analysis only, never model input
            sim_equipment_truth.csv
            sim_latent_health.parquet

The split between the fact tables and the asset dimension is not cosmetic:
it is the shape a real historian/CMMS integration produces, and it keeps
static attributes out of a 500k-row table.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from pumpguard.sim.config import SimulationConfig
from pumpguard.sim.failure_modes import MODES, SENSOR_KEYS, FailureMode
from pumpguard.sim.fleet import Equipment, build_fleet, fleet_metadata_frame, fleet_truth_frame
from pumpguard.sim.labels import add_failure_labels

# Sensor noise at nominal load, in engineering units.
SENSOR_NOISE: dict[str, float] = {
    "temperature": 1.1,
    "vibration": 0.16,
    "pressure": 0.13,
    "motor_current": 0.7,
    "flow_rate": 1.6,
}

WARNING_WEAR_LEVEL = 0.70
"""Wear level at which a competent condition-monitoring practice would notice."""

STATE_STOPPED = 0
STATE_RUNNING = 1
STATE_PREVENTIVE = 2
STATE_DOWN = 3
STATE_FAILURE = 4


def build_timeline(cfg: SimulationConfig) -> pd.DatetimeIndex:
    start = pd.Timestamp(cfg.start)
    end = start + pd.DateOffset(months=cfg.months)
    return pd.date_range(start, end, freq=f"{cfg.freq_hours}h", inclusive="left")


def plant_load(t: pd.DatetimeIndex) -> np.ndarray:
    """Production demand seen by the pumps: daily, weekly and campaign cycles.

    This is the confounder the whole project hinges on. A pump reading 72 degC
    at full load is healthy; the same pump at idle is not. Any useful model has
    to condition on operating context instead of comparing raw thresholds.
    """
    minutes = np.arange(len(t), dtype=float)
    hour = t.hour.to_numpy().astype(float)
    day_of_week = t.day_of_week.to_numpy().astype(float)

    daily = 0.70 + 0.25 * np.sin(2.0 * np.pi * (hour - 9.0) / 24.0)
    weekly = np.where(day_of_week >= 5, 0.90, 1.0)
    campaign = 1.0 + 0.09 * np.sin(2.0 * np.pi * minutes / (24.0 * 47.0))
    return np.clip(daily * weekly * campaign, 0.30, 1.0)


def seasonal_ambient(t: pd.DatetimeIndex) -> np.ndarray:
    """Southern-hemisphere ambient temperature, peaking in mid-January."""
    day_of_year = t.day_of_year.to_numpy().astype(float)
    return 20.0 + 9.5 * np.cos(2.0 * np.pi * (day_of_year - 15.0) / 365.25)


def _running_schedule(n: int, rng: np.random.Generator) -> np.ndarray:
    running = np.ones(n, dtype=bool)
    for _ in range(int(rng.poisson(10.0))):
        start = int(rng.integers(0, max(1, n - 12)))
        duration = int(rng.integers(2, 10))
        running[start : start + duration] = False
    return running


def _blackout_mask(n: int, rng: np.random.Generator, mean_events: float) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for _ in range(int(rng.poisson(mean_events))):
        start = int(rng.integers(0, max(1, n - 12)))
        duration = int(rng.integers(4, 13))
        mask[start : start + duration] = True
    return mask


def _offline_reading(eq: Equipment, ambient: float, rng: np.random.Generator) -> np.ndarray:
    return np.array(
        [
            ambient + 8.0 + 0.3 * eq.temperature_offset + float(rng.normal(0.0, 1.2)),
            0.12 + abs(float(rng.normal(0.0, 0.05))),
            11.6 + 0.2 * eq.pressure_offset + float(rng.normal(0.0, 0.12)),
            0.0,
            0.0,
        ],
        dtype=float,
    )


def _running_reading(
    eq: Equipment,
    mode: FailureMode,
    wear: float,
    load: float,
    ambient: float,
    noise: np.ndarray,
    step: int,
) -> np.ndarray:
    temperature = 58.0 + 16.0 * load + 0.35 * (ambient - 20.0) + eq.temperature_offset
    vibration = 1.9 + 1.1 * load + eq.vibration_offset
    pressure = 11.2 + 1.6 * load + eq.pressure_offset
    motor_current = 34.0 + 16.0 * load + eq.current_offset
    flow_rate = 86.0 + 18.0 * load + eq.flow_offset

    base = {
        "temperature": temperature,
        "vibration": vibration,
        "pressure": pressure,
        "motor_current": motor_current,
        "flow_rate": flow_rate,
    }

    if wear > 0.0:
        shaped = wear**mode.exponent
        for sensor, delta in mode.signature.items():
            base[sensor] += delta * shaped
        for sensor, amplitude in mode.oscillation.items():
            phase = 2.0 * math.pi * step / mode.oscillation_period_hours + eq.oscillation_phase
            base[sensor] += amplitude * wear * math.sin(phase)

    values = np.empty(len(SENSOR_KEYS), dtype=float)
    for j, sensor in enumerate(SENSOR_KEYS):
        sigma = SENSOR_NOISE[sensor] * (1.0 + mode.extra_noise.get(sensor, 0.0) * wear)
        values[j] = base[sensor] + sigma * noise[j]

    values[0] = float(np.clip(values[0], -30.0, 220.0))
    values[1] = max(0.02, values[1])
    values[2] = max(0.0, values[2])
    values[3] = max(0.0, values[3])
    values[4] = max(0.0, values[4])
    return values


def simulate_equipment(
    eq: Equipment,
    t: pd.DatetimeIndex,
    load_plant: np.ndarray,
    ambient: np.ndarray,
    cfg: SimulationConfig,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Simulate one asset hour by hour and return its tables."""
    mode = MODES[eq.failure_mode]
    n = len(t)

    running_ok = _running_schedule(n, rng)
    blackout = _blackout_mask(n, rng, cfg.blackout_events_mean)
    load = np.clip(load_plant * eq.load_bias, 0.25, 1.0)

    noise = rng.normal(0.0, 1.0, size=(n, len(SENSOR_KEYS)))
    missing = rng.random(size=(n, len(SENSOR_KEYS))) < cfg.missing_rate
    outliers = rng.random(size=n) < cfg.outlier_rate
    spike = rng.uniform(1.25, 1.9, size=n)

    readings = np.full((n, len(SENSOR_KEYS)), np.nan, dtype=float)
    wear_path = np.zeros(n, dtype=float)
    state = np.zeros(n, dtype=np.int8)
    operating_hours = np.zeros(n, dtype=float)
    cycle_id = np.zeros(n, dtype=np.int32)

    wear = eq.initial_wear
    cumulative_hours = eq.initial_operating_hours
    hours_since_pm = 0.0
    down_until = -1
    reset_wear_at = -1
    warning_index: int | None = None
    cycle = 0

    failures: list[dict[str, object]] = []
    events: list[dict[str, object]] = []

    for i in range(n):
        if reset_wear_at >= 0 and i >= reset_wear_at:
            wear = 0.0
            hours_since_pm = 0.0
            warning_index = None
            reset_wear_at = -1
            cycle += 1

        if i < down_until or not running_ok[i]:
            state[i] = STATE_DOWN if i < down_until else STATE_STOPPED
            operating_hours[i] = cumulative_hours
            wear_path[i] = wear
            cycle_id[i] = cycle
            readings[i] = _offline_reading(eq, ambient[i], rng)
            continue

        state[i] = STATE_RUNNING
        cumulative_hours += 1.0
        hours_since_pm += 1.0
        operating_hours[i] = cumulative_hours

        failed = False
        if mode.sudden:
            failed = bool(rng.random() < eq.hazard_per_hour)
        else:
            wear += (1.0 / eq.wear_hours) * (0.55 + 0.80 * load[i]) * eq.env_factor
            if wear >= 1.0:
                wear = 1.0
                failed = True
            elif warning_index is None and wear >= WARNING_WEAR_LEVEL:
                warning_index = i

        sensor_wear = 1.0 if failed else wear
        wear_path[i] = wear

        if failed:
            downtime = float(rng.uniform(*mode.downtime_hours))
            cost = float(rng.uniform(*mode.repair_cost_usd))
            lead_time = None if mode.sudden or warning_index is None else float(i - warning_index)
            state[i] = STATE_FAILURE
            failures.append(
                {
                    "equipment_id": eq.equipment_id,
                    "failure_timestamp": t[i],
                    "failure_mode": mode.key,
                    "failure_mode_label": mode.label,
                    "downtime_hours": round(downtime, 2),
                    "repair_cost_usd": round(cost, 2),
                    "operating_hours_at_failure": round(cumulative_hours, 0),
                    "warning_lead_time_hours": lead_time,
                    "detectable_precursor": bool(lead_time is not None and lead_time >= 168.0),
                }
            )
            events.append(
                {
                    "timestamp": t[i],
                    "event_type": "corrective",
                    "failure_mode": mode.key,
                    "downtime_hours": round(downtime, 2),
                    "cost_usd": round(cost, 2),
                    "operating_hours_at_event": round(cumulative_hours, 0),
                }
            )
            down_until = i + max(1, int(round(downtime)))
            reset_wear_at = down_until
            warning_index = None

        elif hours_since_pm >= eq.pm_interval_hours:
            downtime = float(rng.uniform(*cfg.pm_downtime_hours_range))
            cost = float(rng.uniform(400.0, 1500.0))
            state[i] = STATE_PREVENTIVE
            events.append(
                {
                    "timestamp": t[i],
                    "event_type": "preventive",
                    "failure_mode": "",
                    "downtime_hours": round(downtime, 2),
                    "cost_usd": round(cost, 2),
                    "operating_hours_at_event": round(cumulative_hours, 0),
                }
            )
            down_until = i + max(1, int(round(downtime)))
            hours_since_pm = 0.0
            wear *= 1.0 - mode.pm_restoration
            if warning_index is not None and wear < WARNING_WEAR_LEVEL:
                warning_index = None
            wear_path[i] = wear
            sensor_wear = wear

        cycle_id[i] = cycle
        readings[i] = _running_reading(eq, mode, sensor_wear, load[i], ambient[i], noise[i], i)

    readings[missing] = np.nan
    readings[blackout, :] = np.nan
    readings[outliers, :] *= spike[outliers, None]

    readings_frame = pd.DataFrame(readings, columns=list(SENSOR_KEYS))
    readings_frame.insert(0, "equipment_id", eq.equipment_id)
    readings_frame.insert(1, "timestamp", t)
    readings_frame["operating_hours"] = operating_hours

    latent_frame = pd.DataFrame(
        {
            "equipment_id": eq.equipment_id,
            "timestamp": t,
            "wear_level": wear_path,
            "machine_state": state,
            "cycle_id": cycle_id,
            "operating_hours": operating_hours,
        }
    )

    for failure in failures:
        failure["failure_id"] = f"{eq.equipment_id}-F{len(failures):02d}"
    for j, event in enumerate(events):
        event["equipment_id"] = eq.equipment_id
        event["event_id"] = f"{eq.equipment_id}-E{j:03d}"

    return {
        "readings": readings_frame,
        "latent": latent_frame,
        "failures": failures,
        "events": events,
    }


def generate_fleet_dataset(cfg: SimulationConfig) -> dict[str, object]:
    """Run the full simulation and persist every table.

    Returns the in-memory frames so notebooks and tests can use them without
    re-reading from disk.
    """
    rng = np.random.default_rng(cfg.seed)
    t = build_timeline(cfg)
    load_plant = plant_load(t)
    ambient = seasonal_ambient(t)
    fleet = build_fleet(cfg, rng)

    reading_frames: list[pd.DataFrame] = []
    latent_frames: list[pd.DataFrame] = []
    failures: list[dict[str, object]] = []
    events: list[dict[str, object]] = []

    for eq in fleet:
        eq_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
        result = simulate_equipment(eq, t, load_plant, ambient, cfg, eq_rng)
        reading_frames.append(result["readings"])
        latent_frames.append(result["latent"])
        failures.extend(result["failures"])
        events.extend(result["events"])

    readings = pd.concat(reading_frames, ignore_index=True)
    latent = pd.concat(latent_frames, ignore_index=True)
    failures_frame = pd.DataFrame(failures)
    events_frame = pd.DataFrame(events)

    if not failures_frame.empty:
        failures_frame = failures_frame.sort_values("failure_timestamp")
        failures_frame = failures_frame.reset_index(drop=True)
    if not events_frame.empty:
        events_frame = events_frame.sort_values(["equipment_id", "timestamp"])
        events_frame = events_frame.reset_index(drop=True)

    labelled = add_failure_labels(readings, failures_frame, horizon_hours=168)
    labelled = add_failure_labels(labelled, failures_frame, horizon_hours=720)

    out_dir = Path(cfg.out_dir)
    truth_dir = out_dir / "ground_truth"
    truth_dir.mkdir(parents=True, exist_ok=True)

    labelled.sort_values(["equipment_id", "timestamp"]).to_parquet(
        out_dir / "fact_sensor_readings.parquet", index=False
    )
    fleet_metadata_frame(fleet).to_csv(out_dir / "dim_equipment.csv", index=False)
    events_frame.to_parquet(out_dir / "fact_maintenance_events.parquet", index=False)
    failures_frame.to_parquet(out_dir / "fact_failures.parquet", index=False)
    latent.to_parquet(truth_dir / "sim_latent_health.parquet", index=False)
    fleet_truth_frame(fleet).to_csv(truth_dir / "sim_equipment_truth.csv", index=False)

    summary = _summarise(cfg, labelled, failures_frame, events_frame, fleet)
    (out_dir / "simulation_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    return {
        "readings": labelled,
        "latent": latent,
        "failures": failures_frame,
        "events": events_frame,
        "fleet": fleet_metadata_frame(fleet),
        "fleet_truth": fleet_truth_frame(fleet),
        "summary": summary,
    }


def _summarise(
    cfg: SimulationConfig,
    readings: pd.DataFrame,
    failures: pd.DataFrame,
    events: pd.DataFrame,
    fleet: list[Equipment],
) -> dict[str, object]:
    n_rows = len(readings)
    missing_fraction = float(readings[list(SENSOR_KEYS)].isna().mean().mean())
    sensor_ranges = {
        sensor: {
            "min": round(float(readings[sensor].min()), 3),
            "p01": round(float(readings[sensor].quantile(0.01)), 3),
            "median": round(float(readings[sensor].median()), 3),
            "p99": round(float(readings[sensor].quantile(0.99)), 3),
            "max": round(float(readings[sensor].max()), 3),
        }
        for sensor in SENSOR_KEYS
    }
    by_mode = (
        failures.groupby("failure_mode").size().sort_values(ascending=False).to_dict()
        if not failures.empty
        else {}
    )
    return {
        "config": {**asdict(cfg), "out_dir": str(cfg.out_dir)},
        "n_equipment": len(fleet),
        "n_rows": n_rows,
        "start": str(readings["timestamp"].min()),
        "end": str(readings["timestamp"].max()),
        "missing_fraction": round(missing_fraction, 5),
        "sensor_ranges": sensor_ranges,
        "n_failures": int(len(failures)),
        "failures_by_mode": {str(k): int(v) for k, v in by_mode.items()},
        "n_preventive_events": int((events["event_type"] == "preventive").sum())
        if not events.empty
        else 0,
        "positive_rate_7d": round(float(readings["failure_in_7d"].mean()), 5),
        "positive_rate_30d": round(float(readings["failure_in_30d"].mean()), 5),
        "detectable_precursor_share": round(
            float(failures["detectable_precursor"].mean()), 4
        )
        if not failures.empty
        else 0.0,
    }
