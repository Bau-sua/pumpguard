"""Fleet composition: who the equipment is and how it was built.

Asset metadata deliberately does not reveal the degradation mechanism. A real
CMMS does not know that a pump is "prone to bearing wear"; knowing it would
leak the target into the features. The mechanism lives in the ground-truth
table instead, and only the analyst (not the model) gets to read it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from pumpguard.sim.config import SimulationConfig
from pumpguard.sim.failure_modes import MODES

SITE_WEAR_FACTOR: dict[str, float] = {
    "North Field": 1.08,
    "Central Station": 1.00,
    "South Plant": 0.94,
}

PUMP_SPECS: dict[str, dict[str, float]] = {
    "ESP": {
        "rated_flow_m3h": 150.0,
        "rated_pressure_bar": 18.0,
        "rated_power_kw": 120.0,
        "share": 0.35,
    },
    "SRP": {
        "rated_flow_m3h": 45.0,
        "rated_pressure_bar": 12.0,
        "rated_power_kw": 45.0,
        "share": 0.30,
    },
    "PCP": {
        "rated_flow_m3h": 70.0,
        "rated_pressure_bar": 10.0,
        "rated_power_kw": 55.0,
        "share": 0.20,
    },
    "Booster": {
        "rated_flow_m3h": 220.0,
        "rated_pressure_bar": 25.0,
        "rated_power_kw": 200.0,
        "share": 0.15,
    },
}

MANUFACTURERS = ("Aker", "Bornemann", "Ksb", "Netzsch", "Weatherford", "Schlumberger")
CRITICALITY_PROBS = (0.28, 0.44, 0.28)
CRITICALITY_LEVELS = ("A", "B", "C")


@dataclass
class Equipment:
    equipment_id: str
    site: str
    pump_type: str
    criticality: str
    manufacturer: str
    install_date: date
    rated_flow_m3h: float
    rated_pressure_bar: float
    rated_power_kw: float

    # Degradation mechanism (ground truth, never a model feature)
    failure_mode: str

    # Per-unit physics
    wear_hours: float
    initial_wear: float
    initial_operating_hours: float
    load_bias: float
    env_factor: float
    hazard_per_hour: float

    # Sensor biases and oscillation phase
    temperature_offset: float
    vibration_offset: float
    pressure_offset: float
    current_offset: float
    flow_offset: float
    oscillation_phase: float

    # Maintenance policy executed by the plant
    pm_interval_hours: float
    extras: dict[str, float] = field(default_factory=dict)


def build_fleet(cfg: SimulationConfig, rng: np.random.Generator) -> list[Equipment]:
    mode_keys = list(MODES)
    mode_p = np.array([MODES[k].prevalence for k in mode_keys], dtype=float)
    mode_p = mode_p / mode_p.sum()

    pump_keys = list(PUMP_SPECS)
    pump_p = np.array([PUMP_SPECS[k]["share"] for k in pump_keys], dtype=float)
    pump_p = pump_p / pump_p.sum()

    site_keys = list(SITE_WEAR_FACTOR)
    site_p = np.array([0.40, 0.35, 0.25], dtype=float)

    start = pd.Timestamp(cfg.start).date()
    fleet: list[Equipment] = []

    for idx in range(cfg.n_equipment):
        site = str(rng.choice(site_keys, p=site_p))
        pump_type = str(rng.choice(pump_keys, p=pump_p))
        mode_key = str(rng.choice(mode_keys, p=mode_p))
        mode = MODES[mode_key]

        specs = PUMP_SPECS[pump_type]
        install = date(2015, 1, 1) + timedelta(days=int(rng.integers(0, 3400)))
        # Roughly 92% availability, so nameplate hours exceed running hours.
        age_hours = max(0.0, (start - install).days * 24.0 * 0.92)

        env_factor = SITE_WEAR_FACTOR[site]
        wear_hours = mode.duration_hours * float(rng.uniform(0.68, 1.38))
        if mode.sudden:
            wear_hours = float(rng.uniform(4500.0, 7500.0))

        criticality = str(rng.choice(CRITICALITY_LEVELS, p=CRITICALITY_PROBS))

        fleet.append(
            Equipment(
                equipment_id=f"PUMP-{idx + 1:03d}",
                site=site,
                pump_type=pump_type,
                criticality=criticality,
                manufacturer=str(rng.choice(MANUFACTURERS)),
                install_date=install,
                rated_flow_m3h=specs["rated_flow_m3h"] * float(rng.uniform(0.9, 1.1)),
                rated_pressure_bar=specs["rated_pressure_bar"] * float(rng.uniform(0.9, 1.1)),
                rated_power_kw=specs["rated_power_kw"] * float(rng.uniform(0.9, 1.1)),
                failure_mode=mode_key,
                wear_hours=wear_hours,
                initial_wear=0.0 if mode.sudden else float(rng.uniform(0.0, 0.5)),
                initial_operating_hours=age_hours,
                load_bias=float(np.clip(rng.normal(1.0, 0.06), 0.85, 1.15)),
                env_factor=env_factor,
                hazard_per_hour=1.0 / wear_hours if mode.sudden else 0.0,
                temperature_offset=float(rng.normal(0.0, 2.5)),
                vibration_offset=float(rng.normal(0.0, 0.35)),
                pressure_offset=float(rng.normal(0.0, 0.35)),
                current_offset=float(rng.normal(0.0, 2.2)),
                flow_offset=float(rng.normal(0.0, 4.5)),
                oscillation_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
                pm_interval_hours=float(rng.uniform(*cfg.pm_interval_hours_range)),
            )
        )

    return fleet


def fleet_metadata_frame(fleet: list[Equipment]) -> pd.DataFrame:
    """What a CMMS would know about the asset, with no target leakage."""
    return pd.DataFrame(
        {
            "equipment_id": [e.equipment_id for e in fleet],
            "site": [e.site for e in fleet],
            "pump_type": [e.pump_type for e in fleet],
            "criticality": [e.criticality for e in fleet],
            "manufacturer": [e.manufacturer for e in fleet],
            "install_date": [e.install_date.isoformat() for e in fleet],
            "rated_flow_m3h": [round(e.rated_flow_m3h, 1) for e in fleet],
            "rated_pressure_bar": [round(e.rated_pressure_bar, 2) for e in fleet],
            "rated_power_kw": [round(e.rated_power_kw, 1) for e in fleet],
            "operating_hours_at_start": [round(e.initial_operating_hours, 0) for e in fleet],
        }
    )


def fleet_truth_frame(fleet: list[Equipment]) -> pd.DataFrame:
    """Simulation internals. Analysis only: never join these into features."""
    return pd.DataFrame(
        {
            "equipment_id": [e.equipment_id for e in fleet],
            "failure_mode": [e.failure_mode for e in fleet],
            "failure_mode_label": [MODES[e.failure_mode].label for e in fleet],
            "wear_hours": [round(e.wear_hours, 1) for e in fleet],
            "initial_wear": [round(e.initial_wear, 4) for e in fleet],
            "env_factor": [e.env_factor for e in fleet],
            "pm_interval_hours": [round(e.pm_interval_hours, 1) for e in fleet],
        }
    )
