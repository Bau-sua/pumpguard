"""Failure modes of oilfield pumps and their physical signatures.

The fleet does not fail at random. Each piece of equipment follows one
dominant degradation mechanism, and that mechanism leaves a signature on the
measured sensors as wear grows. This module is the "physics" of the
simulator: it decides what a bearing wearing out looks like compared to a
motor losing insulation, and how much the plant's preventive maintenance can
undo.

``wear`` is a latent health variable in ``[0, 1]``. ``0`` is as-good-as-new,
``1`` is functional failure. The sensor shift at wear ``w`` is
``delta * w ** exponent``; the exponent controls how late the symptom appears
(a bearing rumbles before it screams, a motor shorts out with little notice).
"""

from __future__ import annotations

from dataclasses import dataclass, field

SENSOR_KEYS: tuple[str, ...] = (
    "temperature",
    "vibration",
    "pressure",
    "motor_current",
    "flow_rate",
)


@dataclass(frozen=True)
class FailureMode:
    """One degradation mechanism and how it is observed."""

    key: str
    label: str
    prevalence: float
    """Share of the fleet prone to this mechanism (all prevalences sum to 1)."""

    duration_hours: float
    """Typical operating hours from healthy to failure at reference load."""

    downtime_hours: tuple[float, float]
    repair_cost_usd: tuple[float, float]

    pm_restoration: float
    """Fraction of accumulated wear removed by a preventive maintenance visit.

    Bearing wear is barely touched by greasing; an oil change largely resets
    lubrication degradation. This asymmetry is why a single maintenance policy
    cannot fit the whole fleet.
    """

    signature: dict[str, float] = field(default_factory=dict)
    exponent: float = 1.0
    extra_noise: dict[str, float] = field(default_factory=dict)
    oscillation: dict[str, float] = field(default_factory=dict)
    oscillation_period_hours: float = 72.0
    sudden: bool = False
    """True for failures with no usable precursor: the fleet's honest ceiling."""


MODES: dict[str, FailureMode] = {
    "bearing_wear": FailureMode(
        key="bearing_wear",
        label="Bearing wear",
        prevalence=0.25,
        duration_hours=5400.0,
        downtime_hours=(18.0, 60.0),
        repair_cost_usd=(4200.0, 12000.0),
        pm_restoration=0.25,
        signature={
            "vibration": 13.0,
            "temperature": 8.0,
            "motor_current": 3.0,
            "flow_rate": -5.0,
            "pressure": -0.3,
        },
        exponent=1.5,
        extra_noise={"vibration": 1.2},
    ),
    "lubrication_failure": FailureMode(
        key="lubrication_failure",
        label="Lubrication failure",
        prevalence=0.15,
        duration_hours=3400.0,
        downtime_hours=(12.0, 36.0),
        repair_cost_usd=(2500.0, 7000.0),
        pm_restoration=0.65,
        signature={
            "temperature": 19.0,
            "vibration": 4.5,
            "motor_current": 4.0,
            "flow_rate": -3.0,
            "pressure": -0.2,
        },
        exponent=1.3,
    ),
    "overheating": FailureMode(
        key="overheating",
        label="Overheating",
        prevalence=0.15,
        duration_hours=3800.0,
        downtime_hours=(8.0, 30.0),
        repair_cost_usd=(1800.0, 5500.0),
        pm_restoration=0.55,
        signature={
            "temperature": 27.0,
            "motor_current": 5.0,
            "flow_rate": -7.0,
            "vibration": 1.8,
            "pressure": -0.4,
        },
        exponent=1.2,
    ),
    "mechanical_looseness": FailureMode(
        key="mechanical_looseness",
        label="Mechanical looseness",
        prevalence=0.16,
        duration_hours=2900.0,
        downtime_hours=(16.0, 48.0),
        repair_cost_usd=(3000.0, 9000.0),
        pm_restoration=0.35,
        signature={
            "vibration": 16.0,
            "flow_rate": -8.0,
            "pressure": -0.8,
            "motor_current": 1.5,
        },
        exponent=1.4,
        oscillation={"vibration": 3.2},
        oscillation_period_hours=72.0,
        extra_noise={"flow_rate": 1.8},
    ),
    "motor_degradation": FailureMode(
        key="motor_degradation",
        label="Motor degradation",
        prevalence=0.13,
        duration_hours=2600.0,
        downtime_hours=(24.0, 72.0),
        repair_cost_usd=(6000.0, 18000.0),
        pm_restoration=0.20,
        signature={
            "motor_current": 10.0,
            "temperature": 11.0,
            "flow_rate": -11.0,
            "vibration": 3.0,
            "pressure": -0.5,
        },
        exponent=1.4,
        extra_noise={"motor_current": 1.6},
    ),
    "seal_leak": FailureMode(
        key="seal_leak",
        label="Seal leak",
        prevalence=0.06,
        duration_hours=3200.0,
        downtime_hours=(10.0, 30.0),
        repair_cost_usd=(1500.0, 4500.0),
        pm_restoration=0.15,
        signature={
            "pressure": -2.0,
            "flow_rate": -5.5,
            "temperature": 1.5,
            "motor_current": 1.0,
            "vibration": 0.4,
        },
        exponent=1.0,
    ),
    "sudden_electrical": FailureMode(
        key="sudden_electrical",
        label="Sudden electrical failure",
        prevalence=0.10,
        duration_hours=0.0,
        downtime_hours=(10.0, 36.0),
        repair_cost_usd=(2500.0, 8000.0),
        pm_restoration=0.0,
        sudden=True,
    ),
}

PREVALENCE_TOTAL = sum(mode.prevalence for mode in MODES.values())
if abs(PREVALENCE_TOTAL - 1.0) > 1e-9:
    raise ValueError(f"failure mode prevalences must sum to 1, got {PREVALENCE_TOTAL}")
