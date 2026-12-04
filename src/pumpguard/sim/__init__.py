"""Synthetic fleet simulator."""

from pumpguard.sim.config import SimulationConfig
from pumpguard.sim.failure_modes import MODES, SENSOR_KEYS, FailureMode
from pumpguard.sim.generator import generate_fleet_dataset
from pumpguard.sim.labels import add_failure_labels

__all__ = [
    "MODES",
    "SENSOR_KEYS",
    "FailureMode",
    "SimulationConfig",
    "add_failure_labels",
    "generate_fleet_dataset",
]
