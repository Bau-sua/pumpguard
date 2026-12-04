"""Simulation configuration.

The whole synthetic fleet is a pure function of this configuration plus a seed,
so any run can be reproduced exactly from ``(config, seed)``. That is the
property that makes the dataset safe to keep out of version control.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters of one synthetic fleet run."""

    seed: int = 20260101
    n_equipment: int = 60
    months: int = 12
    start: str = "2025-01-01"
    freq_hours: int = 1

    # Sensor realism
    missing_rate: float = 0.012
    outlier_rate: float = 0.0009
    blackout_events_mean: float = 4.0

    # Maintenance policy actually executed by the plant. The point of the
    # project is to beat this blind, usage-based policy with a risk model.
    pm_interval_hours_range: tuple[float, float] = (1800.0, 2800.0)
    pm_downtime_hours_range: tuple[float, float] = (4.0, 12.0)

    out_dir: Path = Path("data/raw")

    def __post_init__(self) -> None:
        if self.n_equipment < 1:
            raise ValueError("n_equipment must be >= 1")
        if self.months < 1:
            raise ValueError("months must be >= 1")
        if self.freq_hours != 1:
            raise ValueError("only hourly sampling is supported by the simulator")
        if not 0.0 <= self.missing_rate < 1.0:
            raise ValueError("missing_rate must be in [0, 1)")
        if not 0.0 <= self.outlier_rate < 1.0:
            raise ValueError("outlier_rate must be in [0, 1)")
