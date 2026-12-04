"""Build the supervised target from the event log.

The modelling question is forward-looking: *at time t, will this equipment
fail within the next H hours?* The label must therefore only look forward,
and must never bridge a repair. If a failure happens at ``T``, the rows in
``[T - H, T)`` are positive: those are exactly the hours in which a warning
would still be actionable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_failure_labels(
    readings: pd.DataFrame,
    failures: pd.DataFrame,
    horizon_hours: int = 168,
    equipment_col: str = "equipment_id",
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """Return ``readings`` with a forward-looking failure label.

    Adds:
        ``failure_in_{d}d``: 1 when a failure occurs in ``(t, t + horizon]``.
        ``time_to_failure_hours``: hours until that failure, ``inf`` elsewhere.
    """
    if horizon_hours <= 0:
        raise ValueError("horizon_hours must be positive")

    days = horizon_hours // 24
    label_col = f"failure_in_{days}d"
    horizon = np.timedelta64(horizon_hours, "h")

    df = readings.sort_values([equipment_col, timestamp_col]).copy()
    df[label_col] = np.int8(0)
    df["time_to_failure_hours"] = np.inf

    if failures.empty:
        return df

    per_equipment = (
        failures.assign(**{timestamp_col: pd.to_datetime(failures["failure_timestamp"])})
        .groupby(equipment_col)[timestamp_col]
        .apply(list)
        .to_dict()
    )

    for eq_id, group in df.groupby(equipment_col, sort=False):
        failure_times = per_equipment.get(eq_id)
        if not failure_times:
            continue

        times = group[timestamp_col].to_numpy(dtype="datetime64[ns]")
        index = group.index
        labels = np.zeros(len(group), dtype=np.int8)
        ttf = np.full(len(group), np.inf)

        for failure_ts in failure_times:
            failure_np = np.datetime64(pd.Timestamp(failure_ts))
            lo = int(np.searchsorted(times, failure_np - horizon, side="left"))
            hi = int(np.searchsorted(times, failure_np, side="left"))
            labels[lo:hi] = 1
            if hi > 0:
                hours = (failure_np - times[:hi]) / np.timedelta64(1, "h")
                ttf[:hi] = np.minimum(ttf[:hi], hours)

        df.loc[index, label_col] = labels
        df.loc[index, "time_to_failure_hours"] = ttf

    return df
