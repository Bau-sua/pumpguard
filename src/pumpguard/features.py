"""Causal feature engineering for the pump fleet.

The modelling question is forward-looking ("will this asset fail in the next
7 days?"), so every feature at hour *t* may only use information available at
or before *t*. This module enforces that by construction: all statistics are
computed with trailing windows, and every per-asset baseline is shifted one
row so the current reading never contributes to its own reference band.

Design notes
------------
* Assets are normalised against their *own* history, because a vibration of
  9 mm/s is normal for a big ESP and alarming for a small PCP.
* Rows where the pump is offline carry meaningless sensor values (flow 0,
  vibration of a stopped machine). They are flagged and excluded from the
  rolling sensor statistics so they do not drag the averages to zero.
* A "trend" feature compares the short window with the long window, which is
  the cheapest way to say "this pump is getting worse".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT_COL = "equipment_id"
TIMESTAMP_COL = "timestamp"

SENSOR_COLUMNS: tuple[str, ...] = (
    "temperature",
    "vibration",
    "pressure",
    "motor_current",
    "flow_rate",
)

SHORT_WINDOW_H = 24
MEDIUM_WINDOW_H = 72
LONG_WINDOW_H = 168
SLOPE_WINDOW_H = 72
SLOPE_SENSORS: tuple[str, ...] = ("vibration", "temperature", "pressure")

DEFAULT_MIN_BASELINE_HOURS = 168
OFFLINE_FLOW_THRESHOLD = 1.0
Z_CLIP = 20.0

TARGET_COLUMNS: tuple[str, ...] = (
    "failure_in_7d",
    "failure_in_30d",
    "time_to_failure_hours",
)

CONTEXT_COLUMNS: tuple[str, ...] = (
    "site",
    "pump_type",
    "criticality",
    "manufacturer",
    "rated_flow_m3h",
    "rated_pressure_bar",
    "rated_power_kw",
)


def _base_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` sorted by asset and time, so trailing windows are valid."""
    return df.sort_values([EQUIPMENT_COL, TIMESTAMP_COL], kind="mergesort").copy()


def _grouped_stat(
    df: pd.DataFrame,
    values: np.ndarray,
    *,
    kind: str,
    stat: str,
    window: int | None = None,
    min_periods: int = 1,
    quantile: float | None = None,
) -> np.ndarray:
    """Trailing statistic per asset, aligned positionally with ``df``."""
    frame = df[[EQUIPMENT_COL]].copy()
    frame["_value"] = values
    grouped = frame.groupby(EQUIPMENT_COL, sort=False)["_value"]

    if kind == "rolling":
        if window is None:
            raise ValueError("rolling statistics need a window")
        resampler = grouped.rolling(window, min_periods=min_periods)
    elif kind == "expanding":
        resampler = grouped.expanding(min_periods=min_periods)
    else:
        raise ValueError(f"unknown window kind: {kind}")

    result = resampler.quantile(quantile) if stat == "quantile" else getattr(resampler, stat)()
    result = result.reset_index(level=0, drop=True)
    return result.reindex(df.index).to_numpy(dtype="float64")


def _shift_within_asset(df: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Previous row's value inside the same asset (NaN on the first row)."""
    frame = df[[EQUIPMENT_COL]].copy()
    frame["_value"] = values
    shifted = frame.groupby(EQUIPMENT_COL, sort=False)["_value"].shift(1)
    return shifted.to_numpy(dtype="float64")


def _hour_position(df: pd.DataFrame) -> np.ndarray:
    """0-based hour index inside each asset, used as the slope time axis."""
    return df.groupby(EQUIPMENT_COL, sort=False).cumcount().to_numpy(dtype="float64")


def _rolling_slope(df: pd.DataFrame, values: np.ndarray, window: int) -> np.ndarray:
    """Least-squares slope per hour over a trailing window.

    ``t`` is the position inside the asset (the fleet is sampled hourly), and
    the slope is computed from rolling sums instead of a per-window ``polyfit``
    so the whole fleet stays cheap to rebuild.
    """
    t = _hour_position(df)
    valid = ~np.isnan(values)
    v = np.where(valid, values, 0.0)
    tz = np.where(valid, t, 0.0)

    def roll(x: np.ndarray) -> np.ndarray:
        return _grouped_stat(df, x, kind="rolling", stat="sum", window=window, min_periods=window)

    n = _grouped_stat(
        df,
        valid.astype("float64"),
        kind="rolling",
        stat="sum",
        window=window,
        min_periods=window,
    )
    sum_t = roll(tz)
    sum_v = roll(v)
    sum_tv = roll(tz * v)
    sum_tt = roll(tz * tz)

    numerator = n * sum_tv - sum_t * sum_v
    denominator = n * sum_tt - sum_t * sum_t
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = numerator / denominator
    return np.where(np.isfinite(slope), slope, np.nan)


def _add_operating_state(df: pd.DataFrame) -> None:
    """Flag offline rows and summarise missing telemetry in place."""
    flow = df["flow_rate"]
    offline = flow.notna() & (flow < OFFLINE_FLOW_THRESHOLD)
    df["is_offline"] = offline.astype("int8")
    df["missing_now"] = df[list(SENSOR_COLUMNS)].isna().sum(axis=1).astype("int8")
    df["offline_hours_24"] = _grouped_stat(
        df,
        offline.astype("float64").to_numpy(),
        kind="rolling",
        stat="sum",
        window=SHORT_WINDOW_H,
        min_periods=1,
    )
    df["missing_rate_24"] = _grouped_stat(
        df,
        df[list(SENSOR_COLUMNS)].isna().any(axis=1).astype("float64").to_numpy(),
        kind="rolling",
        stat="mean",
        window=SHORT_WINDOW_H,
        min_periods=1,
    )


def _add_sensor_features(
    df: pd.DataFrame,
    min_baseline_hours: int,
) -> None:
    """Per-asset z-scores, trailing means and short-vs-long trends in place."""
    offline = df["is_offline"].to_numpy() == 1

    for sensor in SENSOR_COLUMNS:
        # A stopped pump reports meaningless values: keep them out of the
        # statistics but leave the raw column untouched for auditing.
        observed = df[sensor].to_numpy(dtype="float64")
        masked = np.where(offline, np.nan, observed)

        previous = _shift_within_asset(df, masked)
        median = _grouped_stat(
            df,
            previous,
            kind="expanding",
            stat="median",
            min_periods=min_baseline_hours,
        )
        q1 = _grouped_stat(
            df,
            previous,
            kind="expanding",
            stat="quantile",
            min_periods=min_baseline_hours,
            quantile=0.25,
        )
        q3 = _grouped_stat(
            df,
            previous,
            kind="expanding",
            stat="quantile",
            min_periods=min_baseline_hours,
            quantile=0.75,
        )

        scale = q3 - q1
        scale = np.where(scale > 1e-12, scale, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            zscore = (masked - median) / scale
        df[f"{sensor}_z"] = np.clip(zscore, -Z_CLIP, Z_CLIP)
        df[f"{sensor}_resid"] = masked - median

        short = _grouped_stat(
            df,
            masked,
            kind="rolling",
            stat="mean",
            window=SHORT_WINDOW_H,
            min_periods=SHORT_WINDOW_H // 2,
        )
        long = _grouped_stat(
            df,
            masked,
            kind="rolling",
            stat="mean",
            window=LONG_WINDOW_H,
            min_periods=LONG_WINDOW_H // 2,
        )
        df[f"{sensor}_ma{SHORT_WINDOW_H}"] = short
        df[f"{sensor}_ma{LONG_WINDOW_H}"] = long
        df[f"{sensor}_delta_{SHORT_WINDOW_H}_{LONG_WINDOW_H}"] = short - long

    flow_masked = np.where(offline, np.nan, df["flow_rate"].to_numpy(dtype="float64"))
    flow_short = df[f"flow_rate_ma{SHORT_WINDOW_H}"].to_numpy(dtype="float64")
    flow_sd = _grouped_stat(
        df,
        flow_masked,
        kind="rolling",
        stat="std",
        window=SHORT_WINDOW_H,
        min_periods=SHORT_WINDOW_H // 2,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        df["flow_cv_24"] = flow_sd / flow_short

    for sensor in SLOPE_SENSORS:
        masked = np.where(offline, np.nan, df[sensor].to_numpy(dtype="float64"))
        df[f"{sensor}_slope_{SLOPE_WINDOW_H}"] = _rolling_slope(df, masked, SLOPE_WINDOW_H)


def _add_maintenance_recency(df: pd.DataFrame, maintenance: pd.DataFrame | None) -> None:
    """Hours since the last recorded maintenance event (PM or corrective)."""
    if maintenance is None or maintenance.empty:
        df["hours_since_maintenance"] = _hours_since_start(df)
        df["hours_since_maintenance_log"] = np.log1p(df["hours_since_maintenance"])
        return

    events = maintenance[[EQUIPMENT_COL, TIMESTAMP_COL]].dropna().copy()
    events = events.rename(columns={TIMESTAMP_COL: "last_maintenance_ts"})
    events = events.sort_values("last_maintenance_ts", kind="mergesort")

    probe = df[[EQUIPMENT_COL, TIMESTAMP_COL]].reset_index()
    probe = probe.sort_values(TIMESTAMP_COL, kind="mergesort")
    merged = pd.merge_asof(
        probe,
        events,
        left_on=TIMESTAMP_COL,
        right_on="last_maintenance_ts",
        by=EQUIPMENT_COL,
        direction="backward",
    )
    merged = merged.set_index("index")

    elapsed = (merged[TIMESTAMP_COL] - merged["last_maintenance_ts"]) / pd.Timedelta(hours=1)
    elapsed = elapsed.reindex(df.index)
    df["hours_since_maintenance"] = elapsed.to_numpy(dtype="float64")

    # Before the first event the clock starts at the beginning of the window.
    fallback = _hours_since_start(df)
    fallback = pd.Series(fallback, index=df.index)
    df["hours_since_maintenance"] = df["hours_since_maintenance"].fillna(fallback)
    df["hours_since_maintenance_log"] = np.log1p(df["hours_since_maintenance"])


def _hours_since_start(df: pd.DataFrame) -> np.ndarray:
    start = df.groupby(EQUIPMENT_COL, sort=False)[TIMESTAMP_COL].transform("min")
    delta = (df[TIMESTAMP_COL] - start) / pd.Timedelta(hours=1)
    return delta.to_numpy(dtype="float64")


def _add_context_features(df: pd.DataFrame, equipment: pd.DataFrame | None) -> None:
    """Load/capacity ratios and the two interactions the EDA motivated."""
    if equipment is not None and not equipment.empty:
        static = equipment[[EQUIPMENT_COL, *CONTEXT_COLUMNS]].copy()
        rank = {"A": 3, "B": 2, "C": 1}
        static["criticality_rank"] = static["criticality"].map(rank).astype("float64").fillna(2.0)

        probe = df[[EQUIPMENT_COL]].merge(
            static, on=EQUIPMENT_COL, how="left", validate="many_to_one"
        )
        for column in static.columns:
            if column != EQUIPMENT_COL:
                df[column] = probe[column].to_numpy()

    if "rated_flow_m3h" in df.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            df["flow_ratio"] = df["flow_rate"] / df["rated_flow_m3h"]
            df["pressure_ratio"] = df["pressure"] / df["rated_pressure_bar"]
    else:
        df["flow_ratio"] = np.nan
        df["pressure_ratio"] = np.nan

    current_short = df[f"motor_current_ma{SHORT_WINDOW_H}"]
    current_long = df[f"motor_current_ma{LONG_WINDOW_H}"]
    with np.errstate(divide="ignore", invalid="ignore"):
        df["load_proxy"] = current_short / current_long

    df["temp_z_x_load"] = df["temperature_z"] * df["flow_ratio"]
    df["vib_z_x_hours"] = df["vibration_z"] * np.log1p(df["operating_hours"])


def build_features(
    readings: pd.DataFrame,
    maintenance: pd.DataFrame | None,
    equipment: pd.DataFrame | None = None,
    *,
    min_baseline_hours: int = DEFAULT_MIN_BASELINE_HOURS,
    drop_warmup: bool = True,
) -> pd.DataFrame:
    """Return the asset-hour feature matrix built only from past readings.

    Parameters
    ----------
    readings:
        Raw sensor table, one row per asset-hour, with the target columns
        already attached (``failure_in_7d`` and friends).
    maintenance:
        Maintenance event log with ``equipment_id`` and ``timestamp``.
    equipment:
        Optional asset dimension. When present, static context columns and
        capacity ratios are added.
    min_baseline_hours:
        Hours of history required before the per-asset baseline is trusted.
    drop_warmup:
        Drop the first ``min_baseline_hours`` rows of every asset.
    """
    required = {EQUIPMENT_COL, TIMESTAMP_COL, *SENSOR_COLUMNS, "operating_hours"}
    missing = required.difference(readings.columns)
    if missing:
        raise KeyError(f"readings is missing required columns: {sorted(missing)}")

    df = _base_frame(readings)
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])

    _add_operating_state(df)
    _add_sensor_features(df, min_baseline_hours)
    _add_maintenance_recency(df, maintenance)
    _add_context_features(df, equipment)

    numeric = feature_columns(df)
    df[numeric] = df[numeric].replace([np.inf, -np.inf], np.nan)

    if drop_warmup:
        # Keep offline rows: their sensor z-scores are NaN on purpose, but the
        # row still carries state flags the model needs to see.
        position = df.groupby(EQUIPMENT_COL, sort=False).cumcount()
        df = df[position.to_numpy() >= min_baseline_hours].copy()

    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model-ready numeric columns: everything except keys, raw sensors, targets."""
    excluded = {
        EQUIPMENT_COL,
        TIMESTAMP_COL,
        *SENSOR_COLUMNS,
        "operating_hours",
        *TARGET_COLUMNS,
        *CONTEXT_COLUMNS,
    }
    return [
        column
        for column in df.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(df[column])
    ]
