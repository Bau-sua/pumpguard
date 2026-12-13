"""PumpGuard -- a 7-day pump-failure risk dashboard.

The app only renders precomputed artifacts, so interacting with it never
retrains a model:

    uv run python scripts/generate_dataset.py --equipment 60 --months 12 --seed 20260101
    uv run python scripts/build_features.py
    uv run python scripts/train_model.py
    uv run python scripts/build_dashboard_data.py
    uv run streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Streamlit Community Cloud installs only `requirements.txt`, so the local
# package is imported straight from the source tree instead of being installed.
SOURCE_DIR = Path(__file__).resolve().parent / "src"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import altair as alt
import pandas as pd
import streamlit as st

from pumpguard.dashboard import (
    CRITICALITY_WEIGHTS,
    alerts,
    degradation_window,
    driver_text,
    drivers_for,
    feature_label,
    flag_alerts,
    priority_ranking,
    rank_fleet,
)

DATA_DIR = Path("data/processed/dashboard")
BUILD_COMMAND = "uv run python scripts/build_dashboard_data.py"
ACCENT = "#d1495b"
NEUTRAL = "#6c757d"
COOL = "#457b9d"

st.set_page_config(page_title="PumpGuard | 7-day failure risk", page_icon="🛠️", layout="wide")


@st.cache_data(show_spinner=False)
def load_artifacts(directory: str) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict
]:
    base = Path(directory)
    required = (
        "fleet_risk.parquet",
        "drivers.parquet",
        "history.parquet",
        "events.parquet",
        "manifest.json",
    )
    missing = [name for name in required if not (base / name).exists()]
    if missing:
        raise FileNotFoundError(", ".join(missing))

    fleet = pd.read_parquet(base / "fleet_risk.parquet")
    fleet["snapshot_date"] = pd.to_datetime(fleet["snapshot_date"])
    drivers = pd.read_parquet(base / "drivers.parquet")
    drivers["snapshot_date"] = pd.to_datetime(drivers["snapshot_date"])
    history = pd.read_parquet(base / "history.parquet")
    history["timestamp"] = pd.to_datetime(history["timestamp"])
    events = pd.read_parquet(base / "events.parquet")
    events["timestamp"] = pd.to_datetime(events["timestamp"])
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    return fleet, drivers, history, events, manifest


def risk_history_chart(asset_risk: pd.DataFrame, threshold: float) -> alt.LayerChart:
    line = (
        alt.Chart(asset_risk)
        .mark_line(color=ACCENT, point=True)
        .encode(
            x=alt.X("snapshot_date:T", title=None),
            y=alt.Y("risk_7d:Q", title="Risk in the next 7 days", axis=alt.Axis(format="%")),
            tooltip=[
                alt.Tooltip("snapshot_date:T", title="Day", format="%Y-%m-%d"),
                alt.Tooltip("risk_7d:Q", title="Risk", format=".1%"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(strokeDash=[4, 4], color=NEUTRAL)
        .encode(y="threshold:Q")
    )
    return (line + rule).properties(height=260, title="Risk history")


def drivers_chart(asset_drivers: pd.DataFrame) -> alt.Chart:
    frame = asset_drivers.assign(
        label=[feature_label(name) for name in asset_drivers["feature"]]
    )
    return (
        alt.Chart(frame)
        .mark_bar(color=ACCENT)
        .encode(
            x=alt.X("contribution:Q", title="Push on the raw risk score (log-odds)"),
            y=alt.Y("label:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("label:N", title="Driver"),
                alt.Tooltip("feature_value:Q", title="Value", format=",.2f"),
                alt.Tooltip("contribution:Q", title="Push", format="+.2f"),
            ],
        )
        .properties(height=max(120, 34 * len(frame)), title="Why the model flags this asset")
        .configure_axis(labelLimit=230)
    )


def degradation_charts(window: pd.DataFrame) -> tuple[alt.Chart, alt.Chart]:
    long = window.melt(
        id_vars="timestamp",
        value_vars=["vibration_z", "temperature_z", "pressure_z"],
        var_name="signal",
        value_name="z",
    )
    names = {"vibration_z": "Vibration", "temperature_z": "Temperature", "pressure_z": "Pressure"}
    long["signal"] = long["signal"].map(names)
    deviations = (
        alt.Chart(long.dropna(subset=["z"]))
        .mark_line()
        .encode(
            x=alt.X("timestamp:T", title=None),
            y=alt.Y("z:Q", title="Deviation from own baseline (z)"),
            color=alt.Color("signal:N", title=None),
            tooltip=[
                alt.Tooltip("timestamp:T", title="Time", format="%Y-%m-%d %H:%M"),
                alt.Tooltip("signal:N", title="Signal"),
                alt.Tooltip("z:Q", title="z", format="+.2f"),
            ],
        )
        .properties(height=240, title="Sensor degradation, normalised per asset")
    )
    maintenance_age = (
        alt.Chart(window.dropna(subset=["hours_since_maintenance"]))
        .mark_line(color=COOL)
        .encode(
            x=alt.X("timestamp:T", title=None),
            y=alt.Y("hours_since_maintenance:Q", title="Hours since maintenance"),
            tooltip=[
                alt.Tooltip("timestamp:T", title="Time", format="%Y-%m-%d %H:%M"),
                alt.Tooltip("hours_since_maintenance:Q", title="Hours", format=",.0f"),
            ],
        )
        .properties(height=150, title="Maintenance recency")
    )
    return deviations, maintenance_age


def main() -> None:
    try:
        fleet, drivers, history, events, manifest = load_artifacts(str(DATA_DIR))
    except FileNotFoundError as error:
        st.error(
            "Dashboard data is missing "
            f"({error}). Build it first:\n\n```\n{BUILD_COMMAND}\n```"
        )
        st.stop()

    evaluation = manifest.get("evaluation", {})
    lightgbm = evaluation.get("lightgbm", {})
    calendar = evaluation.get("calendar", {})

    st.sidebar.title("Controls")
    dates = sorted(fleet["snapshot_date"].dt.normalize().unique(), reverse=True)
    selected = st.sidebar.selectbox(
        "Snapshot day",
        dates,
        format_func=lambda value: pd.Timestamp(value).strftime("%A %d %b %Y"),
    )
    threshold = st.sidebar.slider(
        "Alert threshold (probability)",
        min_value=0.0,
        max_value=1.0,
        value=float(round(float(manifest["threshold"]), 3)),
        step=0.001,
        format="%.3f",
    )
    site_options = sorted(fleet["site"].dropna().unique())
    criticality_options = sorted(fleet["criticality"].dropna().unique())
    sites = st.sidebar.multiselect("Site", site_options, default=site_options)
    criticalities = st.sidebar.multiselect(
        "Criticality", criticality_options, default=criticality_options
    )
    top_n = st.sidebar.slider("Rows in the priority list", 5, 40, 15, 5)
    history_days = st.sidebar.slider("History window (days)", 14, 120, 60, 7)

    if not sites or not criticalities:
        st.warning("Select at least one site and one criticality.")
        st.stop()

    day = fleet[fleet["snapshot_date"].dt.normalize() == pd.Timestamp(selected)]
    scoped = day[day["site"].isin(sites) & day["criticality"].isin(criticalities)]
    if scoped.empty:
        st.warning("No assets match the current filters on this day.")
        st.stop()

    ranked = rank_fleet(scoped, date=selected)
    flagged = flag_alerts(ranked, threshold=threshold)
    prioritised = priority_ranking(flagged)
    alert_list = alerts(ranked, threshold=threshold)

    top_row = ranked.iloc[0]
    st.title("PumpGuard")
    st.markdown(
        "**Which pumps are likely to fail in the next 7 days, and in what order "
        "should maintenance intervene?**"
    )
    st.caption(
        f"LightGBM · calibrated 7-day risk · unseen test window "
        f"{manifest['test_start']} → {manifest['test_end']} · alert threshold "
        f"{threshold:.1%} · PR-AUC {lightgbm.get('pr_auc', float('nan')):.3f} vs "
        f"calendar baseline {calendar.get('pr_auc', float('nan')):.3f}"
    )

    kpi = st.columns(4)
    kpi[0].metric("Assets in scope", f"{len(ranked)}")
    kpi[1].metric("Alerts", f"{len(alert_list)}", f"{len(alert_list) / len(ranked):.0%} of fleet")
    kpi[2].metric("Mean risk", f"{ranked['risk_7d'].mean():.1%}")
    kpi[3].metric(
        "Highest risk",
        str(top_row["equipment_id"]),
        f"{top_row['risk_7d']:.1%}",
        delta_color="inverse",
    )

    day_drivers = drivers[drivers["snapshot_date"].dt.normalize() == pd.Timestamp(selected)]
    driver_lookup = {
        asset: driver_text(group, top=2)
        for asset, group in day_drivers.groupby("equipment_id", sort=False)
    }

    overview, asset_tab, fleet_tab = st.tabs(
        ["Priority list", "Asset detail", "Fleet view"]
    )

    with overview:
        st.subheader("Inspection order")
        weights_text = ", ".join(
            f"{level} = {weight:g}" for level, weight in CRITICALITY_WEIGHTS.items()
        )
        st.caption(
            "Ordered by **priority score = 7-day risk × criticality weight** "
            f"({weights_text}). The weight is a business policy, not a model "
            "output: a failure on a critical asset costs production, not just a "
            "repair."
        )

        table = prioritised.head(top_n).copy()
        table["drivers"] = table["equipment_id"].map(driver_lookup).fillna("no positive drivers")
        st.dataframe(
            table[
                [
                    "priority_rank",
                    "rank",
                    "equipment_id",
                    "site",
                    "criticality",
                    "risk_7d",
                    "alert",
                    "drivers",
                    "priority_score",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "priority_rank": st.column_config.NumberColumn("Priority", width="small"),
                "rank": st.column_config.NumberColumn("Risk rank", width="small"),
                "equipment_id": st.column_config.TextColumn("Equipment"),
                "site": st.column_config.TextColumn("Site"),
                "criticality": st.column_config.TextColumn("Crit.", width="small"),
                "risk_7d": st.column_config.ProgressColumn(
                    "Risk (7d)", min_value=0.0, max_value=1.0, format="percent"
                ),
                "alert": st.column_config.CheckboxColumn("Alert"),
                "drivers": st.column_config.TextColumn("Main drivers", width="large"),
                "priority_score": st.column_config.NumberColumn(
                    "Priority score", format="%.3f"
                ),
            },
        )

        st.subheader("Recommended intervention order")
        for row in prioritised.head(5).itertuples(index=False):
            asset_drivers = drivers_for(
                day_drivers, str(row.equipment_id), date=selected, top=2
            )
            detail = driver_text(asset_drivers, top=2)
            st.markdown(
                f"**{row.priority_rank}. {row.equipment_id}** — "
                f"{row.risk_7d:.1%} risk ({row.criticality}, {row.site}). {detail}."
            )

        st.subheader("Alerts")
        if alert_list.empty:
            st.success("No asset is above the alert threshold on this day.")
        else:
            alert_table = alert_list.copy()
            alert_table["drivers"] = (
                alert_table["equipment_id"].map(driver_lookup).fillna("no positive drivers")
            )
            st.dataframe(
                alert_table[["equipment_id", "site", "criticality", "risk_7d", "drivers"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "equipment_id": "Equipment",
                    "site": "Site",
                    "criticality": st.column_config.TextColumn("Crit.", width="small"),
                    "risk_7d": st.column_config.NumberColumn(
                        "Risk (7d)", format="percent"
                    ),
                    "drivers": st.column_config.TextColumn("Main drivers", width="large"),
                },
            )

    with asset_tab:
        options = ranked["equipment_id"].tolist()
        asset = st.selectbox(
            "Asset",
            options,
            format_func=lambda value: (
                f"{value} — {ranked.loc[ranked['equipment_id'] == value, 'risk_7d'].iloc[0]:.1%}"
            ),
        )
        asset_row = flagged.set_index("equipment_id").loc[asset]
        priority_row = prioritised.set_index("equipment_id").loc[asset]

        columns = st.columns(4)
        columns[0].metric("7-day risk", f"{asset_row['risk_7d']:.1%}")
        columns[1].metric("Risk rank", f"{int(asset_row['rank'])} of {len(ranked)}")
        columns[2].metric("Priority rank", f"{int(priority_row['priority_rank'])}")
        columns[3].metric(
            "Status",
            "ALERT" if bool(asset_row["alert"]) else "Below threshold",
        )

        asset_drivers = drivers_for(day_drivers, asset, date=selected)
        st.subheader("Risk drivers")
        if asset_drivers.empty:
            st.info("No positive driver was stored for this asset-day.")
        else:
            st.altair_chart(drivers_chart(asset_drivers), width="stretch")

        asset_risk = fleet[fleet["equipment_id"] == asset].sort_values("snapshot_date")
        st.altair_chart(risk_history_chart(asset_risk, threshold), width="stretch")

        st.subheader("Deterioration history")
        window = degradation_window(history, asset, end=selected, days=history_days)
        deviations, maintenance_age = degradation_charts(window)
        st.altair_chart(deviations, width="stretch")
        st.altair_chart(maintenance_age, width="stretch")

        asset_events = events[
            (events["equipment_id"] == asset)
            & (events["timestamp"] >= window["timestamp"].min())
            & (events["timestamp"] <= window["timestamp"].max())
        ]
        if not asset_events.empty:
            st.caption("Maintenance and failures inside the window")
            st.dataframe(
                asset_events[["timestamp", "kind", "label", "downtime_hours", "cost_usd"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "timestamp": st.column_config.DatetimeColumn("When", format="YYYY-MM-DD HH:mm"),
                    "kind": "Event",
                    "label": "Detail",
                    "downtime_hours": st.column_config.NumberColumn("Downtime (h)", format="%.1f"),
                    "cost_usd": st.column_config.NumberColumn("Cost (USD)", format="$%,.0f"),
                },
            )

    with fleet_tab:
        left, right = st.columns(2)
        with left:
            distribution = (
                alt.Chart(ranked)
                .mark_bar(color=COOL)
                .encode(
                    x=alt.X(
                        "risk_7d:Q",
                        bin=alt.Bin(maxbins=25),
                        title="7-day risk",
                        axis=alt.Axis(format="%"),
                    ),
                    y=alt.Y("count()", title="Assets"),
                    tooltip=[alt.Tooltip("count()", title="Assets")],
                )
                .properties(height=280, title="Risk distribution on the selected day")
            )
            st.altair_chart(distribution, width="stretch")
        with right:
            if alert_list.empty:
                st.success("No alerts on this day, so there is nothing to break down.")
            else:
                by_site = (
                    alt.Chart(alert_list)
                    .mark_bar()
                    .encode(
                        x=alt.X("site:N", title=None),
                        y=alt.Y("count()", title="Alerts"),
                        color=alt.Color("criticality:N", title="Criticality"),
                        tooltip=["site:N", "criticality:N", alt.Tooltip("count()", title="Alerts")],
                    )
                    .properties(height=280, title="Alerts by site and criticality")
                )
                st.altair_chart(by_site, width="stretch")

        top_ids = ranked.head(8)["equipment_id"]
        trend = (
            alt.Chart(fleet[fleet["equipment_id"].isin(top_ids)])
            .mark_line()
            .encode(
                x=alt.X("snapshot_date:T", title=None),
                y=alt.Y("risk_7d:Q", title="7-day risk", axis=alt.Axis(format="%")),
                color=alt.Color("equipment_id:N", title="Equipment"),
                tooltip=[
                    alt.Tooltip("equipment_id:N", title="Equipment"),
                    alt.Tooltip("snapshot_date:T", title="Day", format="%Y-%m-%d"),
                    alt.Tooltip("risk_7d:Q", title="Risk", format=".1%"),
                ],
            )
            .properties(height=320, title="Risk history of today's eight riskiest assets")
        )
        st.altair_chart(trend, width="stretch")

    with st.expander("How to read this dashboard"):
        st.markdown(
            "- **Risk (7d)** is a calibrated probability that the pump fails within "
            "seven days, scored on unseen test data.\n"
            "- **Drivers** are exact TreeSHAP pushes on the model's raw score. They "
            "explain the ranking, not a causal claim: `Vibration (7-day avg) 17.1 "
            "(+8.11)` means that value pushed this asset's score up by 8.11 log-odds.\n"
            "- **Priority score** multiplies risk by criticality. Change the weights "
            "in `src/pumpguard/dashboard.py` to match your operation.\n"
            "- **History** is hourly telemetry normalised against each asset's own "
            "baseline, so a big ESP and a small PCP are comparable."
        )


if __name__ == "__main__":
    main()
