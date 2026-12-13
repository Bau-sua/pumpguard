# PumpGuard

[![Live demo](https://img.shields.io/badge/live_demo-pumpguard.streamlit.app-d1495b)](https://pumpguard.streamlit.app/)

> Can we tell which pumps will fail in the next 7 days, and in what order should
> maintenance intervene?

A portfolio project that takes predictive maintenance from a real operational
question to a decision-support dashboard — end to end, with every design choice
written down.

The fleet, the sensors and the failures are synthetic. The engineering is not.

![PumpGuard dashboard: the fleet ranked by 7-day failure risk](docs/img/dashboard-priority.png)

---

## Why synthetic data

Real failure data is expensive, confidential and rare: a well-run pump fleet
produces a handful of labelled failures per year, which is not enough to train
or even to demo a model. Public datasets exist (C-MAPSS, MetroPT-3, AI4I 2020)
but they are either single-asset, single-failure-mode, or without the asset
context a maintenance planner needs.

So the data is generated from a **latent degradation model** rather than from
random labels:

- every asset is susceptible to one dominant failure mechanism
  (bearing wear, lubrication failure, overheating, mechanical looseness, motor
  degradation, seal leak) or to sudden failure with no precursor;
- wear accumulates with operating hours, load and site severity;
- sensors are a noisy projection of that wear plus the operating context;
- preventive maintenance is the only force that pushes wear down, and it does so
  **partially and unevenly** across mechanisms;
- a share of failures is genuinely unpredictable, which sets an honest ceiling
  on recall.

See [docs/reference_datasets.md](docs/reference_datasets.md) for how the design
maps to NASA C-MAPSS, MetroPT-3 and AI4I 2020.

## Data model

| Table | Granularity | Role |
|---|---|---|
| `dim_equipment.csv` | one row per asset | CMMS master data (site, pump type, criticality, nameplate) |
| `fact_sensor_readings.parquet` | asset × hour | SCADA telemetry + `operating_hours` + forward-looking labels |
| `fact_maintenance_events.parquet` | one row per work order | preventive and corrective interventions |
| `fact_failures.parquet` | one row per failure | failure log with mode, downtime, cost, warning lead time |
| `ground_truth/*` | asset × hour | latent wear and true failure mechanism — **analysis only** |

Splitting the dimensions from the facts is not decoration: it is the shape a
real historian/CMMS integration produces, and it keeps static attributes out of
a 500k-row table.

## Quick start

```bash
uv sync
uv run python scripts/generate_dataset.py --equipment 60 --months 12 --seed 20260101
uv run python scripts/build_features.py
uv run python scripts/train_model.py
uv run python scripts/explain_risk.py --top-assets 5
uv run python scripts/build_dashboard_data.py
uv run streamlit run app.py
uv run pytest
```

Outputs land in `data/raw/` (git-ignored — the dataset is reproducible from the
seed) along with `validation_report.json`, which answers: is this fleet
plausible, and is it learnable?

## Dashboard

The Streamlit app reads precomputed artifacts, so filtering never retrains the
model. Three views:

- **Priority list** — the fleet ordered by `risk_7d × criticality weight`
  (A = 1.5, B = 1.0, C = 0.6), with the two strongest TreeSHAP drivers per
  asset and the day's alert list.
- **Asset detail** — risk history, driver pushes, sensor degradation
  normalised against the asset's own baseline, maintenance recency and the
  maintenance/failure events inside the window.
- **Fleet view** — risk distribution, alerts by site and criticality, and the
  risk history of the day's eight riskiest assets.

The priority weights are an explicit business policy in
`src/pumpguard/dashboard.py`, not a model output. The risk number is the
calibrated probability; the drivers explain the model's raw score.

<details>
<summary>More screenshots</summary>

![Asset detail: drivers, risk history and maintenance recency](docs/img/dashboard-asset.png)

![Sensor degradation normalised against the asset's own baseline](docs/img/dashboard-degradation.png)

![Fleet view: risk distribution and alerts by site](docs/img/dashboard-fleet.png)

</details>

### Deploying the app

Live at **https://pumpguard.streamlit.app**. The repository ships the small
dashboard artifacts in `data/processed/dashboard/`, so a host only needs
`requirements.txt` — it never regenerates the dataset or retrains the model. On
Streamlit Community Cloud:

1. point the app at `app.py` in the repository root;
2. pick Python 3.14 (fall back to 3.13 if it is not listed);
3. no secrets are required.

To rebuild the artifacts locally after changing the model or the policy:

```bash
uv run python scripts/build_dashboard_data.py
```

## Roadmap

- [x] **Stage 0 — framing.** Operational question, data requirements, data model.
- [x] **Stage 1 — reference research.** How real PdM datasets are shaped.
- [x] **Stage 2 — fleet simulation.** Latent degradation + sensor projection + maintenance policy.
- [x] **Stage 3 — dataset validation.** Physical bounds, label balance, drift per failure mode.
- [x] **Stage 4 — exploratory analysis.** What separates a failing pump from a hard-working one.
- [x] **Stage 5 — feature engineering.** Operating-context normalization, trends, rolling windows.
- [x] **Stage 6 — risk model.** 7-day failure probability, time-based validation, PR-AUC and precision@k.
  Beats the maintenance-calendar baseline by ~7x on PR-AUC.
- [x] **Stage 7 — explainability.** Which variables drive each asset's risk, and why.
  Exact TreeSHAP contributions from LightGBM, no extra dependency.
- [x] **Stage 8 — dashboard.** Streamlit app: risk-ranked fleet, deterioration history, alerts, prioritization.

## Design notes

**Hourly data, daily decisions.** The raw telemetry is hourly because that is
what SCADA emits. A maintenance decision is daily, so the feature layer keeps
the hourly grain and the risk report is aggregated per asset-day. Keeping the
raw layer intact means the dashboard can still drill down to the hour.

**Operating context is the confounder.** A pump at 72 °C under full load is
healthy; the same pump at idle is not. Raw thresholds would flag the busiest
assets and miss the quiet ones. Every feature is built relative to expected
behaviour for that load and ambient temperature.

**Labels look forward only.** `failure_in_7d` is 1 for the hours in the window
`[T − 7d, T)` before a failure at `T`, and never bridges a repair. This is the
only formulation in which the prediction is actionable.

**The ceiling is real.** About 7% of the fleet fails suddenly, with no usable
precursor. Any recall above that ceiling on those assets would be luck. The
evaluation reports the ceiling explicitly instead of hiding it.

**Explanations add up.** Per-asset risk drivers are exact TreeSHAP contributions
from LightGBM (`pred_contrib=True`), so each feature's push plus the base value
reconstructs the model's raw score. The dashboard shows the calibrated
probability as the risk number and these signed contributions as the "why".

## Stack

Python 3.14 · uv · pandas / numpy / pyarrow · scikit-learn / LightGBM ·
Streamlit / Altair · pytest.

## License

MIT — see [LICENSE](LICENSE).
