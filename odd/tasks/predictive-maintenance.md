# Predictive maintenance for oilfield pumps

Objective: answer whether pump failures can be anticipated 7 days ahead and turn that into a maintenance priority order. Repo `D:\Bau\est` (own git repo), branch `main`, delivery strategy `ask-on-risk`. Test runner: `uv run pytest`.

## Specs

**S1 — The question (verbatim from the request).**
> Podemos anticipar que equipos tienen de fallar en los proximos 7 dias y priorizar las intervenciones de mantenimiento ?

**S2 — Required variables (verbatim from the request).**

| Variable | Descripción |
|---|---|
| equipment_id | Identificador de bomba/equipo |
| timestamp | Fecha y hora de medición |
| temperature | Temperatura operativa |
| vibration | Vibración |
| pressure | Presión |
| motor_current | Consumo eléctrico |
| flow_rate | Caudal |
| operating_hours | Horas acumuladas de operación |
| maintenance_history | Historial de mantenimiento |
| failure_event | Si ocurrió una falla |
| failure_type | Tipo de falla |

**S3 — Volume (verbatim).**
> Generaría datos de entre 30 y 100 equipos con mediciones cada hora durante 12 meses.

**S4 — Degradation model (verbatim).**
> No generaría fallas aleatoriamente. Simularía deterioro progresivo:
> + La vibración aumenta a medida que el equipo se degrada.
> + La temperatura comienza a aumentar en determinantes tipos de falla.
> + El caudal pierde estabilidad.
> + La presión puede cambiar.
> + El mantenimiento preventivo reduce el deterioro o reinicia parcialmente ciertos indicadores.
> + Algunos equipos fallan sin una señal suficientemente clara, para simular incertidumbre real.

**S5 — Failure types (verbatim).**
> - Desgaste de rodamientos.
> - Problemas de lubricación.
> - Sobrecalentamiento.
> - Problemas mecánicos.
> - Fallas de motor.

**S6 — Stage 1 (verbatim).**
> 1. Buscar ejemplos de datos que se necesitan sintetizar
> 2. Sintetizar los datos

**S7 — Dashboard deliverables (verbatim).**
> - Equipos ordenados por riesgo.
> - Riesgo de falla a 7 días.
> - Principales variables que explican el riesgo.
> - Histórico del deterioro.
> - Alertas.
> - Recomendación de priorización.

**S8 — Context (verbatim).**
> Es para aprender y poder mostrarlo en el portafolio.

Acceptance for S6: a reproducible generator, a documented data model, and a validation report that proves the fleet is physically plausible and learnable. Acceptance for S7 (later): a dashboard that answers S1 with evidence.

## Tasks

| ID | Spec | Route | Status | Evidence |
|---|---|---|---|---|
| T1 | S6.1 | inline | done | `docs/reference_datasets.md` (C-MAPSS, MetroPT-3, AI4I 2020 + supporting refs) |
| T2 | S2–S5, S6.2 | inline | done | `src/pumpguard/sim/*`, `scripts/generate_dataset.py`; 60 assets × 8760 h = 525,600 rows |
| T3 | S4, S6.2 | inline | done | `data/raw/validation_report.json`; tests in `tests/test_sim.py` (6 passed) |
| T4 | S7 | inline | done | `notebooks/eda_bombas.ipynb` 7.1–7.9; `docs/recorrido_portafolio.md` §7; commit `f427680` |
| T5 | S7 | inline | done | `src/pumpguard/features.py`, `scripts/build_features.py`, `tests/test_features.py`; notebook 7.10–7.12; 41 features, 515,520 rows |
| T6 | S1, S7 | inline | done | `src/pumpguard/model.py`, `scripts/train_model.py`, `tests/test_model.py`; notebook §8; PR-AUC 0.657 vs calendar 0.096 on test |
| T7 | S7 | inline | done | `src/pumpguard/explain.py`, `scripts/explain_risk.py`, `tests/test_explain.py`; notebook §9; exact TreeSHAP reconstruction |
| T8 | S7 | inline | done | `app.py`, `src/pumpguard/dashboard.py`, `scripts/build_dashboard_data.py`, `tests/test_dashboard.py`, `tests/test_dashboard_regression.py`; notebook §10; 60 assets × 61 days, 1 alert on 31/12; tests 45/45; commit `c358251` |

## Log

**L1 — Original request (verbatim).**
> necesito que leas el archivo @petroleo_prediccion_de_fallas.md
> Vamos a tratar de llevar este proyecto. Es para aprender y poder mostrarlo en el portafolio.
> Me explico ? Cualquier duda decime

(File content captured verbatim in S1–S7.)

**L2 — Environment findings.** `D:\` is itself a git repo with no commits (whole drive untracked), so a separate repo was initialised at `D:\Bau\est`. No system Python; `uv` 0.13.6 present, Python pinned to 3.12.

**L3 — Decisions.** Python 3.12 + uv + pandas/numpy/pyarrow; hourly raw layer with a separate asset dimension (SCADA/CMMS shape); labels look forward only; documented failure-mode taxonomy with per-mode sensor signatures; about 7% of the fleet fails suddenly with no precursor (recall ceiling); technical artifacts in English, conversation in Spanish.

**L4 — Simulator tuning.** First run produced 51 failures with overheating at 45% of them because it was the fastest mechanism. Durations and prevalences were rebalanced so failure counts track the designed mix. Second run skewed the other way (lubrication 7%), third run settled at 95 failures: bearing 27, mechanical 17, lubrication 15, overheating 15, motor 12, seal 5, sudden 4. Univariate AUC had to be computed on running hours only, otherwise offline rows (flow 0, label 0) inverted its sign.

**L5 — Verified evidence (seed 20260101, 60 assets, 12 months).** 525,600 rows, 1.56% missing, 0 duplicate keys; 95 failures on 55 assets; 95.8% with a precursor at least 7 days early; 2,969 h downtime and USD 646k repair cost; label `failure_in_7d` positive 3.04%; median warning lead time 864 h. Tests 6/6, ruff clean.

**L6 — Next step.** T4: EDA on the generated tables, then feature engineering on asset-day snapshots.

**L7 — Encoding repair.** The notebook JSON stored `?` instead of accents and `ñ` (real data loss, not a terminal rendering artefact); `docs/recorrido_portafolio.md` was already clean UTF-8. Notebook rebuilt with `ensure_ascii=False` and verified by codepoint counts (`¿` 3, `ó` 26, `í` 33, `ñ` 5, `—` 3, `✓` 1) with zero U+FFFD. Commit `657484f`. Lesson: verify bytes, not console output — PowerShell renders UTF-8 as mojibake and makes correct files look broken.

**L8 — T5 features delivered.** `build_features` produces 41 causal columns per asset-hour: per-asset expanding z-scores (median and IQR from a baseline shifted one row), rolling 24/72/168 h means, short-vs-long deltas, 72 h slopes from rolling sums, maintenance recency via `merge_asof`, capacity ratios, offline/missing flags and two interactions. Offline rows are flagged and excluded from the statistics instead of dropped. Bug caught during verification: the warm-up filter keyed on `temperature_z.notna()` silently removed every offline row (their z is NaN by design), so `is_offline` was all zero; fixed by filtering on within-asset row position.

**L9 — Verified evidence (seed 20260101).** 525,600 → 515,520 rows (168 h warm-up per asset), 60 assets, 41 features, 3.10% positive `failure_in_7d`, build time 8.8 s. Univariate rank AUC: `vibration_z` 0.790, `hours_since_maintenance` 0.789 (Spearman 0.47 between them), `temperature_resid` 0.719; `flow_rate_z` 0.341 and `pressure_z` 0.352 fall before failure as designed. Tests 13/13 (7 new invariants, including a future-tampering leakage test), ruff clean.

**L10 — T6 risk model delivered.** `daily_snapshots` collapses the hourly feature table to 21,480 asset-days (one snapshot per asset-day, preferring the last running hour). Temporal split: train 2025-01-08→08-31 (14,160 rows, 408 positives), val 09-01→10-31 (3,660, 133), test 11-01→12-31 (3,660, 124; base rate 3.39%). Three competitors: calendar (`hours_since_maintenance`), logistic (impute+scale+balanced), LightGBM (scale_pos_weight). Probabilities Platt-calibrated on validation; alert threshold chosen by F1 on validation. Test: calendar PR-AUC 0.096 / P@5 0.125 / R@5 0.340; logistic 0.280 / 0.246 / 0.592 / Brier 0.0298; LightGBM 0.657 / 0.351 / 0.875 / Brier 0.0169 (19.4x lift). Top gains: `vibration_ma168` 8.1%, `hours_since_maintenance` 6.4%, `motor_current_ma168` 5.4%, `flow_rate_ma168` 5.4%. `precision@10` (0.180) is lower than `precision@5` (0.351), a deliberate decision-cost signal. Tests 24/24, ruff clean. Notebook §8.1–8.4 added; docs "Etapa 6" added; README stage 6 checked.

**L11 — T7 started.** Per-asset risk drivers using LightGBM native tree contributions (`pred_contrib=True`, exact TreeSHAP for trees) to avoid a heavy extra dependency while keeping explanations faithful to the model.

**L12 — T7 explanations delivered.** `tree_contributions` returns one signed push per feature plus the base value; the sum reconstructs the raw score (max abs error 8.5e-14, covered by test). `top_drivers`/`explain_rows` rank absolute pushes per row, optionally positive-only, and attach the real feature value. `scripts/explain_risk.py` scores one test day, ranks assets, writes `data/processed/risk_explanations.json`. Example 2025-12-31: PUMP-053 risk 65.0%, driven by `vibration_ma168` (17.11, +8.106), `vibration_ma24` (16.15, +3.878) and `hours_since_maintenance` (1427 h, +1.773). Refactor: `fit_models()` in `model.py` now owns train/calibrate/threshold so training and explanation share one path; `train_model.py` metrics unchanged (PR-AUC 0.657). Notebook §9.1–9.2 added; docs "Etapa 7"; README stage 7 checked. Tests 28/28, ruff clean.

**L13 — T8 started.** Dashboard format chosen by the user: Streamlit (interactive, filterable, standard portfolio artifact). Data is precomputed by a script into `data/processed/dashboard/` so the app never retrains on interaction; visual decisions stay in testable pure functions in `src/pumpguard/dashboard.py`. Priority order is a documented business policy (`risk_7d × criticality weight`, A=1.5/B=1.0/C=0.6), not a model output.

**L14 — T8 dashboard delivered.** Streamlit 1.68 + Altair 6.3 added (`uv add streamlit`). `src/pumpguard/dashboard.py` owns ranking (`rank_fleet`), alert flagging (inclusive threshold), priority policy, history window, driver selection and operator-facing labels; 9 new tests cover ordering, threshold boundary, criticality policy (including custom weights), window bounds and driver text. `scripts/build_dashboard_data.py` reuses `fit_models`, scores the test block, and writes `fleet_risk.parquet` (3,660 rows = 60 assets × 61 days), `drivers.parquet` (18,299 rows, top 5 per asset-day), `history.parquet` (172,800 hourly rows, 2025-09-03→12-31), `events.parquet` (124 maintenance/failure events) and `manifest.json`. `app.py` has three views (priority list, asset detail, fleet view), filters by day/site/criticality/threshold, and an expander that explains risk vs. drivers. Verified with `streamlit.testing.v1.AppTest`: default run and interactions (threshold 0, older day, other asset, single-site filter) raise no exceptions. Measured 31/12/2025: 60 assets, mean risk 1.7%, 1 alert (PUMP-053, 65.0%, A) with drivers `Vibration (7-day avg) 17.1 (+8.11)`, `Vibration (24 h avg) 16.2 (+3.88)`, `Hours since maintenance 1,427 (+1.77)`; priority policy moves PUMP-047 (A) from risk rank 10 to priority rank 6. Notebook §10 added; docs "Etapa 8" and map updated; README dashboard section + stage 8 checked. Independent verification caught the manifest reading model metrics from the wrong JSON level (`test_metrics`); fixed by `evaluation_summary()` with nested-payload tests, so the caption reads PR-AUC 0.657 vs 0.096 instead of nan. `tests/test_dashboard_regression.py` pins the manifest contract, the 31/12 KPIs, threshold-0 behaviour and the test-split/priority policy (skipped when the artifacts are absent). Tests 45/45, ruff clean.

**L15 — Feature closed.** All tasks T1–T8 are done and each one is committed on `main`; the T8 work unit is `c358251`. The feature document stays as the specification trail behind the portfolio walkthrough.
