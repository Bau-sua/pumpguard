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
| T4 | S7 | pending | pending | EDA notebook: what separates a failing pump from a hard-working one |
| T5 | S7 | pending | pending | asset-day features normalised by operating context |
| T6 | S1, S7 | pending | pending | 7-day risk model, time-based split, PR-AUC + precision@k |
| T7 | S7 | pending | pending | per-asset risk drivers (SHAP or equivalent) |
| T8 | S7 | pending | pending | dashboard: ranked fleet, history, alerts, priority recommendation |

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
