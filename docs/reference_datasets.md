# Reference datasets for predictive maintenance

Before designing a simulator it is worth knowing what real condition-monitoring
data actually looks like. This note summarises the public datasets that shaped
the `pumpguard` simulation, what each one teaches, and what it does not cover.

## 1. NASA C-MAPSS — turbofan degradation

Fleet of simulated jet engines, each running from healthy to failure; 21 sensor
channels per engine, sampled per flight cycle. Four sub-datasets vary the number
of operating conditions (one vs six) and the number of failure modes (one vs
two: HPC and fan degradation).

- **Teaches:** run-to-failure trajectories, unit-to-unit variability in initial
  wear, the fact that several sensors are constant or redundant, and that
  operating conditions must be normalised before comparing sensors.
- **Does not cover:** maintenance. The simulation has no repairs, so wear is
  monotonic — which is exactly what a real fleet is *not*.
- Source: <https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data>

**Adopted here:** one latent wear path per asset, monotonically increasing
between repairs, projected onto noisy sensors, with per-asset initial wear.

## 2. MetroPT-3 — metro air production unit

Real 1 Hz telemetry from a compressor on a metro train: pressure, oil
temperature, motor current, plus digital valve signals. About 1.5 million rows
over six months and four documented failures (three air leaks, one oil leak).

- **Teaches:** what failure *precursors* look like in practice — pressure
  instability hours before the breakdown, oil temperature drifting before an oil
  leak — and how a maintenance report becomes ground truth.
- **Does not cover:** many assets. It is one unit, so cross-asset learning is
  impossible.
- Source: <https://archive.ics.uci.edu/dataset/791/metropt+3+dataset>

**Adopted here:** the same physical quantities (temperature, vibration,
pressure, current, flow), and the idea that a failure has an *observable window*
before it happens, not a single timestamp.

## 3. AI4I 2020 — synthetic milling-machine failures

10,000 rows of a milling process with five labelled failure modes: tool wear,
heat dissipation, power, overstrain and random. The labels are generated from
explicit rules (e.g. overstrain when `tool_wear × torque` exceeds a
variant-dependent threshold).

- **Teaches:** a failure *taxonomy* is more useful than a binary label, and
  synthetic data is legitimate when the generating mechanism is documented.
- **Warning:** because the labels come from fixed thresholds on the inputs, a
  model can recover them almost perfectly. That inflates scores relative to a
  real machine, which does not fail by fixed rules.
- Source: <https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset>

**Adopted here:** named failure modes with distinct sensor signatures — and the
opposite of AI4I's weakness: wear is *not* a deterministic function of the
observed features, so no model can reach a perfect score.

## 4. Supporting references

- **NASA IMS / CWRU / Paderborn bearing datasets** — vibration spectra of
  bearings at different degradation stages. Basis for the vibration-dominant
  signature of bearing wear.
- **SCANIA APS failure dataset** — truck fleet with repair records and cost
  asymmetry. Basis for treating maintenance as a *prioritisation* problem with
  costs, not just a classification problem.
- **ISO 10816** — vibration severity zones for industrial machines. Basis for
  the realistic scale of vibration readings (a healthy pump sits near 2 mm/s;
  a failing one climbs past 10).

## What the simulation deliberately keeps

| Real-world property | How it appears in `pumpguard` |
|---|---|
| Several failure mechanisms | Six modes + one unpredictable mode |
| Sensor noise and dropouts | Gaussian noise, random gaps, multi-hour blackouts |
| Operating-context confounder | Load (daily/weekly/production campaign) and ambient temperature |
| Partial preventive maintenance | Per-mode restoration factor: greasing barely helps bearings |
| Repairs reset some damage, not all | Corrective maintenance resets wear; PM only reduces it |
| Unpredictable failures | A hazard-rate mode with no precursor |
| Cost asymmetry | Per-mode downtime and repair cost |

## What it deliberately does not keep

- **Multiple simultaneous mechanisms per asset.** One dominant mechanism per
  asset keeps the ground truth interpretable; real assets can degrade along two
  paths at once.
- **Sensor cross-talk and calibration drift.** Real sensors drift; modeling that
  would add a second, slower failure mode.
- **Spare-parts availability.** The dashboard recommends a priority order, not a
  constrained scheduling optimisation.
