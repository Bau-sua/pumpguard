"""Build the causal asset-hour feature matrix from the raw layer.

Reads the generated tables, computes trailing-window features per asset and
writes a single modelling table to ``data/processed/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pumpguard.features import EQUIPMENT_COL, build_features, feature_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/features_hourly.parquet"),
    )
    parser.add_argument(
        "--min-baseline-hours",
        type=int,
        default=168,
        help="Hours of history required before an asset baseline is trusted.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    readings = pd.read_parquet(args.raw_dir / "fact_sensor_readings.parquet")
    maintenance = pd.read_parquet(args.raw_dir / "fact_maintenance_events.parquet")
    equipment = pd.read_csv(args.raw_dir / "dim_equipment.csv")

    raw_rows = len(readings)
    features = build_features(
        readings,
        maintenance,
        equipment,
        min_baseline_hours=args.min_baseline_hours,
    )
    columns = feature_columns(features)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(args.out, index=False)

    print(f"rows: {raw_rows:,} -> {len(features):,} (warm-up dropped)")
    print(f"assets: {features[EQUIPMENT_COL].nunique():,}")
    print(f"feature columns: {len(columns)}")
    print(f"positive failure_in_7d: {features['failure_in_7d'].mean():.2%}")

    missing = features[columns].isna().mean().sort_values(ascending=False)
    print("highest NaN rates:")
    print(missing.head(8).round(4).to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
