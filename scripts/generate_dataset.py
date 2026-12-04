"""Generate the synthetic fleet dataset and its validation report.

Usage:
    uv run python scripts/generate_dataset.py
    uv run python scripts/generate_dataset.py --equipment 80 --months 12 --seed 7
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pumpguard.sim.config import SimulationConfig
from pumpguard.sim.generator import generate_fleet_dataset
from pumpguard.sim.validation import build_validation_report, print_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equipment", type=int, default=60, help="number of assets")
    parser.add_argument("--months", type=int, default=12, help="months of hourly history")
    parser.add_argument("--seed", type=int, default=20260101, help="random seed")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw"),
        help="output directory for the generated tables",
    )
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    cfg = SimulationConfig(
        seed=args.seed,
        n_equipment=args.equipment,
        months=args.months,
        out_dir=args.out,
    )

    bundle = generate_fleet_dataset(cfg)
    report = build_validation_report(
        bundle["readings"], bundle["latent"], bundle["failures"], bundle["fleet_truth"]
    )
    (Path(cfg.out_dir) / "validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print_report(report)
    print(f"\nTables written to {cfg.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
