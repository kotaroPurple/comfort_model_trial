"""Run StudentLife windowed subjective-state modeling."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import logging


def parse_args() -> argparse.Namespace:
    """Parse CLI args.

    Returns:
        argparse.Namespace: Parsed arguments.
    """

    parser = argparse.ArgumentParser(description="Run StudentLife pipeline.")
    parser.add_argument(
        "--target", type=str, default="stress", choices=["stress", "mood"]
    )
    parser.add_argument(
        "--target-transform",
        type=str,
        default="raw",
        choices=["raw", "ma3"],
    )
    parser.add_argument("--window-days", type=int, default=14)
    parser.add_argument("--min-days", type=int, default=7)
    parser.add_argument("--n-tendency-types", type=int, default=4)
    parser.add_argument("--min-users-per-type", type=int, default=3)
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/raw/studentlife",
        help="Directory containing extracted StudentLife CSV files.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))
    from comfort_model_trial.studentlife_pipeline import StudentLifeConfig, run_pipeline

    cfg = StudentLifeConfig(
        data_root=(project_root / args.data_root),
        output_dir=project_root / "data" / "external" / "studentlife",
        target=args.target,
        target_transform=args.target_transform,
        window_days=args.window_days,
        min_days_per_window=args.min_days,
        n_tendency_types=args.n_tendency_types,
        min_users_per_type=args.min_users_per_type,
    )
    outputs = run_pipeline(cfg)
    for key, path in outputs.items():
        print(f"{key}={path}")


if __name__ == "__main__":
    main()
