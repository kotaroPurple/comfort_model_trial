"""Generate human-readable figures for BRFSS environment results."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def parse_args() -> argparse.Namespace:
    """Parse CLI args.

    Returns:
        argparse.Namespace: Parsed args.
    """

    parser = argparse.ArgumentParser(description="Plot BRFSS + environment outputs.")
    parser.add_argument("--year", type=int, default=2024, help="Target year.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from comfort_model_trial.brfss_env_viz import generate_visuals

    result_dir = project_root / "data" / "external" / "brfss_env"
    paths = generate_visuals(result_dir=result_dir, year=args.year)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
