"""Generate visualizations for StudentLife prediction outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        argparse.Namespace: Parsed args.
    """

    parser = argparse.ArgumentParser(description="Plot StudentLife outputs.")
    parser.add_argument(
        "--target", type=str, default="stress", choices=["stress", "mood"]
    )
    parser.add_argument(
        "--target-transform",
        type=str,
        default="raw",
        choices=["raw", "ma3"],
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))
    from comfort_model_trial.studentlife_viz import generate_visuals

    result_dir = project_root / "data" / "external" / "studentlife"
    outputs = generate_visuals(
        result_dir=result_dir,
        target=args.target,
        target_transform=args.target_transform,
    )
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
