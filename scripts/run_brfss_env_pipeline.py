"""Run BRFSS + NOAA + EPA integration and mixed-effects modeling."""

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

    parser = argparse.ArgumentParser(
        description="Run BRFSS + NOAA + EPA pipeline with mixed-effects model."
    )
    parser.add_argument("--year", type=int, default=2024, help="Target year.")
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable automatic download/fetch and require local files.",
    )
    parser.add_argument(
        "--max-panel-rows",
        type=int,
        default=None,
        help="Optional cap for panel rows used in model fitting.",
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

    from comfort_model_trial.brfss_env_pipeline import PipelineConfig, run_pipeline

    outputs = run_pipeline(
        project_root=project_root,
        config=PipelineConfig(year=args.year, max_panel_rows=args.max_panel_rows),
        allow_download=not args.no_download,
    )
    for key, path in outputs.items():
        print(f"{key}={path}")


if __name__ == "__main__":
    main()
