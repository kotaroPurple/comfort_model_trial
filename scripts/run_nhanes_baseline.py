"""Run NHANES SRH-vitals baseline analysis."""

from __future__ import annotations

from pathlib import Path
import logging
import sys


def main() -> None:
    """Execute baseline pipeline with project-default paths."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))
    from comfort_model_trial.nhanes_srh import run_baseline

    data_dir = project_root / "data" / "raw" / "nhanes"
    output_dir = project_root / "data" / "external" / "nhanes_baseline"
    analysis, odds = run_baseline(data_dir=data_dir, output_dir=output_dir)
    print(f"analysis_rows={len(analysis)}")
    print(f"odds_rows={len(odds)}")
    print(f"outputs={output_dir}")


if __name__ == "__main__":
    main()
