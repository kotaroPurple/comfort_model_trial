"""Generate human-readable plots for NHANES baseline outputs."""

from __future__ import annotations

from pathlib import Path
import sys


def main() -> None:
    """Create visualization files from baseline result CSV files."""

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    from comfort_model_trial.nhanes_viz import generate_visuals

    result_dir = project_root / "data" / "external" / "nhanes_baseline"
    paths = generate_visuals(result_dir)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
