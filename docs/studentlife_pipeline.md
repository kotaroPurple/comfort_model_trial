# StudentLife 2-3 Week Modeling

## Goal

Estimate subjective state (`stress` or `mood`) for the same person over time
using rolling 14-day (or 21-day) windows.

## Data Placement

Place extracted StudentLife files under:

- `data/raw/studentlife/`

The loader scans `*.csv` and `*.json` recursively and infers:

- user id from path pattern like `u00`, `u14`, ...
- label files by filename containing `stress` or `mood`
- sensor features from other CSV files as daily event counts

## Run

```bash
uv run python scripts/run_studentlife_pipeline.py --target stress --window-days 14 --min-days 7
```

For 3-week windows:

```bash
uv run python scripts/run_studentlife_pipeline.py --target stress --window-days 21 --min-days 10
```

## Outputs

- `data/external/studentlife/studentlife_daily_label_<target>.csv`
- `data/external/studentlife/studentlife_daily_features_<target>.csv`
- `data/external/studentlife/studentlife_window_table_<target>.csv`
- `data/external/studentlife/studentlife_predictions_<target>.csv`
- `data/external/studentlife/studentlife_model_summary_<target>.txt`
- `data/external/studentlife/studentlife_model_metrics_<target>.csv`

## Visualization

```bash
uv run python scripts/plot_studentlife.py --target stress
```

Generated figures:

- `data/external/studentlife/figures/studentlife_actual_vs_pred_<target>.png`
- `data/external/studentlife/figures/studentlife_error_hist_<target>.png`
- `data/external/studentlife/figures/studentlife_timeseries_<target>.png`
- `data/external/studentlife/figures/studentlife_dashboard_<target>.png`
