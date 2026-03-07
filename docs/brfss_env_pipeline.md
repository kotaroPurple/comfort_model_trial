# BRFSS + NOAA + EPA Pipeline

## Goal

State-month panel modeling of subjective health (`GENHLTH`) with:

- NOAA monthly temperature (`temp_mean_c`)
- EPA monthly PM2.5 (`pm25_mean`)
- BRFSS covariates (`age`, `sex`, `bmi`)

## Input Files

Place these files:

- `data/raw/brfss/LLCP2024.XPT`
- `data/raw/epa/daily_88101_2024.csv`
- `data/raw/noaa/state_tavg_monthly_2024.csv`

If `--no-download` is not used, the pipeline tries to fetch missing BRFSS/EPA files.
NOAA is also fetched from NCEI Climate-at-a-Glance when missing.

## Run

```bash
uv run python scripts/run_brfss_env_pipeline.py --year 2024
```

Disable network download:

```bash
uv run python scripts/run_brfss_env_pipeline.py --year 2024 --no-download
```

## Outputs

- `data/external/brfss_env/state_month_panel_2024.csv`
- `data/external/brfss_env/mixedlm_summary_2024.txt`
- `data/external/brfss_env/logit_summary_2024.txt`
- `data/external/brfss_env/mixedlm_coef_2024.csv`
- `data/external/brfss_env/logit_coef_2024.csv`

### Visualizations

Generate figures:

```bash
uv run python scripts/plot_brfss_env.py --year 2024
```

Figure outputs:

- `data/external/brfss_env/figures/monthly_trends_2024.png`
- `data/external/brfss_env/figures/pm25_vs_srh_2024.png`
- `data/external/brfss_env/figures/state_ranking_2024.png`
- `data/external/brfss_env/figures/model_coefficients_2024.png`
- `data/external/brfss_env/figures/dashboard_summary_2024.png`

## Model Notes

- Mixed model is fit on state-month aggregated `poor_fair_rate` with state random intercepts.
- Logistic model is fit on individual BRFSS rows with state-month exposures merged in.
