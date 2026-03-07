"""Tests for BRFSS + environment pipeline transforms."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from comfort_model_trial.brfss_env_pipeline import (
    aggregate_state_month,
    build_state_month_panel,
    load_noaa_state_monthly,
    prepare_brfss_individual,
)


def test_prepare_brfss_individual_parses_fields() -> None:
    raw = pd.DataFrame(
        {
            "_STATE": [6, 6, 12],
            "GENHLTH": [1, 4, 5],
            "IDATE": ["01012024", "01312024", "02012024"],
            "_AGE80": [30, 60, 50],
            "SEX": [1, 2, 1],
            "_BMI5": [2300, 2800, 3100],
        }
    )
    out = prepare_brfss_individual(raw)

    assert len(out) == 3
    assert out["srh_poor_fair"].tolist() == [0.0, 1.0, 1.0]
    assert out["month"].tolist() == [1, 1, 2]
    assert out["bmi"].round(1).tolist() == [23.0, 28.0, 31.0]


def test_aggregate_and_build_panel() -> None:
    brfss = pd.DataFrame(
        {
            "state_fips": [6, 6, 6, 12],
            "year": [2024, 2024, 2024, 2024],
            "month": [1, 1, 2, 1],
            "srh_poor_fair": [0.0, 1.0, 1.0, 0.0],
            "age_years": [30, 50, 60, 40],
            "male": [1.0, 0.0, 1.0, 0.0],
            "bmi": [24.0, 30.0, 32.0, 26.0],
        }
    )
    panel = aggregate_state_month(brfss)
    assert set(panel.columns) >= {
        "state_fips",
        "year",
        "month",
        "n",
        "poor_fair_rate",
        "age_mean",
        "male_rate",
        "bmi_mean",
    }

    noaa = pd.DataFrame(
        {
            "state_fips": [6, 6, 12],
            "year": [2024, 2024, 2024],
            "month": [1, 2, 1],
            "temp_mean_c": [10.0, 11.0, 20.0],
        }
    )
    epa = pd.DataFrame(
        {
            "state_fips": [6, 6, 12],
            "year": [2024, 2024, 2024],
            "month": [1, 2, 1],
            "pm25_mean": [9.1, 8.5, 7.0],
        }
    )
    merged = build_state_month_panel(
        brfss_individual=brfss, noaa_monthly=noaa, epa_monthly=epa
    )
    assert len(merged) == 3
    assert {"temp_mean_c", "pm25_mean"}.issubset(set(merged.columns))


def test_load_noaa_state_monthly_converts_fahrenheit(tmp_path: Path) -> None:
    noaa_path = tmp_path / "noaa.csv"
    pd.DataFrame(
        {
            "state_fips": [6],
            "year": [2024],
            "month": [1],
            "temp_mean_f": [50.0],
        }
    ).to_csv(noaa_path, index=False)

    out = load_noaa_state_monthly(noaa_path)
    assert len(out) == 1
    assert abs(out.iloc[0]["temp_mean_c"] - 10.0) < 1e-9
