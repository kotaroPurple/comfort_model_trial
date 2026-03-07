"""Tests for StudentLife window aggregation."""

from __future__ import annotations

import pandas as pd

from comfort_model_trial.studentlife_pipeline import build_window_table


def test_build_window_table_creates_expected_rows() -> None:
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    labels = pd.DataFrame(
        {
            "user_id": ["u00"] * 10,
            "date": dates,
            "label_value": [1, 2, 3, 2, 4, 3, 5, 4, 4, 5],
        }
    )
    feats = pd.DataFrame(
        {
            "user_id": ["u00"] * 10,
            "date": dates,
            "feature_unlock": [10, 11, 12, 8, 9, 15, 16, 12, 14, 13],
            "feature_calls": [1, 0, 2, 1, 1, 3, 2, 2, 1, 0],
        }
    )

    windows = build_window_table(
        daily_labels=labels,
        daily_features=feats,
        window_days=7,
        min_days_per_window=5,
    )

    assert len(windows) >= 4
    assert "feature_unlock_mean" in windows.columns
    assert "feature_calls_std" in windows.columns
    assert windows["label_value"].notna().all()
