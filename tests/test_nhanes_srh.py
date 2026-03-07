"""Tests for NHANES SRH preprocessing."""

from __future__ import annotations

import pandas as pd

from comfort_model_trial.nhanes_srh import prepare_analysis_frame


def test_prepare_analysis_frame_filters_and_binarizes_srh() -> None:
    frame = pd.DataFrame(
        {
            "SEQN": [1, 2, 3],
            "RIDAGEYR": [30, 44, 52],
            "RIAGENDR": [1, 2, 1],
            "BMXBMI": [22.0, 25.1, 27.3],
            "HSD010": [1, 4, 7],
            "sbp_mean": [110.0, 124.0, 130.0],
            "dbp_mean": [70.0, 80.0, 82.0],
            "pulse_mean": [62.0, 70.0, 74.0],
        }
    )

    out = prepare_analysis_frame(frame)

    assert len(out) == 2
    assert out["srh_poor_fair"].tolist() == [0, 1]
    assert out["male"].tolist() == [1, 0]
