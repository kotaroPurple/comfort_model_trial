"""NHANES SRH and vitals baseline analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class NhanesPaths:
    """Container for NHANES XPT paths.

    Args:
        demo: Path to demographic file (DEMO_J.XPT).
        hsq: Path to health questionnaire file (HSQ_J.XPT).
        bpx: Path to blood pressure and pulse file (BPX_J.XPT).
        bmx: Path to body measures file (BMX_J.XPT).
    """

    demo: Path
    hsq: Path
    bpx: Path
    bmx: Path


def build_paths(data_dir: Path) -> NhanesPaths:
    """Build NHANES file paths from a directory.

    Args:
        data_dir: Directory containing XPT files.

    Returns:
        NhanesPaths: Resolved file path set.
    """

    return NhanesPaths(
        demo=data_dir / "DEMO_J.XPT",
        hsq=data_dir / "HSQ_J.XPT",
        bpx=data_dir / "BPX_J.XPT",
        bmx=data_dir / "BMX_J.XPT",
    )


def _read_xpt(path: Path) -> pd.DataFrame:
    """Read an NHANES XPT file.

    Args:
        path: File path.

    Returns:
        pd.DataFrame: Parsed table.
    """

    if not path.exists():
        raise FileNotFoundError(f"Missing NHANES file: {path}")
    return pd.read_sas(path, format="xport")


def _mean_if_exists(frame: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Average available numeric columns in row-wise manner.

    Args:
        frame: Source DataFrame.
        cols: Candidate numeric columns.

    Returns:
        pd.Series: Row-wise mean with NaN if no values are available.
    """

    use_cols = [col for col in cols if col in frame.columns]
    if not use_cols:
        return pd.Series(index=frame.index, dtype="float64")
    return frame[use_cols].mean(axis=1, skipna=True)


def load_merged_dataset(paths: NhanesPaths) -> pd.DataFrame:
    """Load and merge DEMO/HSQ/BPX/BMX tables.

    Args:
        paths: NHANES file paths.

    Returns:
        pd.DataFrame: Merged participant-level table.
    """

    demo = _read_xpt(paths.demo)
    hsq = _read_xpt(paths.hsq)
    bpx = _read_xpt(paths.bpx)
    bmx = _read_xpt(paths.bmx)

    bpx_small = pd.DataFrame(
        {
            "SEQN": bpx["SEQN"],
            "sbp_mean": _mean_if_exists(bpx, ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"]),
            "dbp_mean": _mean_if_exists(bpx, ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]),
            "pulse_mean": _mean_if_exists(bpx, ["BPXPLS"]),
        }
    )

    columns_demo = ["SEQN", "RIDAGEYR", "RIAGENDR"]
    columns_hsq = ["SEQN", "HSD010"]
    columns_bmx = ["SEQN", "BMXBMI"]

    merged = (
        demo[columns_demo]
        .merge(hsq[columns_hsq], on="SEQN", how="inner")
        .merge(bpx_small, on="SEQN", how="left")
        .merge(bmx[columns_bmx], on="SEQN", how="left")
    )
    return merged


def prepare_analysis_frame(merged: pd.DataFrame) -> pd.DataFrame:
    """Prepare model-ready table for SRH vs vitals.

    Args:
        merged: Raw merged table.

    Returns:
        pd.DataFrame: Table with modeling columns and no NA rows.
    """

    frame = merged.copy()
    frame = frame.rename(
        columns={
            "RIDAGEYR": "age_years",
            "RIAGENDR": "sex_code",
            "BMXBMI": "bmi",
            "HSD010": "srh_code",
        }
    )
    frame["male"] = (frame["sex_code"] == 1).astype(int)

    # SRH coding: 1=excellent, 2=very good, 3=good, 4=fair, 5=poor, 7/9=missing.
    valid_srh = frame["srh_code"].isin([1, 2, 3, 4, 5])
    frame = frame.loc[valid_srh].copy()
    frame["srh_poor_fair"] = frame["srh_code"].isin([4, 5]).astype(int)

    keep_cols = [
        "SEQN",
        "srh_code",
        "srh_poor_fair",
        "age_years",
        "male",
        "bmi",
        "sbp_mean",
        "dbp_mean",
        "pulse_mean",
    ]
    clean = frame[keep_cols].dropna().reset_index(drop=True)
    return clean


def fit_logit_srh(
    frame: pd.DataFrame,
) -> sm.discrete.discrete_model.BinaryResultsWrapper:
    """Fit logistic regression for poor/fair SRH.

    Args:
        frame: Analysis DataFrame returned by prepare_analysis_frame.

    Returns:
        BinaryResultsWrapper: Fitted logit result.
    """

    y = frame["srh_poor_fair"]
    x = frame[["age_years", "male", "bmi", "sbp_mean", "dbp_mean", "pulse_mean"]]
    x = sm.add_constant(x, has_constant="add")
    model = sm.Logit(y, x)
    return model.fit(disp=False)


def summarize_odds_ratios(
    result: sm.discrete.discrete_model.BinaryResultsWrapper,
) -> pd.DataFrame:
    """Build odds-ratio summary table from fitted model.

    Args:
        result: Fitted logistic regression result.

    Returns:
        pd.DataFrame: Coefficients, odds-ratios, confidence intervals, and p-values.
    """

    params = result.params
    conf = result.conf_int()
    odds = np.exp(params)
    conf_odds = np.exp(conf)
    summary = pd.DataFrame(
        {
            "coef": params,
            "odds_ratio": odds,
            "ci_low": conf_odds[0],
            "ci_high": conf_odds[1],
            "p_value": result.pvalues,
        }
    )
    return summary


def run_baseline(data_dir: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full baseline pipeline and save artifacts.

    Args:
        data_dir: NHANES XPT directory.
        output_dir: Output directory for CSV and model summary.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            - analysis frame
            - odds-ratio summary frame
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = build_paths(data_dir)
    merged = load_merged_dataset(paths)
    analysis = prepare_analysis_frame(merged)
    result = fit_logit_srh(analysis)
    odds_table = summarize_odds_ratios(result)

    analysis.to_csv(output_dir / "nhanes_analysis_frame.csv", index=False)
    odds_table.to_csv(output_dir / "nhanes_logit_odds_ratio.csv", index=True)
    (output_dir / "nhanes_logit_summary.txt").write_text(result.summary2().as_text())

    LOGGER.info("rows_merged=%s rows_analysis=%s", len(merged), len(analysis))
    return analysis, odds_table
