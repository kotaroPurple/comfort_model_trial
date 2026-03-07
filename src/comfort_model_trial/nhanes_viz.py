"""Visualization utilities for NHANES SRH baseline outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SRH_LABELS = {
    1: "Excellent",
    2: "Very good",
    3: "Good",
    4: "Fair",
    5: "Poor",
}

FEATURE_LABELS = {
    "age_years": "Age (1 year)",
    "male": "Male (vs Female)",
    "bmi": "BMI (1 kg/m^2)",
    "sbp_mean": "Systolic BP (1 mmHg)",
    "dbp_mean": "Diastolic BP (1 mmHg)",
    "pulse_mean": "Pulse (1 bpm)",
}


def _plot_srh_distribution(analysis: pd.DataFrame, out_path: Path) -> None:
    srh_counts = analysis["srh_code"].astype(int).map(SRH_LABELS).value_counts()
    ordered = ["Excellent", "Very good", "Good", "Fair", "Poor"]
    srh_counts = srh_counts.reindex(ordered, fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(srh_counts.index, srh_counts.values)
    ax.set_title("SRH Distribution (NHANES 2017-2018)")
    ax.set_ylabel("Participants")
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_poor_fair_rates(analysis: pd.DataFrame, out_path: Path) -> None:
    age_bins = [20, 30, 40, 50, 60, 70, 80]
    age_labels = ["20s", "30s", "40s", "50s", "60s", "70+"]
    tmp = analysis.copy()
    tmp["age_group"] = pd.cut(
        tmp["age_years"], bins=age_bins, labels=age_labels, right=False
    )
    tmp["bmi_group"] = pd.qcut(tmp["bmi"], q=5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])

    age_rate = tmp.groupby("age_group", observed=True)["srh_poor_fair"].mean() * 100.0
    bmi_rate = tmp.groupby("bmi_group", observed=True)["srh_poor_fair"].mean() * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(age_rate.index.astype(str), age_rate.values)
    axes[0].set_title("Poor/Fair SRH Rate by Age Group")
    axes[0].set_ylabel("Rate (%)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(bmi_rate.index.astype(str), bmi_rate.values)
    axes[1].set_title("Poor/Fair SRH Rate by BMI Quintile")
    axes[1].set_ylabel("Rate (%)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_odds_ratios(odds_table: pd.DataFrame, out_path: Path) -> None:
    model = odds_table.drop(index=["const"], errors="ignore").copy()
    model = model.loc[[c for c in FEATURE_LABELS if c in model.index]]
    model["label"] = model.index.map(FEATURE_LABELS)
    model = model.sort_values("odds_ratio")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y_pos = range(len(model))
    lower = model["odds_ratio"] - model["ci_low"]
    upper = model["ci_high"] - model["odds_ratio"]
    ax.errorbar(
        model["odds_ratio"],
        y_pos,
        xerr=[lower, upper],
        fmt="o",
        capsize=4,
    )
    ax.axvline(1.0, linestyle="--", linewidth=1)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(model["label"])
    ax.set_xlabel("Odds Ratio (Poor/Fair SRH)")
    ax.set_title("Logistic Regression Effect Sizes")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_dashboard(
    analysis: pd.DataFrame,
    odds_table: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    srh_counts = analysis["srh_code"].astype(int).map(SRH_LABELS).value_counts()
    ordered = ["Excellent", "Very good", "Good", "Fair", "Poor"]
    srh_counts = srh_counts.reindex(ordered, fill_value=0)
    axes[0, 0].bar(srh_counts.index, srh_counts.values)
    axes[0, 0].set_title("SRH Distribution")
    axes[0, 0].grid(axis="y", alpha=0.3)

    age_bins = [20, 30, 40, 50, 60, 70, 80]
    age_labels = ["20s", "30s", "40s", "50s", "60s", "70+"]
    tmp = analysis.copy()
    tmp["age_group"] = pd.cut(
        tmp["age_years"], bins=age_bins, labels=age_labels, right=False
    )
    age_rate = tmp.groupby("age_group", observed=True)["srh_poor_fair"].mean() * 100.0
    axes[0, 1].bar(age_rate.index.astype(str), age_rate.values)
    axes[0, 1].set_title("Poor/Fair SRH by Age")
    axes[0, 1].set_ylabel("Rate (%)")
    axes[0, 1].grid(axis="y", alpha=0.3)

    tmp["bmi_group"] = pd.qcut(tmp["bmi"], q=5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    bmi_rate = tmp.groupby("bmi_group", observed=True)["srh_poor_fair"].mean() * 100.0
    axes[1, 0].bar(bmi_rate.index.astype(str), bmi_rate.values)
    axes[1, 0].set_title("Poor/Fair SRH by BMI Quintile")
    axes[1, 0].set_ylabel("Rate (%)")
    axes[1, 0].grid(axis="y", alpha=0.3)

    model = odds_table.drop(index=["const"], errors="ignore").copy()
    model = model.loc[[c for c in FEATURE_LABELS if c in model.index]]
    model["label"] = model.index.map(FEATURE_LABELS)
    model = model.sort_values("odds_ratio")
    y_pos = range(len(model))
    lower = model["odds_ratio"] - model["ci_low"]
    upper = model["ci_high"] - model["odds_ratio"]
    axes[1, 1].errorbar(
        model["odds_ratio"],
        y_pos,
        xerr=[lower, upper],
        fmt="o",
        capsize=4,
    )
    axes[1, 1].axvline(1.0, linestyle="--", linewidth=1)
    axes[1, 1].set_yticks(list(y_pos))
    axes[1, 1].set_yticklabels(model["label"])
    axes[1, 1].set_xlabel("Odds Ratio")
    axes[1, 1].set_title("Logit OR (Poor/Fair SRH)")
    axes[1, 1].grid(axis="x", alpha=0.3)

    fig.suptitle("NHANES SRH + Vital Baseline (Human-readable Summary)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_visuals(result_dir: Path) -> list[Path]:
    """Generate visualization images from baseline CSV outputs.

    Args:
        result_dir: Directory containing baseline output CSV files.

    Returns:
        list[Path]: Saved figure paths.
    """

    analysis_path = result_dir / "nhanes_analysis_frame.csv"
    odds_path = result_dir / "nhanes_logit_odds_ratio.csv"
    if not analysis_path.exists() or not odds_path.exists():
        raise FileNotFoundError("Run baseline first to create CSV outputs.")

    analysis = pd.read_csv(analysis_path)
    odds_table = pd.read_csv(odds_path, index_col=0)

    fig_dir = result_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    out1 = fig_dir / "srh_distribution.png"
    out2 = fig_dir / "poor_fair_rate_by_groups.png"
    out3 = fig_dir / "logit_odds_ratio_forest.png"
    out4 = fig_dir / "dashboard_summary.png"

    _plot_srh_distribution(analysis, out1)
    _plot_poor_fair_rates(analysis, out2)
    _plot_odds_ratios(odds_table, out3)
    _plot_dashboard(analysis, odds_table, out4)

    return [out1, out2, out3, out4]
