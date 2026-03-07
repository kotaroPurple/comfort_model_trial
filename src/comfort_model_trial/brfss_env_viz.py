"""Visualization utilities for BRFSS + environment modeling outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _plot_monthly_trends(panel: pd.DataFrame, out_path: Path) -> None:
    monthly = (
        panel.groupby("month", as_index=False)
        .agg(poor_fair_rate=("poor_fair_rate", "mean"), pm25_mean=("pm25_mean", "mean"))
        .sort_values("month")
    )

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(monthly["month"], monthly["poor_fair_rate"] * 100.0, marker="o")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Poor/Fair SRH Rate (%)")
    ax1.set_title("Monthly Trend: SRH and PM2.5")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(monthly["month"], monthly["pm25_mean"], marker="s", linestyle="--")
    ax2.set_ylabel("PM2.5 Mean (ug/m^3)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_pm25_vs_srh(panel: pd.DataFrame, out_path: Path) -> None:
    x = panel["pm25_mean"].to_numpy()
    y = (panel["poor_fair_rate"] * 100.0).to_numpy()

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.scatter(x, y, alpha=0.4, s=18)
    if len(panel) > 2:
        slope, intercept = np.polyfit(x, y, deg=1)
        x_line = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 100)
        y_line = intercept + slope * x_line
        ax.plot(x_line, y_line, linewidth=2)
        ax.text(
            0.02,
            0.95,
            f"Slope: {slope:.2f} (% per ug/m^3)",
            transform=ax.transAxes,
            ha="left",
            va="top",
        )

    ax.set_xlabel("PM2.5 Mean (ug/m^3)")
    ax.set_ylabel("Poor/Fair SRH Rate (%)")
    ax.set_title("State-Month PM2.5 vs Poor/Fair SRH")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_state_ranking(panel: pd.DataFrame, out_path: Path) -> None:
    state_rank = (
        panel.groupby("state_fips", as_index=False)
        .agg(poor_fair_rate=("poor_fair_rate", "mean"))
        .sort_values("poor_fair_rate", ascending=False)
        .head(15)
    )
    state_rank["label"] = state_rank["state_fips"].map(lambda x: f"{int(x):02d}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(state_rank["label"], state_rank["poor_fair_rate"] * 100.0)
    ax.invert_yaxis()
    ax.set_xlabel("Poor/Fair SRH Rate (%)")
    ax.set_ylabel("State FIPS")
    ax.set_title("Top 15 States by Poor/Fair SRH (Mean)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_model_coefficients(
    logit_coef: pd.DataFrame,
    mixed_coef: pd.DataFrame,
    out_path: Path,
) -> None:
    logit_plot = logit_coef.drop(index=["Intercept"], errors="ignore").copy()
    logit_plot = logit_plot[["odds_ratio"]].sort_values("odds_ratio")
    logit_plot["label"] = logit_plot.index

    mixed_plot = mixed_coef.drop(
        index=["Intercept", "Group Var"], errors="ignore"
    ).copy()
    mixed_plot = mixed_plot[["coef"]].sort_values("coef")
    mixed_plot["label"] = mixed_plot.index

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].barh(logit_plot["label"], logit_plot["odds_ratio"])
    axes[0].axvline(1.0, linestyle="--", linewidth=1)
    axes[0].set_title("Logit Odds Ratios")
    axes[0].set_xlabel("Odds Ratio")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(mixed_plot["label"], mixed_plot["coef"])
    axes[1].axvline(0.0, linestyle="--", linewidth=1)
    axes[1].set_title("MixedLM Coefficients")
    axes[1].set_xlabel("Coefficient")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_dashboard(
    panel: pd.DataFrame,
    logit_coef: pd.DataFrame,
    mixed_coef: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    monthly = (
        panel.groupby("month", as_index=False)
        .agg(poor_fair_rate=("poor_fair_rate", "mean"), pm25_mean=("pm25_mean", "mean"))
        .sort_values("month")
    )
    axes[0, 0].plot(monthly["month"], monthly["poor_fair_rate"] * 100.0, marker="o")
    axes[0, 0].set_title("Monthly Poor/Fair SRH")
    axes[0, 0].set_xlabel("Month")
    axes[0, 0].set_ylabel("Rate (%)")
    axes[0, 0].grid(alpha=0.3)

    x = panel["pm25_mean"].to_numpy()
    y = (panel["poor_fair_rate"] * 100.0).to_numpy()
    axes[0, 1].scatter(x, y, alpha=0.35, s=14)
    if len(panel) > 2:
        slope, intercept = np.polyfit(x, y, deg=1)
        x_line = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 100)
        axes[0, 1].plot(x_line, intercept + slope * x_line, linewidth=2)
    axes[0, 1].set_title("PM2.5 vs Poor/Fair SRH")
    axes[0, 1].set_xlabel("PM2.5")
    axes[0, 1].set_ylabel("Rate (%)")
    axes[0, 1].grid(alpha=0.3)

    state_rank = (
        panel.groupby("state_fips", as_index=False)
        .agg(poor_fair_rate=("poor_fair_rate", "mean"))
        .sort_values("poor_fair_rate", ascending=False)
        .head(10)
    )
    state_rank["label"] = state_rank["state_fips"].map(lambda x: f"{int(x):02d}")
    axes[1, 0].barh(state_rank["label"], state_rank["poor_fair_rate"] * 100.0)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_title("Top 10 States (Poor/Fair SRH)")
    axes[1, 0].set_xlabel("Rate (%)")
    axes[1, 0].grid(axis="x", alpha=0.3)

    logit_plot = logit_coef.drop(index=["Intercept"], errors="ignore")
    logit_plot = logit_plot.sort_values("odds_ratio")
    axes[1, 1].barh(logit_plot.index, logit_plot["odds_ratio"])
    axes[1, 1].axvline(1.0, linestyle="--", linewidth=1)
    axes[1, 1].set_title("Logit Odds Ratios")
    axes[1, 1].set_xlabel("OR")
    axes[1, 1].grid(axis="x", alpha=0.3)

    fig.suptitle("BRFSS + EPA Environment Modeling Summary")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_visuals(result_dir: Path, year: int) -> list[Path]:
    """Generate figures for BRFSS environment modeling outputs.

    Args:
        result_dir: Output directory from run_brfss_env_pipeline.
        year: Target year to load.

    Returns:
        list[Path]: Created image paths.
    """

    panel_path = result_dir / f"state_month_panel_{year}.csv"
    logit_coef_path = result_dir / f"logit_coef_{year}.csv"
    mixed_coef_path = result_dir / f"mixedlm_coef_{year}.csv"
    if (
        not panel_path.exists()
        or not logit_coef_path.exists()
        or not mixed_coef_path.exists()
    ):
        raise FileNotFoundError("Run BRFSS environment pipeline first.")

    panel = pd.read_csv(panel_path)
    logit_coef = pd.read_csv(logit_coef_path, index_col=0)
    mixed_coef = pd.read_csv(mixed_coef_path, index_col=0)

    fig_dir = result_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    out1 = fig_dir / f"monthly_trends_{year}.png"
    out2 = fig_dir / f"pm25_vs_srh_{year}.png"
    out3 = fig_dir / f"state_ranking_{year}.png"
    out4 = fig_dir / f"model_coefficients_{year}.png"
    out5 = fig_dir / f"dashboard_summary_{year}.png"

    _plot_monthly_trends(panel, out1)
    _plot_pm25_vs_srh(panel, out2)
    _plot_state_ranking(panel, out3)
    _plot_model_coefficients(logit_coef, mixed_coef, out4)
    _plot_dashboard(panel, logit_coef, mixed_coef, out5)

    return [out1, out2, out3, out4, out5]
