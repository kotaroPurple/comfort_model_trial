"""Visualization for StudentLife subjective-state predictions."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_visuals(
    result_dir: Path, target: str, target_transform: str = "raw"
) -> list[Path]:
    """Generate plots from StudentLife prediction outputs.

    Args:
        result_dir: Output directory from StudentLife pipeline.
        target: Target name (`stress` or `mood`).
        target_transform: Label transform suffix (`raw` or `ma3`).

    Returns:
        list[Path]: Saved figure paths.
    """

    suffix = f"{target}_{target_transform}"
    pred_path = result_dir / f"studentlife_predictions_{suffix}.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {pred_path}")
    pred = pd.read_csv(pred_path)
    pred["window_end"] = pd.to_datetime(pred["window_end"])

    fig_dir = result_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    out1 = fig_dir / f"studentlife_actual_vs_pred_{suffix}.png"
    out2 = fig_dir / f"studentlife_error_hist_{suffix}.png"
    out3 = fig_dir / f"studentlife_timeseries_{suffix}.png"
    out4 = fig_dir / f"studentlife_dashboard_{suffix}.png"

    title = f"{target} ({target_transform})"
    _plot_actual_vs_pred(pred, out1, title)
    _plot_error_hist(pred, out2, title)
    _plot_timeseries(pred, out3, title)
    _plot_dashboard(pred, out4, title)

    return [out1, out2, out3, out4]


def _plot_actual_vs_pred(pred: pd.DataFrame, out_path: Path, target: str) -> None:
    x = pred["label_value"].to_numpy()
    y = pred["pred"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.scatter(x, y, alpha=0.5, s=20)
    vmin = float(np.nanmin([x.min(), y.min()]))
    vmax = float(np.nanmax([x.max(), y.max()]))
    ax.plot([vmin, vmax], [vmin, vmax], linestyle="--", linewidth=1)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"StudentLife {target}: Actual vs Predicted")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_error_hist(pred: pd.DataFrame, out_path: Path, target: str) -> None:
    err = pred["label_value"] - pred["pred"]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.hist(err, bins=30, alpha=0.8)
    ax.axvline(0.0, linestyle="--", linewidth=1)
    ax.set_title(f"StudentLife {target}: Prediction Error")
    ax.set_xlabel("Actual - Predicted")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_timeseries(pred: pd.DataFrame, out_path: Path, target: str) -> None:
    df = pred.sort_values("window_end").copy()
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.plot(df["window_end"], df["label_value"], label="Actual", linewidth=1.5)
    ax.plot(df["window_end"], df["pred"], label="Predicted", linewidth=1.5)
    ax.set_title(f"StudentLife {target}: Time Split Test Sequence")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_dashboard(pred: pd.DataFrame, out_path: Path, target: str) -> None:
    df = pred.sort_values("window_end").copy()
    mae = float((df["label_value"] - df["pred"]).abs().mean())
    rmse = float(np.sqrt(((df["label_value"] - df["pred"]) ** 2).mean()))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].scatter(df["label_value"], df["pred"], alpha=0.4, s=16)
    axes[0, 0].set_title("Actual vs Predicted")
    axes[0, 0].set_xlabel("Actual")
    axes[0, 0].set_ylabel("Pred")
    axes[0, 0].grid(alpha=0.3)

    err = df["label_value"] - df["pred"]
    axes[0, 1].hist(err, bins=25, alpha=0.8)
    axes[0, 1].axvline(0.0, linestyle="--", linewidth=1)
    axes[0, 1].set_title("Error Distribution")
    axes[0, 1].set_xlabel("Actual - Pred")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(df["window_end"], df["label_value"], label="Actual")
    axes[1, 0].plot(df["window_end"], df["pred"], label="Predicted")
    axes[1, 0].set_title("Time Sequence")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].axis("off")
    text = (
        f"Target: {target}\n"
        f"Test rows: {len(df)}\n"
        f"Users in test: {df['user_id'].nunique()}\n"
        f"MAE: {mae:.4f}\n"
        f"RMSE: {rmse:.4f}"
    )
    axes[1, 1].text(0.05, 0.95, text, va="top")

    fig.suptitle(f"StudentLife {target} Prediction Dashboard")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
