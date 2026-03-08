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
    metrics_path = result_dir / f"studentlife_model_metrics_{suffix}.csv"
    louo_path = result_dir / f"studentlife_model_metrics_louo_{suffix}.csv"
    type_metrics_path = result_dir / f"studentlife_model_metrics_by_type_{suffix}.csv"
    type_profile_path = result_dir / f"studentlife_type_profiles_{suffix}.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {pred_path}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
    if not louo_path.exists():
        raise FileNotFoundError(f"Missing LOUO file: {louo_path}")
    if not type_metrics_path.exists():
        raise FileNotFoundError(f"Missing type metrics file: {type_metrics_path}")
    if not type_profile_path.exists():
        raise FileNotFoundError(f"Missing type profile file: {type_profile_path}")

    pred = pd.read_csv(pred_path)
    metrics = pd.read_csv(metrics_path)
    louo = pd.read_csv(louo_path)
    type_metrics = pd.read_csv(type_metrics_path)
    type_profiles = pd.read_csv(type_profile_path)
    pred["window_end"] = pd.to_datetime(pred["window_end"])

    fig_dir = result_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    out1 = fig_dir / f"studentlife_actual_vs_pred_{suffix}.png"
    out2 = fig_dir / f"studentlife_error_hist_{suffix}.png"
    out3 = fig_dir / f"studentlife_timeseries_{suffix}.png"
    out4 = fig_dir / f"studentlife_dashboard_{suffix}.png"
    out5 = fig_dir / f"studentlife_model_eval_{suffix}.png"
    out6 = fig_dir / f"studentlife_type_eval_{suffix}.png"
    out7 = fig_dir / f"studentlife_cluster_profile_{suffix}.png"
    out8 = fig_dir / f"studentlife_pred_by_type_{suffix}.png"

    title = f"{target} ({target_transform})"
    _plot_actual_vs_pred(pred, out1, title)
    _plot_error_hist(pred, out2, title)
    _plot_timeseries(pred, out3, title)
    _plot_dashboard(pred, out4, title)
    _plot_model_eval(metrics, louo, out5, title)
    _plot_type_eval(type_metrics, out6, title)
    _plot_cluster_profiles(type_profiles, out7, title)
    _plot_pred_by_type(pred, out8, title)

    return [out1, out2, out3, out4, out5, out6, out7, out8]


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


def _plot_model_eval(
    metrics: pd.DataFrame, louo: pd.DataFrame, out_path: Path, target: str
) -> None:
    louo_mean = (
        louo.groupby("model", as_index=False)
        .agg(mae=("mae", "mean"))
        .sort_values("mae")
        .reset_index(drop=True)
    )

    ts = metrics[["model", "mae"]].copy().sort_values("mae").reset_index(drop=True)
    merged = ts.merge(louo_mean, on="model", suffixes=("_time", "_louo"))
    x = np.arange(len(merged))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(x - width / 2, merged["mae_time"], width=width, label="Time Split MAE")
    ax.bar(x + width / 2, merged["mae_louo"], width=width, label="LOUO Mean MAE")
    ax.set_xticks(x)
    ax.set_xticklabels(merged["model"], rotation=20, ha="right")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title(f"StudentLife {target}: Model Evaluation")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_type_eval(type_metrics: pd.DataFrame, out_path: Path, target: str) -> None:
    pivot = (
        type_metrics.groupby(["split", "model", "tendency_type"], as_index=False)
        .agg(mae=("mae", "mean"))
        .sort_values(["split", "model", "tendency_type"])
    )
    rows = (
        pivot["split"] + " | " + pivot["model"] + " | type " + pivot["tendency_type"].astype(str)
    )
    wide = (
        pd.DataFrame({"row": rows, "mae": pivot["mae"]})
        .set_index("row")
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    vals = wide["mae"].to_numpy()[:, None]
    im = ax.imshow(vals, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(np.arange(len(wide)))
    ax.set_yticklabels(wide.index)
    ax.set_xticks([0])
    ax.set_xticklabels(["MAE"])
    ax.set_title(f"StudentLife {target}: Type-wise Evaluation")
    for i, v in enumerate(wide["mae"].to_numpy()):
        ax.text(0, i, f"{v:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="MAE")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_cluster_profiles(
    type_profiles: pd.DataFrame, out_path: Path, target: str
) -> None:
    core = type_profiles.copy()
    feature_cols = [
        c
        for c in core.columns
        if c.startswith("feature_") and c not in {"feature_count"}
    ]
    if not feature_cols:
        return
    top_cols = core[feature_cols].std().sort_values(ascending=False).head(6).index.tolist()
    show = core[["tendency_type", "n_train_users"] + top_cols].copy()
    arr = show[top_cols].to_numpy(dtype=float)
    mu = arr.mean(axis=0, keepdims=True)
    sd = arr.std(axis=0, keepdims=True)
    sd[sd == 0.0] = 1.0
    z = (arr - mu) / sd

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    im = ax.imshow(z, aspect="auto", cmap="coolwarm", vmin=-2.5, vmax=2.5)
    y_labels = [
        f"type {int(t)} (users={int(n)})"
        for t, n in zip(show["tendency_type"], show["n_train_users"])
    ]
    x_labels = [c.replace("feature_", "") for c in top_cols]
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=20, ha="right")
    ax.set_title(f"StudentLife {target}: Cluster Profile (z-score)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="z-score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_pred_by_type(pred: pd.DataFrame, out_path: Path, target: str) -> None:
    if "tendency_type" not in pred.columns:
        return
    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    for t, grp in pred.groupby("tendency_type"):
        ax.scatter(
            grp["label_value"].to_numpy(),
            grp["pred"].to_numpy(),
            alpha=0.55,
            s=18,
            label=f"type {int(t)} (n={len(grp)})",
        )
    vmin = float(np.nanmin([pred["label_value"].min(), pred["pred"].min()]))
    vmax = float(np.nanmax([pred["label_value"].max(), pred["pred"].max()]))
    ax.plot([vmin, vmax], [vmin, vmax], linestyle="--", linewidth=1, color="black")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"StudentLife {target}: Prediction by Type")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
