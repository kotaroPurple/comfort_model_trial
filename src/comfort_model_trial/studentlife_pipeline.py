"""StudentLife time-series subjective-state modeling pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging
import re
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)

USER_PATTERN = re.compile(r"(u\d{2})", flags=re.IGNORECASE)


@dataclass(frozen=True)
class StudentLifeConfig:
    """Configuration for StudentLife modeling.

    Args:
        data_root: Root directory containing extracted StudentLife CSVs.
        output_dir: Output directory.
        target: Subjective target name (`stress` or `mood`).
        window_days: Rolling window size in days (e.g., 14 or 21).
        min_days_per_window: Minimum day count needed in a window.
    """

    data_root: Path
    output_dir: Path
    target: str = "stress"
    window_days: int = 14
    min_days_per_window: int = 7


def _infer_user_from_path(path: Path) -> str | None:
    match = USER_PATTERN.search(path.as_posix())
    if not match:
        return None
    return match.group(1).lower()


def _guess_datetime_column(frame: pd.DataFrame) -> str | None:
    candidates = [
        "timestamp",
        "time",
        "datetime",
        "date",
        "created_time",
        "start",
        "end",
        "localtime",
    ]
    cols = {c.lower(): c for c in frame.columns}
    for cand in candidates:
        if cand in cols:
            return cols[cand]
    for col in frame.columns:
        if "time" in col.lower() or "date" in col.lower():
            return col
    return None


def _to_datetime(series: pd.Series) -> pd.Series:
    as_num = pd.to_numeric(series, errors="coerce")
    if as_num.notna().mean() > 0.8:
        median = as_num.dropna().median()
        if median > 1e12:
            return pd.to_datetime(as_num, unit="ms", errors="coerce")
        if median > 1e9:
            return pd.to_datetime(as_num, unit="s", errors="coerce")
    return pd.to_datetime(series, errors="coerce", format="mixed")


def _find_data_files(root: Path) -> list[Path]:
    csv_files = list(root.rglob("*.csv"))
    json_files = list(root.rglob("*.json"))
    return sorted(csv_files + json_files)


def _load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text())
        if isinstance(obj, list):
            return pd.DataFrame(obj)
        if isinstance(obj, dict):
            return pd.DataFrame([obj])
    raise ValueError(f"Unsupported file format: {path}")


def _is_label_file(path: Path, target: str) -> bool:
    name = path.name.lower()
    return target in name


def _find_numeric_value_column(frame: pd.DataFrame, dt_col: str) -> str | None:
    candidate_cols = []
    for col in frame.columns:
        if col == dt_col:
            continue
        if any(k in col.lower() for k in ["location", "lat", "lng", "lon", "null"]):
            continue
        numeric = pd.to_numeric(frame[col], errors="coerce")
        if numeric.notna().mean() > 0.5:
            candidate_cols.append((col, numeric.std(skipna=True)))
    if not candidate_cols:
        return None
    candidate_cols.sort(key=lambda x: x[1] if pd.notna(x[1]) else 0, reverse=True)
    return candidate_cols[0][0]


def build_daily_label_table(root: Path, target: str) -> pd.DataFrame:
    """Build daily subjective label table from CSV files.

    Args:
        root: StudentLife extracted root.
        target: Target keyword (`stress` or `mood`).

    Returns:
        pd.DataFrame: Columns: user_id, date, label_value.
    """

    rows: list[pd.DataFrame] = []
    for path in _find_data_files(root):
        if not _is_label_file(path, target=target):
            continue
        user_id = _infer_user_from_path(path)
        if user_id is None:
            continue
        try:
            frame = _load_table(path)
        except Exception:
            continue
        if frame.empty:
            continue
        dt_col = _guess_datetime_column(frame)
        if dt_col is None:
            continue
        val_col = _find_numeric_value_column(frame, dt_col=dt_col)
        if val_col is None:
            continue
        dt = _to_datetime(frame[dt_col])
        values = pd.to_numeric(frame[val_col], errors="coerce")
        tmp = pd.DataFrame(
            {"user_id": user_id, "date": dt.dt.date, "label_value": values}
        )
        tmp = tmp.dropna(subset=["date", "label_value"])
        if tmp.empty:
            continue
        daily = tmp.groupby(["user_id", "date"], as_index=False)["label_value"].mean()
        rows.append(daily)

    if not rows:
        raise RuntimeError(
            f"No label files found for target={target}. "
            "Check extracted StudentLife files under data/raw/studentlife."
        )
    out = pd.concat(rows, ignore_index=True)
    out = out.groupby(["user_id", "date"], as_index=False)["label_value"].mean()
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values(["user_id", "date"]).reset_index(drop=True)


def build_daily_feature_table(root: Path, target: str) -> pd.DataFrame:
    """Build daily feature table from non-label CSV files.

    Args:
        root: StudentLife extracted root.
        target: Target keyword used to skip label files.

    Returns:
        pd.DataFrame: Columns include user_id/date and feature_* columns.
    """

    pieces: list[pd.DataFrame] = []
    for path in _find_data_files(root):
        if path.suffix.lower() != ".csv":
            continue
        if _is_label_file(path, target=target):
            continue
        user_id = _infer_user_from_path(path)
        if user_id is None:
            continue
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        if frame.empty:
            continue

        dt_col = _guess_datetime_column(frame)
        if dt_col is None:
            continue
        dt = _to_datetime(frame[dt_col])
        tmp = pd.DataFrame({"user_id": user_id, "date": dt.dt.date}).dropna()
        if tmp.empty:
            continue

        feature_name = f"feature_{path.stem.lower()}"
        daily = tmp.groupby(["user_id", "date"], as_index=False).size()
        daily = daily.rename(columns={"size": feature_name})
        pieces.append(daily)

    if not pieces:
        raise RuntimeError(
            "No sensor-like feature files were parsed from StudentLife CSVs."
        )

    merged = pieces[0]
    for piece in pieces[1:]:
        merged = merged.merge(piece, on=["user_id", "date"], how="outer")
    merged = merged.fillna(0.0)
    merged["date"] = pd.to_datetime(merged["date"])
    return merged.sort_values(["user_id", "date"]).reset_index(drop=True)


def build_window_table(
    daily_labels: pd.DataFrame,
    daily_features: pd.DataFrame,
    window_days: int,
    min_days_per_window: int,
) -> pd.DataFrame:
    """Construct per-user rolling windows with aggregated features.

    Args:
        daily_labels: user/date/label_value table.
        daily_features: user/date/feature_* table.
        window_days: Window width in days.
        min_days_per_window: Minimum observed days in window.

    Returns:
        pd.DataFrame: Window-level modeling table.
    """

    feature_cols = [c for c in daily_features.columns if c.startswith("feature_")]
    merged = daily_labels.merge(daily_features, on=["user_id", "date"], how="left")
    merged[feature_cols] = merged[feature_cols].fillna(0.0)
    merged = merged.sort_values(["user_id", "date"]).reset_index(drop=True)

    window_rows: list[dict[str, float | str | pd.Timestamp]] = []
    for user_id, group in merged.groupby("user_id"):
        group = group.sort_values("date").reset_index(drop=True)
        for i in range(len(group)):
            end_date = group.loc[i, "date"]
            start_date = end_date - pd.Timedelta(days=window_days - 1)
            win = group[(group["date"] >= start_date) & (group["date"] <= end_date)]
            if len(win) < min_days_per_window:
                continue
            prev = win[win["date"] < end_date]
            row: dict[str, float | str | pd.Timestamp] = {
                "user_id": user_id,
                "window_end": end_date,
                "days_in_window": float(len(win)),
                "label_value": float(group.loc[i, "label_value"]),
                "day_of_week": float(end_date.dayofweek),
                "is_weekend": float(end_date.dayofweek >= 5),
            }
            if not prev.empty:
                row["label_prev_mean"] = float(prev["label_value"].mean())
                row["label_prev_std"] = float(prev["label_value"].std(ddof=0))
                row["label_prev_last"] = float(prev["label_value"].iloc[-1])
            else:
                row["label_prev_mean"] = np.nan
                row["label_prev_std"] = np.nan
                row["label_prev_last"] = np.nan
            for col in feature_cols:
                row[f"{col}_mean"] = float(win[col].mean())
                row[f"{col}_std"] = float(win[col].std(ddof=0))
                row[f"{col}_last"] = float(win[col].iloc[-1])
            window_rows.append(row)

    if not window_rows:
        raise RuntimeError(
            "No valid windows were created. Increase period or lower min_days_per_window."
        )

    out = pd.DataFrame(window_rows).fillna(0.0)
    return out.sort_values(["user_id", "window_end"]).reset_index(drop=True)


def _feature_columns(window_table: pd.DataFrame) -> list[str]:
    cols = []
    for col in window_table.columns:
        if col in ["label_value", "user_id", "window_end"]:
            continue
        if (
            col.startswith("label_prev_")
            or col.startswith("feature_")
            or col
            in [
                "days_in_window",
                "day_of_week",
                "is_weekend",
            ]
        ):
            cols.append(col)
    return cols


def fit_models_time_split(
    window_table: pd.DataFrame,
) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Fit multiple models on temporal split and pick best MAE.

    Args:
        window_table: Window-level feature table.

    Returns:
        tuple:
            - best model name
            - prediction table
            - metrics table
    """
    feature_cols = _feature_columns(window_table)
    frame = window_table.copy()
    frame = frame.sort_values("window_end").reset_index(drop=True)
    split_idx = int(len(frame) * 0.8)
    if split_idx < 10:
        raise RuntimeError("Not enough windows for train/test split.")

    train = frame.iloc[:split_idx].copy()
    test = frame.iloc[split_idx:].copy()

    # Fill lag NaN with per-train means.
    train_means = train[feature_cols].mean()
    x_train_df = train[feature_cols].fillna(train_means)
    x_test_df = test[feature_cols].fillna(train_means)
    y_train = train["label_value"].to_numpy()
    y_test = test["label_value"].to_numpy()

    pred_cols: dict[str, np.ndarray] = {}

    # Baseline: previous observed label in window.
    baseline = test["label_prev_last"].fillna(train["label_value"].mean()).to_numpy()
    pred_cols["baseline_prev_label"] = baseline

    ridge = make_pipeline(
        StandardScaler(with_mean=True, with_std=True), Ridge(alpha=1.0)
    )
    ridge.fit(x_train_df.to_numpy(), y_train)
    pred_cols["ridge"] = ridge.predict(x_test_df.to_numpy())

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(x_train_df, y_train)
    pred_cols["random_forest"] = rf.predict(x_test_df)

    min_y = float(np.nanmin(train["label_value"]))
    max_y = float(np.nanmax(train["label_value"]))
    for key, values in pred_cols.items():
        clipped = np.clip(values, min_y, max_y)
        test[f"pred_{key}"] = clipped

    metrics_rows: list[dict[str, float | str]] = []
    for name in pred_cols:
        y_pred = test[f"pred_{name}"].to_numpy()
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))
        metrics_rows.append({"model": name, "mae": mae, "rmse": rmse, "r2": r2})

    metrics = pd.DataFrame(metrics_rows).sort_values("mae").reset_index(drop=True)
    best_model = str(metrics.iloc[0]["model"])
    test["pred"] = test[f"pred_{best_model}"]
    test["abs_err"] = (test["label_value"] - test["pred"]).abs()
    return best_model, test, metrics


def run_pipeline(config: StudentLifeConfig) -> dict[str, Path]:
    """Run full StudentLife windowed modeling pipeline.

    Args:
        config: StudentLife configuration.

    Returns:
        dict[str, Path]: Saved artifact paths.
    """

    config.output_dir.mkdir(parents=True, exist_ok=True)

    daily_labels = build_daily_label_table(config.data_root, target=config.target)
    daily_features = build_daily_feature_table(config.data_root, target=config.target)
    window_table = build_window_table(
        daily_labels=daily_labels,
        daily_features=daily_features,
        window_days=config.window_days,
        min_days_per_window=config.min_days_per_window,
    )
    best_model, pred, metrics = fit_models_time_split(window_table)

    label_path = config.output_dir / f"studentlife_daily_label_{config.target}.csv"
    feature_path = config.output_dir / f"studentlife_daily_features_{config.target}.csv"
    window_path = config.output_dir / f"studentlife_window_table_{config.target}.csv"
    pred_path = config.output_dir / f"studentlife_predictions_{config.target}.csv"
    model_path = config.output_dir / f"studentlife_model_summary_{config.target}.txt"
    metrics_path = config.output_dir / f"studentlife_model_metrics_{config.target}.csv"

    daily_labels.to_csv(label_path, index=False)
    daily_features.to_csv(feature_path, index=False)
    window_table.to_csv(window_path, index=False)
    pred.to_csv(pred_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    summary = (
        "StudentLife model comparison\n"
        f"target={config.target}\n"
        f"window_days={config.window_days}\n"
        f"min_days_per_window={config.min_days_per_window}\n"
        f"n_windows={len(window_table)}\n"
        f"n_test={len(pred)}\n"
        f"best_model={best_model}\n"
        f"best_mae={float(metrics.iloc[0]['mae']):.4f}\n"
        f"best_rmse={float(metrics.iloc[0]['rmse']):.4f}\n"
        f"best_r2={float(metrics.iloc[0]['r2']):.4f}\n"
    )
    model_path.write_text(summary)

    LOGGER.info(
        "studentlife_done target=%s users=%s windows=%s best_model=%s test_mae=%.4f",
        config.target,
        window_table["user_id"].nunique(),
        len(window_table),
        best_model,
        float(metrics.iloc[0]["mae"]),
    )
    return {
        "daily_label": label_path,
        "daily_feature": feature_path,
        "window_table": window_path,
        "predictions": pred_path,
        "summary": model_path,
        "metrics": metrics_path,
    }
