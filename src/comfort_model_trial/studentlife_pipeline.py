"""StudentLife time-series subjective-state modeling pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import logging
import re
import warnings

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
        data_root: Root directory containing extracted StudentLife files.
        output_dir: Output directory.
        target: Subjective target name (`stress` or `mood`).
        target_transform: Label transform (`raw` or `ma3`).
        window_days: Rolling window size in days.
        min_days_per_window: Minimum day count needed in a window.
    """

    data_root: Path
    output_dir: Path
    target: str = "stress"
    target_transform: str = "raw"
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
        "resp_time",
    ]
    cols = {c.lower(): c for c in frame.columns}
    for cand in candidates:
        if cand in cols:
            return cols[cand]
    for col in frame.columns:
        col_l = col.lower()
        if "time" in col_l or "date" in col_l:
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
    return target in path.name.lower()


def _find_numeric_value_column(frame: pd.DataFrame, dt_col: str) -> str | None:
    candidate_cols: list[tuple[str, float]] = []
    for col in frame.columns:
        if col == dt_col:
            continue
        if any(k in col.lower() for k in ["location", "lat", "lng", "lon", "null"]):
            continue
        numeric = pd.to_numeric(frame[col], errors="coerce")
        if numeric.notna().mean() > 0.5:
            candidate_cols.append((col, float(numeric.std(skipna=True))))
    if not candidate_cols:
        return None
    candidate_cols.sort(key=lambda x: x[1] if pd.notna(x[1]) else 0.0, reverse=True)
    return candidate_cols[0][0]


def build_daily_label_table(root: Path, target: str) -> pd.DataFrame:
    """Build daily subjective label table from files."""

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
        rows.append(
            tmp.groupby(["user_id", "date"], as_index=False)["label_value"].mean()
        )

    if not rows:
        raise RuntimeError(
            f"No label files found for target={target}. "
            "Check extracted StudentLife files under data/raw/studentlife."
        )

    out = pd.concat(rows, ignore_index=True)
    out = out.groupby(["user_id", "date"], as_index=False)["label_value"].mean()
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values(["user_id", "date"]).reset_index(drop=True)


def apply_target_transform(daily_labels: pd.DataFrame, transform: str) -> pd.DataFrame:
    """Apply target transform (`raw` or `ma3`)."""

    out = daily_labels.copy().sort_values(["user_id", "date"]).reset_index(drop=True)
    if transform == "raw":
        return out
    if transform == "ma3":
        out["label_value"] = (
            out.groupby("user_id")["label_value"]
            .transform(lambda s: s.rolling(3, min_periods=1).mean())
            .astype(float)
        )
        return out
    raise ValueError(f"Unsupported target transform: {transform}")


def build_daily_feature_table(root: Path, target: str) -> pd.DataFrame:
    """Build daily feature table from non-label CSV files."""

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

    Features are computed from history up to day t-1 (leakage-safe).
    Target is day t label_value.
    """

    feature_cols = [c for c in daily_features.columns if c.startswith("feature_")]
    merged = daily_labels.merge(daily_features, on=["user_id", "date"], how="left")
    merged[feature_cols] = merged[feature_cols].fillna(0.0)
    merged = merged.sort_values(["user_id", "date"]).reset_index(drop=True)

    rows: list[dict[str, float | str | pd.Timestamp]] = []
    for user_id, group in merged.groupby("user_id"):
        group = group.sort_values("date").reset_index(drop=True)
        for i in range(len(group)):
            end_date = group.loc[i, "date"]
            start_date = end_date - pd.Timedelta(days=window_days - 1)
            hist = group[(group["date"] >= start_date) & (group["date"] < end_date)]
            if len(hist) < min_days_per_window:
                continue

            row: dict[str, float | str | pd.Timestamp] = {
                "user_id": user_id,
                "window_end": end_date,
                "days_in_window": float(len(hist)),
                "label_value": float(group.loc[i, "label_value"]),
                "day_of_week": float(end_date.dayofweek),
                "is_weekend": float(end_date.dayofweek >= 5),
                "label_prev_mean": float(hist["label_value"].mean()),
                "label_prev_std": float(hist["label_value"].std(ddof=0)),
                "label_prev_last": float(hist["label_value"].iloc[-1]),
                "label_prev_ma3": float(hist["label_value"].tail(3).mean()),
                "label_prev_ma7": float(hist["label_value"].tail(7).mean()),
            }
            if len(hist) >= 2:
                x_idx = np.arange(len(hist), dtype=float)
                row["label_prev_trend"] = float(
                    np.polyfit(x_idx, hist["label_value"].to_numpy(), deg=1)[0]
                )
            else:
                row["label_prev_trend"] = 0.0

            for col in feature_cols:
                series = hist[col].to_numpy(dtype=float)
                row[f"{col}_mean"] = float(np.nanmean(series))
                row[f"{col}_std"] = float(np.nanstd(series))
                row[f"{col}_last"] = float(series[-1])
                row[f"{col}_ma3"] = float(np.nanmean(series[-3:]))
                row[f"{col}_ma7"] = float(np.nanmean(series[-7:]))
                if len(series) >= 2:
                    x_idx = np.arange(len(series), dtype=float)
                    row[f"{col}_trend"] = float(np.polyfit(x_idx, series, deg=1)[0])
                else:
                    row[f"{col}_trend"] = 0.0

            rows.append(row)

    if not rows:
        raise RuntimeError(
            "No valid windows were created. Adjust window/min_days settings."
        )

    out = pd.DataFrame(rows).fillna(0.0)
    return out.sort_values(["user_id", "window_end"]).reset_index(drop=True)


def _feature_columns(window_table: pd.DataFrame) -> list[str]:
    cols: list[str] = []
    for col in window_table.columns:
        if col in ["label_value", "user_id", "window_end"]:
            continue
        if (
            col.startswith("label_prev_")
            or col.startswith("feature_")
            or col in ["days_in_window", "day_of_week", "is_weekend"]
        ):
            cols.append(col)
    return cols


def _safe_std(series: pd.Series) -> pd.Series:
    out = series.astype(float).copy()
    out = out.replace(0.0, np.nan)
    out = out.fillna(1.0)
    return out


def _userwise_standardize_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardize features by user using train-only stats with global fallback."""

    global_mean = train[feature_cols].mean().astype(float)
    global_std = _safe_std(train[feature_cols].std(ddof=0))

    per_user_mean = (
        train.groupby("user_id", as_index=False)[feature_cols]
        .mean()
        .rename(columns={c: f"{c}__u_mean" for c in feature_cols})
    )
    per_user_std = (
        train.groupby("user_id", as_index=False)[feature_cols]
        .std(ddof=0)
        .rename(columns={c: f"{c}__u_std" for c in feature_cols})
    )
    user_stats = per_user_mean.merge(per_user_std, on="user_id", how="inner")

    def _apply(df: pd.DataFrame) -> pd.DataFrame:
        z = df[["user_id"] + feature_cols].merge(user_stats, on="user_id", how="left")
        out_cols: dict[str, pd.Series] = {}
        for col in feature_cols:
            col_mean = z[f"{col}__u_mean"].fillna(global_mean[col])
            col_std = _safe_std(z[f"{col}__u_std"]).fillna(global_std[col])
            out_cols[col] = (z[col].astype(float) - col_mean) / col_std
        out = pd.DataFrame(out_cols, index=df.index)
        return out.fillna(0.0)

    return _apply(train), _apply(test)


def _userwise_standardize_target(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[np.ndarray, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Standardize target by user using train-only stats with global fallback."""

    user_mean = train.groupby("user_id")["label_value"].mean()
    user_std = _safe_std(train.groupby("user_id")["label_value"].std(ddof=0))
    global_mean = float(train["label_value"].mean())
    global_std = float(train["label_value"].std(ddof=0))
    if not np.isfinite(global_std) or global_std == 0.0:
        global_std = 1.0

    train_mu = train["user_id"].map(user_mean).fillna(global_mean)
    train_sd = train["user_id"].map(user_std).fillna(global_std)
    test_mu = test["user_id"].map(user_mean).fillna(global_mean)
    test_sd = test["user_id"].map(user_std).fillna(global_std)

    y_train = train["label_value"].to_numpy(dtype=float)
    y_train_z = (y_train - train_mu.to_numpy(dtype=float)) / train_sd.to_numpy(
        dtype=float
    )
    return y_train_z, train_mu, train_sd, test_mu, test_sd


def _fit_prediction_dict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, np.ndarray]:
    """Train model family and return prediction arrays in original label scale."""

    train_means = train[feature_cols].mean()
    x_train = train[feature_cols].fillna(train_means)
    x_test = test[feature_cols].fillna(train_means)
    y_train = train["label_value"].to_numpy(dtype=float)

    preds: dict[str, np.ndarray] = {}
    preds["baseline_prev_label"] = (
        test["label_prev_last"].fillna(train["label_value"].mean()).to_numpy()
    )

    ridge = make_pipeline(
        StandardScaler(with_mean=True, with_std=True), Ridge(alpha=1.0)
    )
    ridge.fit(x_train.to_numpy(), y_train)
    preds["ridge"] = ridge.predict(x_test.to_numpy())

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="`sklearn.utils.parallel.delayed` should be used",
            category=UserWarning,
        )
        rf.fit(x_train, y_train)
        preds["random_forest"] = rf.predict(x_test)

    x_train_user_z, x_test_user_z = _userwise_standardize_features(
        train=train, test=test, feature_cols=feature_cols
    )
    y_train_user_z, _, _, test_mu, test_sd = _userwise_standardize_target(
        train=train, test=test
    )
    ridge_user = Ridge(alpha=1.0)
    ridge_user.fit(x_train_user_z.to_numpy(), y_train_user_z)
    pred_user_z = ridge_user.predict(x_test_user_z.to_numpy())
    preds["ridge_user_std"] = (
        pred_user_z * test_sd.to_numpy(dtype=float) + test_mu.to_numpy(dtype=float)
    )

    y_train_res = y_train - train["label_prev_last"].to_numpy(dtype=float)
    ridge_res = make_pipeline(
        StandardScaler(with_mean=True, with_std=True), Ridge(alpha=1.0)
    )
    ridge_res.fit(x_train.to_numpy(), y_train_res)
    pred_res = ridge_res.predict(x_test.to_numpy())
    preds["ridge_residual"] = pred_res + test["label_prev_last"].to_numpy(dtype=float)

    return preds


def fit_models_time_split(
    window_table: pd.DataFrame,
) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Fit multiple models on temporal split and pick best MAE."""

    feature_cols = _feature_columns(window_table)
    frame = window_table.copy().sort_values("window_end").reset_index(drop=True)
    split_idx = int(len(frame) * 0.8)
    if split_idx < 10:
        raise RuntimeError("Not enough windows for train/test split.")

    train = frame.iloc[:split_idx].copy()
    test = frame.iloc[split_idx:].copy()

    y_train = train["label_value"].to_numpy(dtype=float)
    y_test = test["label_value"].to_numpy()
    preds = _fit_prediction_dict(train=train, test=test, feature_cols=feature_cols)

    min_y = float(np.nanmin(y_train))
    max_y = float(np.nanmax(y_train))
    for name, arr in preds.items():
        test[f"pred_{name}"] = np.clip(arr, min_y, max_y)

    metrics_rows: list[dict[str, float | str]] = []
    for name in preds:
        y_pred = test[f"pred_{name}"].to_numpy()
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))
        prev = test["label_prev_last"].to_numpy()
        valid_dir = np.isfinite(prev)
        if valid_dir.any():
            dir_true = np.sign(y_test[valid_dir] - prev[valid_dir])
            dir_pred = np.sign(y_pred[valid_dir] - prev[valid_dir])
            direction_acc = float((dir_true == dir_pred).mean())
        else:
            direction_acc = float("nan")
        metrics_rows.append(
            {
                "model": name,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "direction_acc": direction_acc,
            }
        )

    metrics = pd.DataFrame(metrics_rows).sort_values("mae").reset_index(drop=True)
    best_model = str(metrics.iloc[0]["model"])
    test["pred"] = test[f"pred_{best_model}"]
    test["abs_err"] = (test["label_value"] - test["pred"]).abs()
    return best_model, test, metrics


def evaluate_leave_one_user_out(window_table: pd.DataFrame) -> pd.DataFrame:
    """Evaluate model family with leave-one-user-out protocol.

    Args:
        window_table: Window-level dataset.

    Returns:
        pd.DataFrame: Per-user and model metrics.
    """

    feature_cols = _feature_columns(window_table)
    rows: list[dict[str, float | str]] = []

    for test_user in sorted(window_table["user_id"].unique()):
        train = window_table[window_table["user_id"] != test_user].copy()
        test = window_table[window_table["user_id"] == test_user].copy()
        if len(train) < 30 or len(test) < 5:
            continue
        y_train = train["label_value"].to_numpy(dtype=float)
        y_test = test["label_value"].to_numpy()
        preds = _fit_prediction_dict(train=train, test=test, feature_cols=feature_cols)

        min_y = float(np.nanmin(y_train))
        max_y = float(np.nanmax(y_train))
        prev = test["label_prev_last"].to_numpy()
        valid_dir = np.isfinite(prev)
        for model_name, arr in preds.items():
            y_pred = np.clip(arr, min_y, max_y)
            mae = float(mean_absolute_error(y_test, y_pred))
            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            r2 = float(r2_score(y_test, y_pred))
            if valid_dir.any():
                dir_true = np.sign(y_test[valid_dir] - prev[valid_dir])
                dir_pred = np.sign(y_pred[valid_dir] - prev[valid_dir])
                direction_acc = float((dir_true == dir_pred).mean())
            else:
                direction_acc = float("nan")
            rows.append(
                {
                    "test_user": test_user,
                    "model": model_name,
                    "n_test": float(len(test)),
                    "mae": mae,
                    "rmse": rmse,
                    "r2": r2,
                    "direction_acc": direction_acc,
                }
            )

    if not rows:
        raise RuntimeError("LOUO evaluation produced no valid folds.")
    return pd.DataFrame(rows)


def run_pipeline(config: StudentLifeConfig) -> dict[str, Path]:
    """Run full StudentLife windowed modeling pipeline."""

    config.output_dir.mkdir(parents=True, exist_ok=True)

    daily_labels = build_daily_label_table(config.data_root, target=config.target)
    daily_labels = apply_target_transform(
        daily_labels, transform=config.target_transform
    )
    daily_features = build_daily_feature_table(config.data_root, target=config.target)
    window_table = build_window_table(
        daily_labels=daily_labels,
        daily_features=daily_features,
        window_days=config.window_days,
        min_days_per_window=config.min_days_per_window,
    )
    best_model, pred, metrics = fit_models_time_split(window_table)
    louo = evaluate_leave_one_user_out(window_table)

    suffix = f"{config.target}_{config.target_transform}"
    label_path = config.output_dir / f"studentlife_daily_label_{suffix}.csv"
    feature_path = config.output_dir / f"studentlife_daily_features_{config.target}.csv"
    window_path = config.output_dir / f"studentlife_window_table_{suffix}.csv"
    pred_path = config.output_dir / f"studentlife_predictions_{suffix}.csv"
    model_path = config.output_dir / f"studentlife_model_summary_{suffix}.txt"
    metrics_path = config.output_dir / f"studentlife_model_metrics_{suffix}.csv"
    louo_path = config.output_dir / f"studentlife_model_metrics_louo_{suffix}.csv"

    daily_labels.to_csv(label_path, index=False)
    daily_features.to_csv(feature_path, index=False)
    window_table.to_csv(window_path, index=False)
    pred.to_csv(pred_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    louo.to_csv(louo_path, index=False)

    louo_summary = (
        louo.groupby("model", as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            rmse_mean=("rmse", "mean"),
            r2_mean=("r2", "mean"),
            direction_acc_mean=("direction_acc", "mean"),
        )
        .sort_values("mae_mean")
    )

    summary = (
        "StudentLife model comparison\n"
        f"target={config.target}\n"
        f"target_transform={config.target_transform}\n"
        f"window_days={config.window_days}\n"
        f"min_days_per_window={config.min_days_per_window}\n"
        f"n_windows={len(window_table)}\n"
        f"n_test={len(pred)}\n"
        f"best_model={best_model}\n"
        f"best_mae={float(metrics.iloc[0]['mae']):.4f}\n"
        f"best_rmse={float(metrics.iloc[0]['rmse']):.4f}\n"
        f"best_r2={float(metrics.iloc[0]['r2']):.4f}\n"
        f"best_direction_acc={float(metrics.iloc[0]['direction_acc']):.4f}\n"
        "\n[LOUO mean metrics]\n"
        + louo_summary.to_string(index=False)
        + "\n"
    )
    model_path.write_text(summary)

    LOGGER.info(
        "studentlife_done target=%s transform=%s users=%s windows=%s best_model=%s test_mae=%.4f",
        config.target,
        config.target_transform,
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
        "metrics_louo": louo_path,
    }
