"""BRFSS + NOAA + EPA integration pipeline with mixed-effects modeling."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import logging
import zipfile

import numpy as np
import pandas as pd
import requests
import statsmodels.formula.api as smf

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class BrfssEnvPaths:
    """Input and output paths for the BRFSS environment pipeline.

    Args:
        brfss_xpt: BRFSS annual XPT file path.
        epa_pm25_csv: EPA PM2.5 daily CSV path.
        noaa_state_monthly_csv: NOAA state-month temperature CSV path.
        output_dir: Directory for output artifacts.
    """

    brfss_xpt: Path
    epa_pm25_csv: Path
    noaa_state_monthly_csv: Path
    output_dir: Path


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for running BRFSS environment modeling.

    Args:
        year: BRFSS / EPA target year.
        max_panel_rows: Optional row cap for panel modeling (None = all rows).
    """

    year: int = 2024
    max_panel_rows: int | None = None


def build_paths(project_root: Path, year: int) -> BrfssEnvPaths:
    """Construct default file paths for a given year.

    Args:
        project_root: Project root directory.
        year: Data year.

    Returns:
        BrfssEnvPaths: Concrete path bundle.
    """

    return BrfssEnvPaths(
        brfss_xpt=project_root / "data" / "raw" / "brfss" / f"LLCP{year}.XPT",
        epa_pm25_csv=project_root / "data" / "raw" / "epa" / f"daily_88101_{year}.csv",
        noaa_state_monthly_csv=project_root
        / "data"
        / "raw"
        / "noaa"
        / f"state_tavg_monthly_{year}.csv",
        output_dir=project_root / "data" / "external" / "brfss_env",
    )


def _decode_object_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Decode byte-like object columns to UTF-8 strings when possible.

    Args:
        frame: Source DataFrame.

    Returns:
        pd.DataFrame: Decoded DataFrame copy.
    """

    out = frame.copy()
    for col in out.columns:
        if out[col].dtype != "object":
            continue
        out[col] = out[col].map(
            lambda v: v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
        )
    return out


def _download_zip_member(url: str, member_suffix: str, out_path: Path) -> Path:
    """Download a ZIP archive and extract one member by suffix.

    Args:
        url: ZIP URL.
        member_suffix: Member suffix to match (case-insensitive).
        out_path: Destination file path.

    Returns:
        Path: Saved file path.
    """

    response = requests.get(url, timeout=120)
    response.raise_for_status()
    with zipfile.ZipFile(BytesIO(response.content)) as zf:
        members = zf.namelist()
        candidates = [
            m for m in members if m.rstrip().lower().endswith(member_suffix.lower())
        ]
        if not candidates:
            raise FileNotFoundError(f"Member *{member_suffix} not found in {url}")
        member = candidates[0]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member) as src, out_path.open("wb") as dst:
            dst.write(src.read())
    return out_path


def ensure_brfss_xpt(year: int, brfss_xpt_path: Path) -> Path:
    """Ensure BRFSS XPT exists by downloading if missing.

    Args:
        year: Target year.
        brfss_xpt_path: Destination XPT path.

    Returns:
        Path: Existing or downloaded XPT path.
    """

    if brfss_xpt_path.exists():
        return brfss_xpt_path
    url = f"https://www.cdc.gov/brfss/annual_data/{year}/files/LLCP{year}XPT.zip"
    LOGGER.info("Downloading BRFSS: %s", url)
    return _download_zip_member(url, ".xpt", brfss_xpt_path)


def ensure_epa_pm25_csv(year: int, epa_csv_path: Path) -> Path:
    """Ensure EPA PM2.5 daily CSV exists by downloading if missing.

    Args:
        year: Target year.
        epa_csv_path: Destination CSV path.

    Returns:
        Path: Existing or downloaded CSV path.
    """

    if epa_csv_path.exists():
        return epa_csv_path
    url = f"https://aqs.epa.gov/aqsweb/airdata/daily_88101_{year}.zip"
    LOGGER.info("Downloading EPA PM2.5: %s", url)
    return _download_zip_member(url, ".csv", epa_csv_path)


def fetch_noaa_state_monthly_tavg(
    state_fips_values: list[int],
    year: int,
    out_csv: Path,
) -> Path:
    """Fetch NOAA monthly average temperature by state for a given year.

    This uses NOAA NCEI Climate-at-a-Glance state time-series endpoint.
    It queries each state once for YYYY01-YYYY12 range and unpivots by month.

    Args:
        state_fips_values: State FIPS codes as integers.
        year: Target year.
        out_csv: Output CSV path.

    Returns:
        Path: Saved CSV path.
    """

    records: list[dict[str, float | int]] = []
    failure_count = 0
    for state_fips in sorted(set(state_fips_values)):
        state_code = f"{int(state_fips):02d}"
        url = (
            "https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/"
            f"statewide/time-series/{state_code}/tavg/{year}01/{year}12.csv"
        )
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            table = pd.read_csv(BytesIO(response.content))
        except Exception as exc:  # pragma: no cover - network variability
            failure_count += 1
            LOGGER.warning("NOAA fetch failed for state=%s: %s", state_code, exc)
            if failure_count >= 5 and not records:
                raise RuntimeError(
                    "NOAA endpoint unavailable in this environment. "
                    "Provide data/raw/noaa/state_tavg_monthly_<year>.csv manually."
                ) from exc
            continue

        if "Date" not in table.columns or "Value" not in table.columns:
            continue

        table = table.copy()
        table["Date"] = table["Date"].astype(str)
        table["year"] = pd.to_numeric(table["Date"].str[:4], errors="coerce")
        table["month"] = pd.to_numeric(table["Date"].str[4:6], errors="coerce")
        table["Value"] = pd.to_numeric(table["Value"], errors="coerce")
        table = table.loc[(table["year"] == year) & table["month"].between(1, 12)]

        for row in table.itertuples(index=False):
            value_f = float(row.Value)
            records.append(
                {
                    "state_fips": int(state_fips),
                    "year": int(year),
                    "month": int(row.month),
                    "temp_mean_f": value_f,
                    "temp_mean_c": (value_f - 32.0) * (5.0 / 9.0),
                }
            )

    if not records:
        raise RuntimeError("NOAA fetch produced no rows. Provide CSV manually.")

    out = pd.DataFrame.from_records(records).drop_duplicates(
        subset=["state_fips", "year", "month"], keep="last"
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv


def load_brfss_raw(brfss_xpt: Path) -> pd.DataFrame:
    """Load BRFSS XPT file.

    Args:
        brfss_xpt: Path to BRFSS annual XPT.

    Returns:
        pd.DataFrame: Raw BRFSS frame.
    """

    if not brfss_xpt.exists():
        raise FileNotFoundError(f"Missing BRFSS XPT: {brfss_xpt}")

    needed_candidates = {
        "_STATE",
        "X_STATE",
        "STATE",
        "GENHLTH",
        "IDATE",
        "IYEAR",
        "IMONTH",
        "_AGE80",
        "X_AGE80",
        "AGE",
        "AGE80",
        "SEX",
        "_SEX",
        "_BMI5",
        "BMI5",
        "X_BMI5",
    }

    chunks: list[pd.DataFrame] = []
    keep_cols: list[str] | None = None
    iterator = pd.read_sas(brfss_xpt, format="xport", chunksize=200_000)
    for chunk in iterator:
        chunk = _decode_object_columns(chunk)
        if keep_cols is None:
            keep_cols = [col for col in chunk.columns if col in needed_candidates]
        subset = chunk[keep_cols].copy()
        chunks.append(subset)
    if not chunks:
        raise RuntimeError(f"No rows found in BRFSS XPT: {brfss_xpt}")
    return pd.concat(chunks, ignore_index=True)


def _pick_first_existing(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    return None


def prepare_brfss_individual(raw: pd.DataFrame) -> pd.DataFrame:
    """Prepare individual-level BRFSS data for panel aggregation.

    Args:
        raw: Raw BRFSS DataFrame.

    Returns:
        pd.DataFrame: Individual-level prepared frame.
    """

    frame = raw.copy()

    state_col = _pick_first_existing(frame, ["_STATE", "X_STATE", "STATE"])
    srh_col = _pick_first_existing(frame, ["GENHLTH"])
    age_col = _pick_first_existing(frame, ["_AGE80", "X_AGE80", "AGE", "AGE80"])
    sex_col = _pick_first_existing(frame, ["SEX", "_SEX"])
    bmi_col = _pick_first_existing(frame, ["_BMI5", "BMI5", "X_BMI5"])

    if state_col is None or srh_col is None:
        raise KeyError("Required BRFSS columns not found (_STATE and GENHLTH).")

    out = pd.DataFrame()
    out["state_fips"] = pd.to_numeric(frame[state_col], errors="coerce").astype("Int64")
    out["srh_code"] = pd.to_numeric(frame[srh_col], errors="coerce")
    out["srh_poor_fair"] = out["srh_code"].isin([4, 5]).astype(float)

    if "IDATE" in frame.columns:
        idate = frame["IDATE"].astype(str).str.replace(r"\.0$", "", regex=True)
        idate = idate.str.zfill(8)
        parsed = pd.to_datetime(idate, format="%m%d%Y", errors="coerce")
        out["year"] = parsed.dt.year
        out["month"] = parsed.dt.month
    else:
        year_col = _pick_first_existing(frame, ["IYEAR", "YEAR"])
        month_col = _pick_first_existing(frame, ["IMONTH", "MONTH"])
        if year_col is None or month_col is None:
            raise KeyError("No valid BRFSS date fields found.")
        out["year"] = pd.to_numeric(frame[year_col], errors="coerce")
        out["month"] = pd.to_numeric(frame[month_col], errors="coerce")

    out["age_years"] = (
        pd.to_numeric(frame[age_col], errors="coerce")
        if age_col is not None
        else np.nan
    )
    if sex_col is not None:
        sex_val = pd.to_numeric(frame[sex_col], errors="coerce")
        out["male"] = (sex_val == 1).astype(float)
    else:
        out["male"] = np.nan

    if bmi_col is not None:
        bmi_raw = pd.to_numeric(frame[bmi_col], errors="coerce")
        if bmi_raw.median(skipna=True) > 100:
            out["bmi"] = bmi_raw / 100.0
        else:
            out["bmi"] = bmi_raw
    else:
        out["bmi"] = np.nan

    keep = out["srh_code"].isin([1, 2, 3, 4, 5])
    out = out.loc[keep].copy()
    out = out.dropna(subset=["state_fips", "year", "month", "srh_poor_fair"])

    out["state_fips"] = out["state_fips"].astype(int)
    out["year"] = out["year"].astype(int)
    out["month"] = out["month"].astype(int)
    return out


def aggregate_state_month(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate BRFSS individual data to state-month panel.

    Args:
        frame: Prepared individual-level BRFSS frame.

    Returns:
        pd.DataFrame: State-month panel with SRH and covariate summaries.
    """

    grouped = frame.groupby(["state_fips", "year", "month"], as_index=False)
    panel = grouped.agg(
        n=("srh_poor_fair", "size"),
        poor_fair_rate=("srh_poor_fair", "mean"),
        age_mean=("age_years", "mean"),
        male_rate=("male", "mean"),
        bmi_mean=("bmi", "mean"),
    )
    return panel


def load_epa_monthly_pm25(path: Path) -> pd.DataFrame:
    """Load EPA PM2.5 daily CSV and aggregate to state-month.

    Args:
        path: EPA daily CSV path.

    Returns:
        pd.DataFrame: state_fips/year/month/pm25_mean table.
    """

    if not path.exists():
        raise FileNotFoundError(f"Missing EPA PM2.5 CSV: {path}")

    raw = pd.read_csv(path)
    state_col = _pick_first_existing(raw, ["State Code", "state_code"])
    date_col = _pick_first_existing(raw, ["Date Local", "date_local"])
    pm_col = _pick_first_existing(raw, ["Arithmetic Mean", "arithmetic_mean"])
    if state_col is None or date_col is None or pm_col is None:
        raise KeyError("EPA CSV missing required columns.")

    frame = pd.DataFrame()
    frame["state_fips"] = pd.to_numeric(raw[state_col], errors="coerce")
    frame["date"] = pd.to_datetime(raw[date_col], errors="coerce")
    frame["pm25"] = pd.to_numeric(raw[pm_col], errors="coerce")
    frame = frame.dropna(subset=["state_fips", "date", "pm25"])
    frame["state_fips"] = frame["state_fips"].astype(int)
    frame["year"] = frame["date"].dt.year
    frame["month"] = frame["date"].dt.month

    monthly = (
        frame.groupby(["state_fips", "year", "month"], as_index=False)
        .agg(pm25_mean=("pm25", "mean"))
        .reset_index(drop=True)
    )
    return monthly


def load_noaa_state_monthly(path: Path) -> pd.DataFrame:
    """Load NOAA state-month temperature CSV.

    Expected columns: state_fips, year, month, temp_mean_c (or temp_mean_f).

    Args:
        path: NOAA CSV path.

    Returns:
        pd.DataFrame: Normalized temperature table.
    """

    if not path.exists():
        raise FileNotFoundError(f"Missing NOAA CSV: {path}")

    frame = pd.read_csv(path)
    required = {"state_fips", "year", "month"}
    if not required.issubset(set(frame.columns)):
        raise KeyError("NOAA CSV must contain state_fips, year, month columns.")

    if "temp_mean_c" not in frame.columns:
        if "temp_mean_f" in frame.columns:
            frame["temp_mean_c"] = (frame["temp_mean_f"] - 32.0) * (5.0 / 9.0)
        elif "Value" in frame.columns:
            frame["temp_mean_f"] = pd.to_numeric(frame["Value"], errors="coerce")
            frame["temp_mean_c"] = (frame["temp_mean_f"] - 32.0) * (5.0 / 9.0)
        else:
            raise KeyError("NOAA CSV must include temp_mean_c or temp_mean_f.")

    out = frame[["state_fips", "year", "month", "temp_mean_c"]].copy()
    out["state_fips"] = pd.to_numeric(out["state_fips"], errors="coerce").astype(int)
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype(int)
    out["month"] = pd.to_numeric(out["month"], errors="coerce").astype(int)
    out["temp_mean_c"] = pd.to_numeric(out["temp_mean_c"], errors="coerce")
    return out.dropna()


def build_state_month_panel(
    brfss_individual: pd.DataFrame,
    noaa_monthly: pd.DataFrame | None,
    epa_monthly: pd.DataFrame,
) -> pd.DataFrame:
    """Build joined state-month panel for modeling.

    Args:
        brfss_individual: Prepared BRFSS individual table.
        noaa_monthly: NOAA state-month temperature table or None.
        epa_monthly: EPA state-month PM2.5 table.

    Returns:
        pd.DataFrame: Joined panel.
    """

    panel = aggregate_state_month(brfss_individual)
    if noaa_monthly is not None:
        panel = panel.merge(
            noaa_monthly, on=["state_fips", "year", "month"], how="left"
        )
    else:
        panel["temp_mean_c"] = np.nan
    panel = panel.merge(epa_monthly, on=["state_fips", "year", "month"], how="left")
    required = ["poor_fair_rate", "age_mean", "male_rate", "bmi_mean", "pm25_mean"]
    if noaa_monthly is not None:
        required.append("temp_mean_c")
    panel = panel.dropna(subset=required).reset_index(drop=True)
    return panel


def fit_mixed_effects(panel: pd.DataFrame):
    """Fit mixed-effects model with state random intercept.

    Args:
        panel: State-month panel.

    Returns:
        MixedLMResults: Fitted model result.
    """

    has_temp = panel["temp_mean_c"].notna().any()
    formula = (
        "poor_fair_rate ~ temp_mean_c + pm25_mean + age_mean + male_rate + bmi_mean"
        if has_temp
        else "poor_fair_rate ~ pm25_mean + age_mean + male_rate + bmi_mean"
    )
    model = smf.mixedlm(formula, data=panel, groups=panel["state_fips"])
    return model.fit(reml=False, method="lbfgs")


def fit_fixed_effect_logit(brfss_individual: pd.DataFrame, panel: pd.DataFrame):
    """Fit individual-level logit using merged state-month exposures.

    Args:
        brfss_individual: Individual BRFSS data.
        panel: State-month panel with exposures.

    Returns:
        BinaryResultsWrapper: Fitted logistic model.
    """

    exposure = panel[
        ["state_fips", "year", "month", "temp_mean_c", "pm25_mean"]
    ].drop_duplicates()
    merged = brfss_individual.merge(
        exposure, on=["state_fips", "year", "month"], how="inner"
    )
    has_temp = merged["temp_mean_c"].notna().any()
    required = ["srh_poor_fair", "age_years", "male", "bmi", "pm25_mean"]
    if has_temp:
        required.append("temp_mean_c")
    merged = merged.dropna(subset=required)
    if merged.empty:
        raise RuntimeError("No rows available for logistic model after merges.")
    formula = (
        "srh_poor_fair ~ temp_mean_c + pm25_mean + age_years + male + bmi"
        if has_temp
        else "srh_poor_fair ~ pm25_mean + age_years + male + bmi"
    )
    return smf.logit(formula=formula, data=merged).fit(disp=False)


def run_pipeline(
    project_root: Path,
    config: PipelineConfig,
    allow_download: bool = True,
) -> dict[str, Path]:
    """Run full BRFSS + NOAA + EPA pipeline.

    Args:
        project_root: Project root directory.
        config: Pipeline configuration.
        allow_download: If true, missing inputs are downloaded/fetched.

    Returns:
        dict[str, Path]: Output artifact paths.
    """

    paths = build_paths(project_root=project_root, year=config.year)
    paths.output_dir.mkdir(parents=True, exist_ok=True)

    if allow_download:
        ensure_brfss_xpt(config.year, paths.brfss_xpt)
        ensure_epa_pm25_csv(config.year, paths.epa_pm25_csv)

    brfss_raw = load_brfss_raw(paths.brfss_xpt)
    brfss_individual = prepare_brfss_individual(brfss_raw)

    noaa_monthly: pd.DataFrame | None = None
    if paths.noaa_state_monthly_csv.exists():
        noaa_monthly = load_noaa_state_monthly(paths.noaa_state_monthly_csv)
    elif allow_download:
        try:
            fetch_noaa_state_monthly_tavg(
                state_fips_values=brfss_individual["state_fips"].unique().tolist(),
                year=config.year,
                out_csv=paths.noaa_state_monthly_csv,
            )
            noaa_monthly = load_noaa_state_monthly(paths.noaa_state_monthly_csv)
        except Exception as exc:
            LOGGER.warning(
                "NOAA fetch unavailable, continue without temp_mean_c: %s", exc
            )
    else:
        LOGGER.warning(
            "NOAA file not provided (%s), continue without temp_mean_c.",
            paths.noaa_state_monthly_csv,
        )

    epa_monthly = load_epa_monthly_pm25(paths.epa_pm25_csv)
    panel = build_state_month_panel(brfss_individual, noaa_monthly, epa_monthly)

    if config.max_panel_rows is not None and len(panel) > config.max_panel_rows:
        panel = panel.sample(config.max_panel_rows, random_state=42).reset_index(
            drop=True
        )

    mixed_result = fit_mixed_effects(panel)
    logit_result = fit_fixed_effect_logit(
        brfss_individual=brfss_individual, panel=panel
    )

    panel_path = paths.output_dir / f"state_month_panel_{config.year}.csv"
    mixed_summary_path = paths.output_dir / f"mixedlm_summary_{config.year}.txt"
    logit_summary_path = paths.output_dir / f"logit_summary_{config.year}.txt"
    mixed_coef_path = paths.output_dir / f"mixedlm_coef_{config.year}.csv"
    logit_coef_path = paths.output_dir / f"logit_coef_{config.year}.csv"

    panel.to_csv(panel_path, index=False)
    mixed_summary_path.write_text(mixed_result.summary().as_text())
    logit_summary_path.write_text(logit_result.summary2().as_text())

    mixed_coef = pd.DataFrame({"coef": mixed_result.params})
    mixed_coef.to_csv(mixed_coef_path, index=True)

    logit_coef = pd.DataFrame(
        {
            "coef": logit_result.params,
            "odds_ratio": np.exp(logit_result.params),
            "p_value": logit_result.pvalues,
        }
    )
    logit_coef.to_csv(logit_coef_path, index=True)

    LOGGER.info(
        "pipeline_done year=%s brfss_rows=%s panel_rows=%s",
        config.year,
        len(brfss_individual),
        len(panel),
    )
    return {
        "panel_csv": panel_path,
        "mixed_summary": mixed_summary_path,
        "logit_summary": logit_summary_path,
        "mixed_coef": mixed_coef_path,
        "logit_coef": logit_coef_path,
    }
