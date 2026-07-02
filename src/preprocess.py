"""
preprocess.py — Data loading, cleaning, and datetime parsing.

Key responsibilities:
  1. Load train / test CSVs robustly
  2. Parse all datetime columns (UNIXTime, Data, Time, TimeSunRise, TimeSunSet)
  3. Handle missing values (median imputation for numerics)
  4. Clip / flag sensor anomalies (e.g. Temperature > 130degF, Humidity > 100%)
  5. Return clean DataFrames ready for feature_engineering.py

IMPORTANT: No data leakage — imputation stats are fit on train only, 
then applied to test via a shared helper.
"""

import numpy as np
import pandas as pd
from src.config import TRAIN_CSV, TEST_CSV, TARGET_COL, ID_COL


# ----------------------------------------------
# Raw loading
# ----------------------------------------------
def load_raw(train_path=None, test_path=None):
    """Load raw CSVs with basic dtype fixes."""
    train_path = train_path or TRAIN_CSV
    test_path = test_path or TEST_CSV

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    print(f"[DATA] Train shape: {train.shape}")
    print(f"[DATA] Test  shape: {test.shape}")
    return train, test


# ----------------------------------------------
# Datetime parsing helpers
# ----------------------------------------------
def _parse_time_col(series: pd.Series) -> pd.Series:
    """
    Parse 'HH:MM:SS' string → total seconds since midnight.
    Handles NaN gracefully.
    """
    def _to_seconds(t):
        if pd.isna(t):
            return np.nan
        parts = str(t).strip().split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        elif len(parts) == 2:
            return int(parts[0]) * 3600 + int(parts[1]) * 60
        return np.nan

    return series.apply(_to_seconds)


def parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse all temporal columns:
      - 'Data'  → datetime (date only)  (column is named 'Data' not 'Date')
      - 'Time'  → total seconds since midnight
      - 'TimeSunRise' / 'TimeSunSet' → total seconds since midnight
      - 'UNIXTime' → pandas datetime for reference
    """
    df = df.copy()

    # Parse the date column ('Data' = dd-mm-yyyy)
    df["datetime"] = pd.to_datetime(df["Data"], format="%d-%m-%Y", errors="coerce")

    # Parse time-of-day columns to seconds
    df["time_seconds"] = _parse_time_col(df["Time"])
    df["sunrise_seconds"] = _parse_time_col(df["TimeSunRise"])
    df["sunset_seconds"] = _parse_time_col(df["TimeSunSet"])

    # Full timestamp from UNIXTime (UTC -> Hawaii Local Time = UTC-10)
    df["unix_datetime"] = pd.to_datetime(df["UNIXTime"], unit="s", errors="coerce") - pd.Timedelta(hours=10)

    return df


# ----------------------------------------------
# Anomaly handling
# ----------------------------------------------
def clip_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clip physically impossible sensor readings to NaN
    so they are handled by imputation.

    Thresholds based on domain knowledge:
      - Temperature: valid range ≈ [0, 130] degF
      - Humidity: valid range ≈ [0, 100] %
      - Pressure: valid range ≈ [28, 32] inHg
      - WindDirection: valid range ≈ [0, 360] degrees
      - Speed: valid range ≈ [0, 50] mph
    """
    df = df.copy()

    # Temperature anomalies (e.g. 147degF sensor glitch)
    mask_temp = (df["Temperature"] > 130) | (df["Temperature"] < -10)
    if mask_temp.sum() > 0:
        print(f"[CLEAN] Clipping {mask_temp.sum()} Temperature anomalies -> NaN")
        df.loc[mask_temp, "Temperature"] = np.nan

    # Humidity anomalies (e.g. 254, 196 — sensor noise)
    mask_hum = (df["Humidity"] > 105) | (df["Humidity"] < 0)
    if mask_hum.sum() > 0:
        print(f"[CLEAN] Clipping {mask_hum.sum()} Humidity anomalies -> NaN")
        df.loc[mask_hum, "Humidity"] = np.nan

    # Pressure anomalies
    if "Pressure" in df.columns:
        mask_press = (df["Pressure"] > 32) | (df["Pressure"] < 28)
        if mask_press.sum() > 0:
            print(f"[CLEAN] Clipping {mask_press.sum()} Pressure anomalies -> NaN")
            df.loc[mask_press, "Pressure"] = np.nan

    return df


# ----------------------------------------------
# Missing value imputation
# ----------------------------------------------
def compute_impute_stats(df: pd.DataFrame) -> dict:
    """
    Compute median for each numeric column from the TRAINING data.
    Returns a dict {column_name: median_value}.
    """
    numerics = df.select_dtypes(include=[np.number]).columns
    stats = {}
    for col in numerics:
        if col not in [ID_COL, TARGET_COL]:
            stats[col] = df[col].median()
    return stats


def apply_imputation(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Fill NaN with median computed from training data."""
    df = df.copy()
    for col, fill_val in stats.items():
        if col in df.columns:
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                df[col] = df[col].fillna(fill_val)
    return df


# ----------------------------------------------
# Inspection helpers
# ----------------------------------------------
def print_missing_summary(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """Quick summary of missing values per column."""
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) == 0:
        print(f"[INFO] {name}: No missing values (OK)")
    else:
        print(f"\n[INFO] {name} — Missing values:")
        for col, count in missing.items():
            pct = count / len(df) * 100
            print(f"  {col:25s} {count:5d}  ({pct:.1f}%)")
    print()


def print_outlier_report(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """Flag extreme values in key sensor columns."""
    sensor_cols = ["Temperature", "Pressure", "Humidity",
                   "WindDirection(Degrees)", "Speed"]
    print(f"\n[INFO] {name} — Sensor value ranges:")
    for col in sensor_cols:
        if col in df.columns:
            print(f"  {col:25s}  min={df[col].min():10.2f}  "
                  f"max={df[col].max():10.2f}  "
                  f"mean={df[col].mean():10.2f}")
    print()


# ----------------------------------------------
# Main preprocessing pipeline
# ----------------------------------------------
def preprocess(train_path=None, test_path=None, verbose=True):
    """
    Full preprocessing pipeline.

    Returns
    -------
    train : pd.DataFrame  — cleaned train with new datetime columns
    test  : pd.DataFrame  — cleaned test  with new datetime columns
    """
    # 1. Load
    train, test = load_raw(train_path, test_path)

    if verbose:
        print_missing_summary(train, "Train (raw)")
        print_missing_summary(test, "Test (raw)")

    # 2. Parse datetimes
    train = parse_datetimes(train)
    test = parse_datetimes(test)

    # 3. Clip anomalies
    train = clip_anomalies(train)
    test = clip_anomalies(test)

    if verbose:
        print_outlier_report(train, "Train (post-clip)")

    # 4. Impute missing values (fit on train, apply to both)
    impute_stats = compute_impute_stats(train)
    train = apply_imputation(train, impute_stats)
    test = apply_imputation(test, impute_stats)

    if verbose:
        print_missing_summary(train, "Train (post-impute)")
        print_missing_summary(test, "Test (post-impute)")

    print(f"[PREPROCESS] Done. Train={train.shape}, Test={test.shape}")
    return train, test


if __name__ == "__main__":
    train, test = preprocess()
    print(train.head())
    print(test.head())
