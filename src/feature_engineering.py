"""
feature_engineering.py — Domain-driven feature engineering for solar radiation.

All features are derived from physical meaning and competition best practices.
Every function is reusable and safe to apply to both train and test.

Feature groups:
  1. Time features       — hour, minute, weekday, month, dayofyear
  2. Cyclical encoding   — sin/cos for hour, wind direction, month
  3. Solar features      — daylight duration, distance from noon, is_daytime, etc.
  4. Interaction features — physically meaningful cross-terms
  5. Optional extras     — rolling stats (only if leakage-safe)
"""

import numpy as np
import pandas as pd


# ==============================================
# 1. TIME FEATURES
# ==============================================
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract calendar and clock features from parsed datetime columns.

    Expects columns: 'datetime', 'time_seconds', 'unix_datetime'
    """
    df = df.copy()

    # From full timestamp
    df["hour"] = df["unix_datetime"].dt.hour
    df["minute"] = df["unix_datetime"].dt.minute
    df["weekday"] = df["unix_datetime"].dt.weekday        # 0=Mon, 6=Sun
    df["month"] = df["unix_datetime"].dt.month
    df["dayofyear"] = df["unix_datetime"].dt.dayofyear
    df["day"] = df["unix_datetime"].dt.day

    # Fractional hour (more granular than integer hour)
    df["hour_frac"] = df["hour"] + df["minute"] / 60.0

    return df


# ==============================================
# 2. CYCLICAL ENCODING
# ==============================================
def _sin_cos(series: pd.Series, period: float) -> tuple[pd.Series, pd.Series]:
    """Encode a cyclic feature as sin/cos pair."""
    radians = 2 * np.pi * series / period
    return np.sin(radians), np.cos(radians)


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cyclical sin/cos encoding for:
      - hour (period=24)
      - wind direction (period=360)
      - month (period=12)
      - dayofyear (period=365.25)
    """
    df = df.copy()

    # Hour
    df["hour_sin"], df["hour_cos"] = _sin_cos(df["hour_frac"], 24.0)

    # Wind direction
    df["wind_sin"], df["wind_cos"] = _sin_cos(
        df["WindDirection(Degrees)"], 360.0
    )

    # Month
    df["month_sin"], df["month_cos"] = _sin_cos(df["month"], 12.0)

    # Day of year
    df["doy_sin"], df["doy_cos"] = _sin_cos(df["dayofyear"], 365.25)

    return df


# ==============================================
# 3. SOLAR / PHYSICAL FEATURES
# ==============================================
def add_solar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Physics-informed features tied to solar behaviour.

    Expects columns: 'time_seconds', 'sunrise_seconds', 'sunset_seconds'
    """
    df = df.copy()

    # Daylight duration (seconds)
    df["daylight_duration"] = df["sunset_seconds"] - df["sunrise_seconds"]

    # Minutes after sunrise (negative = before sunrise)
    df["minutes_after_sunrise"] = (
        (df["time_seconds"] - df["sunrise_seconds"]) / 60.0
    )

    # Minutes before sunset
    df["minutes_before_sunset"] = (
        (df["sunset_seconds"] - df["time_seconds"]) / 60.0
    )

    # Solar noon approximation (midpoint of sunrise & sunset)
    df["solar_noon"] = (df["sunrise_seconds"] + df["sunset_seconds"]) / 2.0

    # Distance from solar noon (absolute, in minutes)
    df["distance_from_noon"] = np.abs(
        df["time_seconds"] - df["solar_noon"]
    ) / 60.0

    # Is it daytime?
    df["is_daytime"] = (
        (df["time_seconds"] >= df["sunrise_seconds"]) &
        (df["time_seconds"] <= df["sunset_seconds"])
    ).astype(int)

    # Fraction of daylight elapsed (0 at sunrise, 1 at sunset)
    df["daylight_fraction"] = np.clip(
        (df["time_seconds"] - df["sunrise_seconds"]) / df["daylight_duration"],
        0.0, 1.0
    )

    # Solar elevation proxy: sin(pi * daylight_fraction)
    # Peaks at solar noon, 0 at sunrise/sunset
    df["solar_elevation_proxy"] = np.sin(np.pi * df["daylight_fraction"])

    # Also encode the daylight fraction cyclically
    df["daylight_frac_sin"] = np.sin(np.pi * df["daylight_fraction"])
    df["daylight_frac_cos"] = np.cos(np.pi * df["daylight_fraction"])

    # Radiation decay proxy (exponential decay near edges)
    # decays rapidly when daylight_fraction is near 0 or 1
    df["solar_decay_proxy"] = np.exp(-10 * np.minimum(df["daylight_fraction"], 1 - df["daylight_fraction"]))

    # Solar intensity proxy (attenuation by humidity)
    # Humidity acts as a proxy for cloud cover / scattering
    df["solar_intensity_proxy"] = df["solar_elevation_proxy"] * (1.0 - (df["Humidity"] / 100.0))

    return df


# ==============================================
# 4. INTERACTION FEATURES
# ==============================================
def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Physically meaningful cross-term features.

    Only creates interactions that have meteorological rationale:
      - temp * humidity → heat index proxy
      - temp * pressure → air density proxy
      - humidity * pressure → moisture content proxy
      - wind * temperature → wind chill factor
      - solar_elevation * temperature → effective heating
    """
    df = df.copy()

    df["temp_humidity"] = df["Temperature"] * df["Humidity"]
    df["temp_pressure"] = df["Temperature"] * df["Pressure"]
    df["humidity_pressure"] = df["Humidity"] * df["Pressure"]
    df["wind_temp"] = df["Speed"] * df["Temperature"]

    # Solar-aware interactions
    if "solar_elevation_proxy" in df.columns:
        df["solar_temp"] = df["solar_elevation_proxy"] * df["Temperature"]
        df["solar_humidity"] = df["solar_elevation_proxy"] * df["Humidity"]

    if "is_daytime" in df.columns:
        df["daytime_temp"] = df["is_daytime"] * df["Temperature"]
        df["daytime_humidity"] = df["is_daytime"] * df["Humidity"]

    return df


# ==============================================
# 5. OPTIONAL / EXPERIMENTAL FEATURES
# ==============================================
def add_experimental_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extra features that might help but should be validated carefully.

    These are LEAKAGE-SAFE because they only use the row's own features
    (no future-looking or target-based aggregations).
    """
    df = df.copy()

    # Temperature deviation from daily mean (estimated by pressure & humidity)
    # This is a simple polynomial, not data-leaky
    df["temp_squared"] = df["Temperature"] ** 2

    # Pressure deviation from mean (centered)
    df["pressure_centered"] = df["Pressure"] - df["Pressure"].mean()

    # Wind speed bins (categorical → tree-model friendly)
    df["wind_calm"] = (df["Speed"] < 2).astype(int)
    df["wind_strong"] = (df["Speed"] > 15).astype(int)

    # Humidity bins
    df["humidity_low"] = (df["Humidity"] < 30).astype(int)
    df["humidity_high"] = (df["Humidity"] > 85).astype(int)

    return df


# ==============================================
# MAIN FEATURE ENGINEERING PIPELINE
# ==============================================
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline.
    Call on both train and test after preprocessing.
    """
    df = add_time_features(df)
    df = add_cyclical_features(df)
    df = add_solar_features(df)
    df = add_interaction_features(df)
    df = add_experimental_features(df)

    print(f"[FE] Features added. Shape: {df.shape}")
    return df


def get_feature_columns(df: pd.DataFrame, drop_cols: list[str]) -> list[str]:
    """
    Return list of columns to use as model features.
    Drops ID, target, and raw datetime strings.
    """
    exclude = set(drop_cols + [
        "datetime", "unix_datetime",
        "time_seconds", "sunrise_seconds", "sunset_seconds",
        "solar_noon",  # intermediate, redundant with distance_from_noon
    ])
    features = [c for c in df.columns if c not in exclude]
    # Drop any remaining object/datetime columns
    features = [c for c in features if df[c].dtype in [np.float64, np.float32,
                                                        np.int64, np.int32,
                                                        np.uint8, np.bool_,
                                                        float, int]]
    print(f"[FE] Using {len(features)} features")
    return features


if __name__ == "__main__":
    from src.preprocess import preprocess
    train, test = preprocess()
    train = engineer_features(train)
    test = engineer_features(test)
    print(train.columns.tolist())
    print(train.shape, test.shape)
