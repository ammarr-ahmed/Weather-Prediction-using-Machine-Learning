# fetch_live_data.py
# PURPOSE: Fetch past 5 days of hourly weather data from Open-Meteo API
#          for Lahore, Pakistan, apply EXACT same feature engineering as
#          prepare_data.py, scale using the saved scaler, and save to
#          data/live_ready.csv for predict.py.
#
# STRICT REQUIREMENT: All transformations must be IDENTICAL to prepare_data.py.
#                     Scaler must be loaded, NEVER refitted.

import pandas as pd
import numpy as np
import requests
import joblib
import json
import os
from datetime import datetime, timedelta

# ── PATH SETUP ───────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

SCALER_PATH      = os.path.join(PROJECT_ROOT, "models", "scaler.pkl")
FEATURE_LIST     = os.path.join(PROJECT_ROOT, "data",   "feature_columns.json")
LIVE_RAW_PATH    = os.path.join(PROJECT_ROOT, "data",   "live_raw.csv")
LIVE_READY_PATH  = os.path.join(PROJECT_ROOT, "data",   "live_ready.csv")


# ── CONFIG ───────────────────────────────────────────────────────────────────
# Lahore, Pakistan — must match training data location
LATITUDE  = 31.5497
LONGITUDE = 74.3436
PAST_DAYS = 7      # fetch 7 days so lag features (max 24h) have enough history
                   # after dropna(), usable rows = last ~5 days (120 hours)


# ── STEP 1: FETCH FROM OPEN-METEO API ────────────────────────────────────────
# FIX 1: Added actual API call — this was the most critical missing piece.
#         Open-Meteo is free, no API key required.
#         We request all variables that match the training dataset columns.

print("🌐 Fetching live weather data from Open-Meteo API...")
print(f"   Location  : Lahore ({LATITUDE}°N, {LONGITUDE}°E)")
print(f"   Fetching  : past {PAST_DAYS} days (hourly)")

url = "https://api.open-meteo.com/v1/forecast"
params = {
    "latitude":        LATITUDE,
    "longitude":       LONGITUDE,
    "hourly": [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "cloud_cover",
        "wind_speed_10m",
        "dew_point_2m"
    ],
    "past_days":       PAST_DAYS,
    "forecast_days":   0,          # no future forecast — past only
    "timezone":        "Asia/Karachi",
    "timeformat":      "iso8601",
}

try:
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
except requests.exceptions.ConnectionError:
    raise ConnectionError(
        "❌ Could not connect to Open-Meteo API.\n"
        "   → Check your internet connection and try again."
    )
except requests.exceptions.Timeout:
    raise TimeoutError(
        "❌ Open-Meteo API request timed out.\n"
        "   → Try again in a few seconds."
    )
except requests.exceptions.HTTPError as e:
    raise RuntimeError(f"❌ Open-Meteo API returned an error: {e}")

hourly = data.get("hourly", {})
if not hourly or "time" not in hourly:
    raise ValueError(
        "❌ API response is missing hourly data.\n"
        f"   Full response: {data}"
    )

print(f"✅ API call successful — {len(hourly['time'])} hourly records received")


# ── STEP 2: BUILD DATAFRAME + RENAME COLUMNS ─────────────────────────────────
# FIX 2: API returns raw column names (temperature_2m etc.)
#         Must rename to match training data column names exactly.
df = pd.DataFrame({
    "time":          hourly["time"],
    "temperature":   hourly["temperature_2m"],
    "humidity":      hourly["relative_humidity_2m"],
    "precipitation": hourly["precipitation"],
    "pressure":      hourly["surface_pressure"],
    "cloud_cover":   hourly["cloud_cover"],
    "wind_speed":    hourly["wind_speed_10m"],
    "dew_point":     hourly["dew_point_2m"],
})

# Parse and sort time
df["time"] = pd.to_datetime(df["time"])
df.sort_values("time", inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"\n✅ DataFrame built:")
print(f"   Shape      : {df.shape}")
print(f"   Date range : {df['time'].min()} → {df['time'].max()}")
print(f"   Columns    : {df.columns.tolist()}")

# Save raw live data for reference/debugging
df.to_csv(LIVE_RAW_PATH, index=False)
print(f"✅ Raw live data saved → {LIVE_RAW_PATH}")


# ── STEP 3: HANDLE MISSING VALUES ────────────────────────────────────────────
# Interpolate short gaps — same strategy as clean_data.py
print(f"\n🔍 Missing values check:")
print(df.isnull().sum())

numeric_cols = df.select_dtypes(include="number").columns.tolist()
df[numeric_cols] = df[numeric_cols].interpolate(
    method="linear", limit=6, limit_direction="both"
)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"✅ Missing values handled — {len(df)} rows remain")


# ── STEP 4: DERIVE WEATHER CONDITION ─────────────────────────────────────────
# FIX 3: IDENTICAL to prepare_data.py Step 3.
#         Must derive BEFORE condition lags are created.

def derive_condition(row):
    if row["precipitation"] >= 1.0:
        return 2  # Rainy
    elif (row["humidity"] >= 85 and
          row["wind_speed"] <= 5 and
          abs(row["temperature"] - row["dew_point"]) <= 2):
        return 3  # Humid / Foggy
    elif row["wind_speed"] >= 30:
        return 4  # Windy
    elif row["cloud_cover"] >= 70:
        return 1  # Cloudy
    else:
        return 0  # Clear

df["weather_condition"] = df.apply(derive_condition, axis=1)
print("✅ Step 4 Done — weather_condition derived")


# ── STEP 5: LAG FEATURES ─────────────────────────────────────────────────────
# FIX 4: IDENTICAL to prepare_data.py Step 4 — including condition lags.

# Temperature lags
df["temp_1h_ago"]    = df["temperature"].shift(1)
df["temp_3h_ago"]    = df["temperature"].shift(3)
df["temp_6h_ago"]    = df["temperature"].shift(6)
df["temp_24h_ago"]   = df["temperature"].shift(24)

# Humidity lags
df["humidity_1h_ago"]  = df["humidity"].shift(1)
df["humidity_6h_ago"]  = df["humidity"].shift(6)
df["humidity_24h_ago"] = df["humidity"].shift(24)

# Pressure lags
df["pressure_1h_ago"]  = df["pressure"].shift(1)
df["pressure_24h_ago"] = df["pressure"].shift(24)

# Wind lags
df["wind_1h_ago"]    = df["wind_speed"].shift(1)
df["wind_3h_ago"]    = df["wind_speed"].shift(3)
df["wind_24h_ago"]   = df["wind_speed"].shift(24)

# Cloud lags
df["cloud_1h_ago"]   = df["cloud_cover"].shift(1)
df["cloud_6h_ago"]   = df["cloud_cover"].shift(6)
df["cloud_24h_ago"]  = df["cloud_cover"].shift(24)

# Dew point lags
df["dew_1h_ago"]     = df["dew_point"].shift(1)
df["dew_6h_ago"]     = df["dew_point"].shift(6)
df["dew_24h_ago"]    = df["dew_point"].shift(24)

# Precipitation lags
df["precip_1h_ago"]  = df["precipitation"].shift(1)
df["precip_6h_ago"]  = df["precipitation"].shift(6)
df["precip_24h_ago"] = df["precipitation"].shift(24)

# Weather condition lags
df["condition_1h_ago"]  = df["weather_condition"].shift(1)
df["condition_6h_ago"]  = df["weather_condition"].shift(6)
df["condition_24h_ago"] = df["weather_condition"].shift(24)

print("✅ Step 5 Done — Lag features added")


# ── STEP 6: ROLLING WINDOW FEATURES ──────────────────────────────────────────
# FIX 5: IDENTICAL to prepare_data.py Step 5 — was completely missing.

# Temperature rolling
df["temp_roll_mean_3h"]  = df["temperature"].rolling(3,  min_periods=1).mean()
df["temp_roll_mean_6h"]  = df["temperature"].rolling(6,  min_periods=1).mean()
df["temp_roll_mean_24h"] = df["temperature"].rolling(24, min_periods=1).mean()
df["temp_roll_std_6h"]   = df["temperature"].rolling(6,  min_periods=1).std().fillna(0)
df["temp_roll_std_24h"]  = df["temperature"].rolling(24, min_periods=1).std().fillna(0)

# Humidity rolling
df["humidity_roll_mean_6h"]  = df["humidity"].rolling(6,  min_periods=1).mean()
df["humidity_roll_mean_24h"] = df["humidity"].rolling(24, min_periods=1).mean()

# Pressure rolling
df["pressure_roll_mean_6h"]  = df["pressure"].rolling(6,  min_periods=1).mean()
df["pressure_roll_mean_24h"] = df["pressure"].rolling(24, min_periods=1).mean()
df["pressure_roll_std_6h"]   = df["pressure"].rolling(6,  min_periods=1).std().fillna(0)

# Precipitation rolling
df["precip_roll_sum_6h"]  = df["precipitation"].rolling(6,  min_periods=1).sum()
df["precip_roll_sum_24h"] = df["precipitation"].rolling(24, min_periods=1).sum()

# Wind rolling
df["wind_roll_mean_6h"]  = df["wind_speed"].rolling(6,  min_periods=1).mean()
df["wind_roll_mean_24h"] = df["wind_speed"].rolling(24, min_periods=1).mean()

print("✅ Step 6 Done — Rolling window features added")


# ── STEP 7: CYCLIC + RAW TIME FEATURES ───────────────────────────────────────
# FIX 6: IDENTICAL to prepare_data.py Step 6 — raw time features were missing.

df["hour_sin"]  = np.sin(2 * np.pi * df["time"].dt.hour      / 24)
df["hour_cos"]  = np.cos(2 * np.pi * df["time"].dt.hour      / 24)
df["month_sin"] = np.sin(2 * np.pi * df["time"].dt.month     / 12)
df["month_cos"] = np.cos(2 * np.pi * df["time"].dt.month     / 12)
df["day_sin"]   = np.sin(2 * np.pi * df["time"].dt.dayofweek / 7)
df["day_cos"]   = np.cos(2 * np.pi * df["time"].dt.dayofweek / 7)

df["hour"]  = df["time"].dt.hour
df["month"] = df["time"].dt.month
df["day"]   = df["time"].dt.day
df["year"]  = df["time"].dt.year

print("✅ Step 7 Done — Time features added")


# ── STEP 8: DROP NaN FROM LAGS ───────────────────────────────────────────────
# First 24 rows will have NaN from 24h lag features — drop them.
# This is why we fetch 7 days instead of 5: we lose ~1 day to lag NaNs
# and retain ~6 days of usable rows (144 hours → enough for 3-day forecast).
rows_before = len(df)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
rows_dropped = rows_before - len(df)

print(f"\n✅ Step 8 Done — Dropped {rows_dropped} NaN rows from lag creation")
print(f"   Usable rows remaining: {len(df)}")
print(f"   Usable date range    : {df['time'].min()} → {df['time'].max()}")


# ── STEP 9: VALIDATE FEATURE COLUMNS ─────────────────────────────────────────
# FIX 7: Load feature list from JSON and validate ALL 52 features exist.
#         Old code used hardcoded 34-column list — caused shape mismatch
#         crash when scaler (fitted on 52 features) tried to transform 34.
with open(FEATURE_LIST, "r") as f:
    FEATURE_COLS = json.load(f)

missing_features = [c for c in FEATURE_COLS if c not in df.columns]
if missing_features:
    raise ValueError(
        f"❌ {len(missing_features)} features missing in live data:\n"
        f"   {missing_features}\n"
        f"   → Check that Steps 4–7 above match prepare_data.py exactly."
    )

print(f"\n✅ Step 9 Done — All {len(FEATURE_COLS)} feature columns verified")


# ── STEP 10: SCALE USING SAVED SCALER ────────────────────────────────────────
# FIX 8: Load and apply the SAME scaler saved by scale_split.py.
#         NEVER refit the scaler on live data — that would shift the
#         distribution and make predictions completely wrong.
#         The scaler must see the EXACT same 52 features in the EXACT
#         same order it was fitted on.
scaler = joblib.load(SCALER_PATH)

X_live = df[FEATURE_COLS].copy()
X_live_scaled = scaler.transform(X_live)
X_live_scaled = pd.DataFrame(X_live_scaled,
                              columns=FEATURE_COLS,
                              index=df.index)

print(f"✅ Step 10 Done — Scaled using saved scaler (NOT refitted)")
print(f"   Scaler mean  (first 3): {scaler.mean_[:3].round(4)}")
print(f"   Scaler scale (first 3): {scaler.scale_[:3].round(4)}")


# ── STEP 11: SAVE LIVE-READY DATA ────────────────────────────────────────────
# Save scaled features + time column together.
# predict.py will load this file and immediately pass X to the model.
live_ready = X_live_scaled.copy()
live_ready.insert(0, "time", df["time"].values)

# Also preserve raw (unscaled) values for output context in predict.py
for col in ["temperature", "humidity", "precipitation",
            "cloud_cover", "wind_speed", "dew_point", "weather_condition"]:
    live_ready[f"raw_{col}"] = df[col].values

live_ready.to_csv(LIVE_READY_PATH, index=False)

print(f"\n✅ Saved → {LIVE_READY_PATH}")
print(f"   Shape   : {live_ready.shape}")
print(f"\nPreview (last 3 rows — most recent observations):")
print(live_ready[["time", "temperature", "humidity",
                  "raw_temperature", "raw_humidity"]].tail(3).to_string(index=False))

print("\n🎯 fetch_live_data.py complete — ready for predict.py")