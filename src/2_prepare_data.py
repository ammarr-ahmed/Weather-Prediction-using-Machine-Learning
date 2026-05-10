# prepare_data.py
# PURPOSE: Add lag features, rolling features, time features, weather condition,
#          and TARGET variables to the cleaned data. Save as weather_featured.csv.

import pandas as pd
import numpy as np
import os
import json

# ── PATH SETUP ───────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)   # src/ → project root

CLEANED_PATH  = os.path.join(PROJECT_ROOT, "data", "weather_cleaned.csv")
FEATURED_PATH = os.path.join(PROJECT_ROOT, "data", "weather_featured.csv")
FEATURE_LIST  = os.path.join(PROJECT_ROOT, "data", "feature_columns.json")


# ── STEP 1: LOAD & VALIDATE ───────────────────────────────────────────────────
df = pd.read_csv(CLEANED_PATH)
df["time"] = pd.to_datetime(df["time"])

print(f"✅ Loaded → {len(df):,} rows")
print(f"   Date range: {df['time'].min()} → {df['time'].max()}")

# Sort by time BEFORE any shift() — mandatory for correct lag features
df.sort_values("time", inplace=True)
df.reset_index(drop=True, inplace=True)


# ── STEP 2: VERIFY HOURLY CONTINUITY ─────────────────────────────────────────
# shift(N) means "N rows ago", NOT "N hours ago" if gaps exist.
# Detect and warn about any non-hourly gaps.
time_diffs = df["time"].diff().dropna()
expected   = pd.Timedelta("1h")
gaps       = time_diffs[time_diffs != expected]

if len(gaps) > 0:
    print(f"\n⚠️  WARNING: {len(gaps)} gaps found in hourly time series.")
    print("   Lag features will be INACCURATE across gap boundaries.")
    print("   Largest gap:", time_diffs.max())
    print("   → Continuing, but be aware of this limitation.\n")
else:
    print("✅ Time series is perfectly continuous (no gaps).")


# ── STEP 3: DERIVE WEATHER CONDITION ─────────────────────────────────────────
# Must be derived BEFORE lag features so condition lags can reference it.
# Rules based on standard meteorological thresholds:
#   0 = Clear       → low cloud, no rain, normal humidity
#   1 = Cloudy      → high cloud cover, no significant rain
#   2 = Rainy       → precipitation present
#   3 = Humid/Foggy → very high humidity, low wind, small temp-dew gap
#   4 = Windy       → high wind speed, low precipitation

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

CONDITION_LABELS = {0: "Clear", 1: "Cloudy", 2: "Rainy", 3: "Humid/Foggy", 4: "Windy"}
print("\n✅ Step 3 Done — Weather condition derived")
print(df["weather_condition"].value_counts().rename(CONDITION_LABELS).to_string())


# ── STEP 4: LAG FEATURES ─────────────────────────────────────────────────────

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

print("\n✅ Step 4 Done — Lag features added")


# ── STEP 5: ROLLING WINDOW FEATURES ──────────────────────────────────────────
# Rolling stats capture trends that single lag values miss.
# e.g. a steadily dropping pressure over 6h vs a single-hour drop.
# min_periods=1 avoids NaN for the first few rows.

# Temperature rolling
df["temp_roll_mean_3h"]  = df["temperature"].rolling(3,  min_periods=1).mean()
df["temp_roll_mean_6h"]  = df["temperature"].rolling(6,  min_periods=1).mean()
df["temp_roll_mean_24h"] = df["temperature"].rolling(24, min_periods=1).mean()
df["temp_roll_std_6h"]   = df["temperature"].rolling(6,  min_periods=1).std().fillna(0)
df["temp_roll_std_24h"]  = df["temperature"].rolling(24, min_periods=1).std().fillna(0)

# Humidity rolling
df["humidity_roll_mean_6h"]  = df["humidity"].rolling(6,  min_periods=1).mean()
df["humidity_roll_mean_24h"] = df["humidity"].rolling(24, min_periods=1).mean()

# Pressure rolling (trend is very predictive of incoming weather)
df["pressure_roll_mean_6h"]  = df["pressure"].rolling(6,  min_periods=1).mean()
df["pressure_roll_mean_24h"] = df["pressure"].rolling(24, min_periods=1).mean()
df["pressure_roll_std_6h"]   = df["pressure"].rolling(6,  min_periods=1).std().fillna(0)

# Precipitation rolling (total rainfall in past window)
df["precip_roll_sum_6h"]  = df["precipitation"].rolling(6,  min_periods=1).sum()
df["precip_roll_sum_24h"] = df["precipitation"].rolling(24, min_periods=1).sum()

# Wind rolling
df["wind_roll_mean_6h"]  = df["wind_speed"].rolling(6,  min_periods=1).mean()
df["wind_roll_mean_24h"] = df["wind_speed"].rolling(24, min_periods=1).mean()

print("✅ Step 5 Done — Rolling window features added")


# ── STEP 6: CYCLIC + RAW TIME FEATURES ───────────────────────────────────────
# Cyclic encoding: 23:00 and 00:00 are treated as "close" (no artificial jump).
# Raw features also kept: tree-based models work better with raw integers.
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

print("✅ Step 6 Done — Time features added")


# ── STEP 7: CREATE TARGET VARIABLES ──────────────────────────────────────────
# shift(-N) creates "N hours into the future" targets.
# At row T, target = value at row T+N.
# These are what the model learns to predict.

# Primary targets — next 1 hour (used for rolling 1-step forecast)
df["target_temp"]      = df["temperature"].shift(-1)
df["target_precip"]    = df["precipitation"].shift(-1)
df["target_humidity"]  = df["humidity"].shift(-1)
df["target_condition"] = df["weather_condition"].shift(-1)

# Multi-step targets — for direct 24h/48h/72h evaluation
df["target_temp_24h"] = df["temperature"].shift(-24)
df["target_temp_48h"] = df["temperature"].shift(-48)
df["target_temp_72h"] = df["temperature"].shift(-72)

print("✅ Step 7 Done — Target variables created")


# ── STEP 8: DROP NaN ROWS ────────────────────────────────────────────────────
# NaNs come from:
#   - First 24 rows  : lag features can't look back far enough
#   - Last 72 rows   : target_temp_72h has no future values yet
rows_before = len(df)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
rows_dropped = rows_before - len(df)

print(f"✅ Step 8 Done — Dropped {rows_dropped} NaN rows")
print(f"   Rows remaining: {len(df):,}")


# ── STEP 9: SAVE FEATURE COLUMN LIST ─────────────────────────────────────────
# Single source of truth for feature columns used across ALL scripts:
# train_model.py, predict.py, fetch_live_data.py must all load this JSON.
TARGET_COLS = [
    "target_temp", "target_precip", "target_humidity",
    "target_condition",
    "target_temp_24h", "target_temp_48h", "target_temp_72h"
]
NON_FEATURES = ["time"] + TARGET_COLS

FEATURE_COLS = [c for c in df.columns if c not in NON_FEATURES]

with open(FEATURE_LIST, "w") as f:
    json.dump(FEATURE_COLS, f, indent=2)

print(f"\n✅ Step 9 Done — Feature list saved → {FEATURE_LIST}")
print(f"   Total features : {len(FEATURE_COLS)}")
print(f"   Total targets  : {len(TARGET_COLS)}")
print(f"   Features       : {FEATURE_COLS}")


# ── STEP 10: SAVE FEATURED DATASET ───────────────────────────────────────────
df.to_csv(FEATURED_PATH, index=False)

print(f"\n✅ Saved → {FEATURED_PATH}")
print(f"   Shape : {df.shape}")
print(f"\nPreview (key columns):")
print(df[[
    "time", "temperature", "weather_condition",
    "target_temp", "target_precip", "target_condition"
]].head(3).to_string(index=False))