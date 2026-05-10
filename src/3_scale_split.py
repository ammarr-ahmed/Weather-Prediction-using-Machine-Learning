# scale_split.py
# PURPOSE: Load featured data, apply StandardScaler to features,
#          perform time-series-aware train/test split, and save
#          all outputs (splits + scaler) for downstream scripts.

import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.preprocessing import StandardScaler

# ── PATH SETUP ───────────────────────────────────────────────────────────────
# FIX 1: Replaced fragile os.chdir() with explicit root-relative paths.
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

FEATURED_PATH  = os.path.join(PROJECT_ROOT, "data",   "weather_featured.csv")
FEATURE_LIST   = os.path.join(PROJECT_ROOT, "data",   "feature_columns.json")
MODELS_DIR     = os.path.join(PROJECT_ROOT, "models")
SCALER_PATH    = os.path.join(MODELS_DIR,   "scaler.pkl")

# Output split files — loaded directly by train_model.py
X_TRAIN_PATH   = os.path.join(PROJECT_ROOT, "data", "X_train.csv")
X_TEST_PATH    = os.path.join(PROJECT_ROOT, "data", "X_test.csv")
Y_TRAIN_PATH   = os.path.join(PROJECT_ROOT, "data", "y_train.csv")
Y_TEST_PATH    = os.path.join(PROJECT_ROOT, "data", "y_test.csv")

os.makedirs(MODELS_DIR, exist_ok=True)

TRAIN_RATIO = 0.8   # 80% train, 20% test (chronological split)


# ── STEP 1: LOAD DATA ────────────────────────────────────────────────────────
# FIX 2: Explicit datetime parse instead of deprecated parse_dates= parameter
df = pd.read_csv(FEATURED_PATH)
df["time"] = pd.to_datetime(df["time"])

# Ensure chronological order — critical for time-series split
df.sort_values("time", inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"✅ Loaded → {len(df):,} rows")
print(f"   Date range: {df['time'].min()} → {df['time'].max()}")


# ── STEP 2: LOAD FEATURE COLUMNS FROM JSON ───────────────────────────────────
# FIX 3: Load the exact feature list saved by prepare_data.py.
#         Hardcoding columns here breaks pipeline consistency — any column
#         added in prepare_data.py would be silently ignored here.
with open(FEATURE_LIST, "r") as f:
    FEATURE_COLS = json.load(f)

# FIX 4: Validate that all expected feature columns exist in the dataframe.
#         Catches mismatches between prepare_data.py and this script early.
missing = [c for c in FEATURE_COLS if c not in df.columns]
if missing:
    raise ValueError(
        f"❌ {len(missing)} feature columns from feature_columns.json "
        f"are missing in the dataframe:\n{missing}\n"
        f"→ Re-run prepare_data.py to regenerate weather_featured.csv"
    )

print(f"\n✅ Feature columns loaded from JSON: {len(FEATURE_COLS)} features")


# ── STEP 3: DEFINE TARGET COLUMNS ────────────────────────────────────────────
# FIX 5 (CRITICAL): Targets must be the SHIFTED future values (target_*),
#         NOT the raw current-hour columns.
#
#         WRONG (old code): y = df[["temperature", "humidity", ...]]
#           → Model predicts current values from current features = data leakage.
#             The model learns a trivial identity mapping, not real forecasting.
#
#         CORRECT (fixed):  y = df[["target_temp", "target_precip", ...]]
#           → Model predicts NEXT hour's values from current features.
#             This is genuine forecasting.
#
TARGET_COLS = [
    "target_temp",        # next hour temperature
    "target_precip",      # next hour precipitation
    "target_humidity",    # next hour humidity
    "target_condition",   # next hour weather condition (0–4)
]

# Validate target columns exist
missing_targets = [c for c in TARGET_COLS if c not in df.columns]
if missing_targets:
    raise ValueError(
        f"❌ Target columns missing: {missing_targets}\n"
        f"→ Re-run prepare_data.py to regenerate targets."
    )

print(f"✅ Target columns confirmed: {TARGET_COLS}")


# ── STEP 4: BUILD X AND y ────────────────────────────────────────────────────
X = df[FEATURE_COLS].copy()
y = df[TARGET_COLS].copy()

print(f"\n✅ Feature matrix shape : {X.shape}")
print(f"   Target matrix shape  : {y.shape}")


# ── STEP 5: CHRONOLOGICAL TRAIN/TEST SPLIT ───────────────────────────────────
# Time-series split: first 80% for training, last 20% for testing.
# NEVER use random shuffling for time-series — it causes data leakage
# (future data leaks into the training set).
split_idx = int(len(df) * TRAIN_RATIO)

X_train = X.iloc[:split_idx].copy()
X_test  = X.iloc[split_idx:].copy()
y_train = y.iloc[:split_idx].copy()
y_test  = y.iloc[split_idx:].copy()

# Save the time index for test set (useful for plotting predictions vs actuals)
test_times = df["time"].iloc[split_idx:].copy()

print(f"\n✅ Train/Test split (chronological — no shuffle):")
print(f"   Training rows : {len(X_train):,}  "
      f"({df['time'].iloc[0]} → {df['time'].iloc[split_idx - 1]})")
print(f"   Testing rows  : {len(X_test):,}  "
      f"({df['time'].iloc[split_idx]} → {df['time'].iloc[-1]})")


# ── STEP 6: SCALE FEATURES ───────────────────────────────────────────────────
# FIX 6 (CRITICAL): StandardScaler must be:
#   - fit ONLY on X_train (not X_test, not the full dataset)
#   - transform applied to both X_train and X_test
#   - saved to disk so live prediction uses the EXACT same scaler
#
# Fitting on full data = data leakage (test set statistics influence scaling).
# Refitting on live data = distribution shift (different mean/std).
# The saved scaler.pkl is the single scaling reference for all future data.

scaler = StandardScaler()

# Fit on training data only
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data using training statistics (do NOT refit)
X_test_scaled  = scaler.transform(X_test)

# Convert back to DataFrames to preserve column names
X_train_scaled = pd.DataFrame(X_train_scaled, columns=FEATURE_COLS,
                               index=X_train.index)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=FEATURE_COLS,
                               index=X_test.index)

# Save scaler — this is the ONLY scaler used across the entire pipeline
joblib.dump(scaler, SCALER_PATH)
print(f"\n✅ StandardScaler fitted on training data and saved → {SCALER_PATH}")
print(f"   Scaler mean  (first 3): {scaler.mean_[:3].round(4)}")
print(f"   Scaler scale (first 3): {scaler.scale_[:3].round(4)}")


# ── STEP 7: SAVE ALL SPLITS TO CSV ───────────────────────────────────────────
# FIX 7: Save splits so train_model.py can load them directly.
#         Without saving, every script has to redo the split independently,
#         risking inconsistency (different split points, different scaling).
X_train_scaled.to_csv(X_TRAIN_PATH, index=False)
X_test_scaled.to_csv(X_TEST_PATH,   index=False)
y_train.to_csv(Y_TRAIN_PATH,        index=False)
y_test.to_csv(Y_TEST_PATH,          index=False)

# Save test timestamps separately for evaluation plots
test_times.reset_index(drop=True).to_csv(
    os.path.join(PROJECT_ROOT, "data", "test_times.csv"), index=False
)

print(f"\n✅ All splits saved:")
print(f"   {X_TRAIN_PATH}")
print(f"   {X_TEST_PATH}")
print(f"   {Y_TRAIN_PATH}")
print(f"   {Y_TEST_PATH}")


# ── STEP 8: SANITY CHECK ─────────────────────────────────────────────────────
print(f"\n📋 Sanity check — X_train first row (scaled):")
print(X_train_scaled.iloc[0].round(4).to_string())

print(f"\n📋 Sanity check — y_train first row (unscaled targets):")
print(y_train.iloc[0].to_string())

# Confirm no NaN leaked through
assert X_train_scaled.isna().sum().sum() == 0, "❌ NaN found in X_train!"
assert X_test_scaled.isna().sum().sum()  == 0, "❌ NaN found in X_test!"
assert y_train.isna().sum().sum()        == 0, "❌ NaN found in y_train!"
assert y_test.isna().sum().sum()         == 0, "❌ NaN found in y_test!"

print("\n✅ All NaN checks passed.")
print("\n🎯 scale_split.py complete — ready for train_model.py")