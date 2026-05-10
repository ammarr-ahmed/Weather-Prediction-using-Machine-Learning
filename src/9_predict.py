# predict.py
# PURPOSE: Load live_ready.csv (output of fetch_live_data.py),
#          run iterative 72-hour forecast using both models,
#          print formatted table, and save predictions to CSV.
#
# FORECAST METHOD: Rolling one-step-ahead prediction
#   At each hour step:
#     1. Build input feature row from current known state
#     2. Predict next hour's values with both models
#     3. Average the two predictions
#     4. Update ALL state variables (lags, rolling stats, condition)
#     5. Repeat for next hour

import pandas as pd
import numpy as np
import joblib
import json
import os
import warnings
from collections import deque

# FIX 1: Suppress the feature name warnings globally.
#         Caused by models trained on numpy arrays (.values) but receiving
#         DataFrames at prediction time. Suppressed here — permanent fix
#         is to retrain models without .values (see train scripts).
warnings.filterwarnings("ignore", message="X has feature names")

# ── PATH SETUP ───────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

LIVE_READY_PATH  = os.path.join(PROJECT_ROOT, "data",   "live_ready.csv")
LIVE_RAW_PATH    = os.path.join(PROJECT_ROOT, "data",   "live_raw.csv")
FEATURE_LIST     = os.path.join(PROJECT_ROOT, "data",   "feature_columns.json")
SCALER_PATH      = os.path.join(PROJECT_ROOT, "models", "scaler.pkl")
LR_MODEL_PATH    = os.path.join(PROJECT_ROOT, "models", "linear_regression.pkl")
RF_MODEL_PATH    = os.path.join(PROJECT_ROOT, "models", "random_forest.pkl")
PREDICTIONS_PATH = os.path.join(PROJECT_ROOT, "data",   "predictions.csv")


# ── STEP 1: LOAD LIVE READY DATA ─────────────────────────────────────────────
df = pd.read_csv(LIVE_READY_PATH)
df["time"] = pd.to_datetime(df["time"])
df.sort_values("time", inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"✅ Loaded live_ready.csv → {len(df)} rows")
print(f"   Date range: {df['time'].min()} → {df['time'].max()}")


# ── STEP 2: LOAD FEATURE COLUMNS ─────────────────────────────────────────────
with open(FEATURE_LIST, "r") as f:
    FEATURE_COLS = json.load(f)

missing = [c for c in FEATURE_COLS if c not in df.columns]
if missing:
    raise ValueError(
        f"❌ {len(missing)} feature columns missing in live_ready.csv:\n"
        f"   {missing}\n"
        f"   → Re-run fetch_live_data.py"
    )
print(f"✅ All {len(FEATURE_COLS)} feature columns verified")


# ── STEP 3: LOAD MODELS + SCALER ─────────────────────────────────────────────
rf_model = joblib.load(RF_MODEL_PATH)
lr_model = joblib.load(LR_MODEL_PATH)
scaler   = joblib.load(SCALER_PATH)

print("✅ Both models and scaler loaded")


# ── STEP 4: TARGET + CONDITION DEFINITIONS ───────────────────────────────────
TARGET_COLS = [
    "target_temp",        # index 0
    "target_precip",      # index 1
    "target_humidity",    # index 2
    "target_condition",   # index 3
]

CONDITION_LABELS = {
    0: ("☀️  Clear",       "Clear"),
    1: ("☁️  Cloudy",      "Cloudy"),
    2: ("🌧️  Rainy",       "Rainy"),
    3: ("🌫️  Humid/Foggy", "Humid/Foggy"),
    4: ("💨  Windy",       "Windy"),
}

# FIX 2: Condition → cloud cover and wind speed lookup table.
#         Replaces frozen rolling mean approximation with
#         meteorologically consistent values per condition type.
CONDITION_TO_CLOUD = {0: 5.0,  1: 75.0, 2: 85.0, 3: 60.0, 4: 30.0}
CONDITION_TO_WIND  = {0: 8.0,  1: 12.0, 2: 18.0, 3: 5.0,  4: 35.0}


# ── STEP 5: BUILD INITIAL STATE ───────────────────────────────────────────────
RAW_COLS    = ["temperature", "humidity", "precipitation",
               "pressure", "cloud_cover", "wind_speed",
               "dew_point", "weather_condition"]
HISTORY_LEN = 24

has_raw_cols = all(f"raw_{c}" in df.columns for c in RAW_COLS)

def derive_condition(row):
    """Identical rule to prepare_data.py and fetch_live_data.py."""
    if row["precipitation"] >= 1.0:
        return 2
    elif (row["humidity"] >= 85 and
          row["wind_speed"] <= 5 and
          abs(row["temperature"] - row["dew_point"]) <= 2):
        return 3
    elif row["wind_speed"] >= 30:
        return 4
    elif row["cloud_cover"] >= 70:
        return 1
    else:
        return 0

if has_raw_cols:
    def get_raw(col):
        return df[f"raw_{col}"].iloc[-1]

    history   = {}
    hist_rows = min(HISTORY_LEN, len(df))
    for col in RAW_COLS:
        history[col] = deque(
            df[f"raw_{col}"].iloc[-hist_rows:].tolist(),
            maxlen=HISTORY_LEN
        )
    print("✅ Raw state loaded from live_ready.csv (raw_* columns)")

else:
    print(f"⚠️  raw_* columns not found — falling back to {LIVE_RAW_PATH}")

    if not os.path.exists(LIVE_RAW_PATH):
        raise FileNotFoundError(
            f"❌ Neither raw_* columns in live_ready.csv nor {LIVE_RAW_PATH} found.\n"
            f"   → Re-run fetch_live_data.py"
        )

    raw_df = pd.read_csv(LIVE_RAW_PATH)
    raw_df["time"] = pd.to_datetime(raw_df["time"])
    raw_df.sort_values("time", inplace=True)
    raw_df.reset_index(drop=True, inplace=True)
    raw_df["weather_condition"] = raw_df.apply(derive_condition, axis=1)

    def get_raw(col):
        return raw_df[col].iloc[-1]

    history   = {}
    hist_rows = min(HISTORY_LEN, len(raw_df))
    for col in RAW_COLS:
        history[col] = deque(
            raw_df[col].iloc[-hist_rows:].tolist(),
            maxlen=HISTORY_LEN
        )
    print(f"✅ Raw state loaded from live_raw.csv ({hist_rows} rows seeded)")

state     = {col: list(history[col])[-1] for col in RAW_COLS}
last_time = df["time"].iloc[-1]

print(f"\n✅ Initial state at: {last_time}")
print(f"   Temperature : {state['temperature']:.1f}°C")
print(f"   Humidity    : {state['humidity']:.1f}%")
print(f"   Pressure    : {state['pressure']:.1f} hPa")
print(f"   Condition   : "
      f"{CONDITION_LABELS[int(state['weather_condition'])][0]}")


# ── STEP 6: HELPER — BUILD FEATURE ROW FROM HISTORY ──────────────────────────
def build_feature_row(history: dict, next_time: pd.Timestamp) -> pd.DataFrame:
    """Reconstruct all features from rolling history deque each step."""

    def lag(var, n):
        h = list(history[var])
        return h[-n] if n <= len(h) else h[0]

    def roll_mean(var, n):
        h = list(history[var])[-n:]
        return float(np.mean(h)) if h else 0.0

    def roll_std(var, n):
        h = list(history[var])[-n:]
        return float(np.std(h)) if len(h) > 1 else 0.0

    def roll_sum(var, n):
        h = list(history[var])[-n:]
        return float(np.sum(h)) if h else 0.0

    row = {
        # ── Base features ────────────────────────────────────────────────
        "temperature":       lag("temperature",   1),
        "humidity":          lag("humidity",      1),
        "precipitation":     lag("precipitation", 1),
        "pressure":          lag("pressure",      1),
        "cloud_cover":       lag("cloud_cover",   1),
        "wind_speed":        lag("wind_speed",    1),
        "dew_point":         lag("dew_point",     1),
        "weather_condition": lag("weather_condition", 1),

        # ── Temperature lags ─────────────────────────────────────────────
        "temp_1h_ago":   lag("temperature", 1),
        "temp_3h_ago":   lag("temperature", 3),
        "temp_6h_ago":   lag("temperature", 6),
        "temp_24h_ago":  lag("temperature", 24),

        # ── Humidity lags ────────────────────────────────────────────────
        "humidity_1h_ago":  lag("humidity", 1),
        "humidity_6h_ago":  lag("humidity", 6),
        "humidity_24h_ago": lag("humidity", 24),

        # ── Pressure lags ────────────────────────────────────────────────
        "pressure_1h_ago":  lag("pressure", 1),
        "pressure_24h_ago": lag("pressure", 24),

        # ── Wind lags ────────────────────────────────────────────────────
        "wind_1h_ago":   lag("wind_speed", 1),
        "wind_3h_ago":   lag("wind_speed", 3),
        "wind_24h_ago":  lag("wind_speed", 24),

        # ── Cloud lags ───────────────────────────────────────────────────
        "cloud_1h_ago":  lag("cloud_cover", 1),
        "cloud_6h_ago":  lag("cloud_cover", 6),
        "cloud_24h_ago": lag("cloud_cover", 24),

        # ── Dew point lags ───────────────────────────────────────────────
        "dew_1h_ago":    lag("dew_point", 1),
        "dew_6h_ago":    lag("dew_point", 6),
        "dew_24h_ago":   lag("dew_point", 24),

        # ── Precipitation lags ───────────────────────────────────────────
        "precip_1h_ago":  lag("precipitation", 1),
        "precip_6h_ago":  lag("precipitation", 6),
        "precip_24h_ago": lag("precipitation", 24),

        # ── Condition lags ───────────────────────────────────────────────
        "condition_1h_ago":  lag("weather_condition", 1),
        "condition_6h_ago":  lag("weather_condition", 6),
        "condition_24h_ago": lag("weather_condition", 24),

        # ── Rolling temperature ──────────────────────────────────────────
        "temp_roll_mean_3h":  roll_mean("temperature", 3),
        "temp_roll_mean_6h":  roll_mean("temperature", 6),
        "temp_roll_mean_24h": roll_mean("temperature", 24),
        "temp_roll_std_6h":   roll_std("temperature",  6),
        "temp_roll_std_24h":  roll_std("temperature",  24),

        # ── Rolling humidity ─────────────────────────────────────────────
        "humidity_roll_mean_6h":  roll_mean("humidity", 6),
        "humidity_roll_mean_24h": roll_mean("humidity", 24),

        # ── Rolling pressure ─────────────────────────────────────────────
        "pressure_roll_mean_6h":  roll_mean("pressure", 6),
        "pressure_roll_mean_24h": roll_mean("pressure", 24),
        "pressure_roll_std_6h":   roll_std("pressure",  6),

        # ── Rolling precipitation ────────────────────────────────────────
        "precip_roll_sum_6h":  roll_sum("precipitation", 6),
        "precip_roll_sum_24h": roll_sum("precipitation", 24),

        # ── Rolling wind ─────────────────────────────────────────────────
        "wind_roll_mean_6h":  roll_mean("wind_speed", 6),
        "wind_roll_mean_24h": roll_mean("wind_speed", 24),

        # ── Cyclic time features ─────────────────────────────────────────
        "hour_sin":  np.sin(2 * np.pi * next_time.hour      / 24),
        "hour_cos":  np.cos(2 * np.pi * next_time.hour      / 24),
        "month_sin": np.sin(2 * np.pi * next_time.month     / 12),
        "month_cos": np.cos(2 * np.pi * next_time.month     / 12),
        "day_sin":   np.sin(2 * np.pi * next_time.dayofweek / 7),
        "day_cos":   np.cos(2 * np.pi * next_time.dayofweek / 7),

        # ── Raw time features ────────────────────────────────────────────
        "hour":  next_time.hour,
        "month": next_time.month,
        "day":   next_time.day,
        "year":  next_time.year,
    }

    # Build DataFrame in exact feature order then scale
    X_raw    = pd.DataFrame([row])[FEATURE_COLS]
    X_scaled = scaler.transform(X_raw)
    return pd.DataFrame(X_scaled, columns=FEATURE_COLS)


# ── STEP 7: ITERATIVE 72-HOUR FORECAST ───────────────────────────────────────
print("\n⏳ Running 72-hour iterative forecast...")
print("   Method : rolling one-step-ahead prediction")
print("   Models : Random Forest + Multiple Linear Regression (averaged)\n")

future_predictions = []

for i in range(72):
    next_time = last_time + pd.Timedelta(hours=i + 1)

    # Build scaled feature row from current history
    X = build_feature_row(history, next_time)

    # Predict with both models — output shape: (4,)
    rf_pred  = rf_model.predict(X)[0]
    lr_pred  = lr_model.predict(X)[0]
    avg_pred = (rf_pred + lr_pred) / 2.0

    # Extract and bound predictions
    pred_temp      = float(avg_pred[0])
    pred_precip    = float(max(0.0, avg_pred[1]))
    pred_humidity  = float(np.clip(avg_pred[2], 0, 100))
    pred_condition = int(np.clip(round(avg_pred[3]), 0, 4))

    rf_temp = float(rf_pred[0])
    lr_temp = float(lr_pred[0])

    # FIX 3: Override condition using predicted precipitation.
    #         Model can predict Clear while also predicting rain > 0 —
    #         these are trained independently and can contradict each other.
    #         Precipitation value is more reliable, so use it to correct
    #         the condition label for a consistent forecast output.
    if pred_precip >= 1.0:
        pred_condition = 2   # Rainy
    elif pred_precip >= 0.3:
        pred_condition = 1   # Cloudy (light rain likely)
    # else keep model's pred_condition as-is

    # FIX 4: Derive cloud_cover and wind_speed from condition.
    #         Replaces frozen rolling mean that never changed across 72 steps.
    #         Each condition maps to a physically consistent cloud/wind value.
    pred_cloud = CONDITION_TO_CLOUD.get(pred_condition, 10.0)
    pred_wind  = CONDITION_TO_WIND.get(pred_condition, 10.0)

    # Dew point approximation: Magnus formula simplification
    # Td ≈ T - ((100 - RH) / 5)
    pred_dew = float(pred_temp - ((100 - pred_humidity) / 5))

    condition_emoji, condition_label = CONDITION_LABELS.get(
        pred_condition, ("❓", "Unknown")
    )

    future_predictions.append({
        "time":            next_time,
        "temperature_RF":  round(rf_temp,       1),
        "temperature_LR":  round(lr_temp,       1),
        "temperature_AVG": round(pred_temp,     1),
        "humidity":        round(pred_humidity,  1),
        "precipitation":   round(pred_precip,    2),
        "cloud_cover":     round(pred_cloud,     1),
        "wind_speed":      round(pred_wind,      1),
        "dew_point":       round(pred_dew,       1),
        "condition_code":  pred_condition,
        "condition":       condition_emoji,
    })

    # ── UPDATE HISTORY BUFFER ─────────────────────────────────────────────
    # Push predicted values into deque — oldest drops automatically.
    # Correctly rolls ALL lags and rolling stats forward each step.
    history["temperature"].append(pred_temp)
    history["humidity"].append(pred_humidity)
    history["precipitation"].append(pred_precip)
    history["pressure"].append(
        float(np.mean(list(history["pressure"])[-3:]))
    )
    history["cloud_cover"].append(pred_cloud)
    history["wind_speed"].append(pred_wind)
    history["dew_point"].append(pred_dew)
    history["weather_condition"].append(float(pred_condition))

    if (i + 1) % 24 == 0:
        print(f"   ✅ Hour {i+1:>2}/72 — "
              f"{next_time.strftime('%Y-%m-%d %H:00')} | "
              f"Temp: {pred_temp:.1f}°C | "
              f"Condition: {condition_label}")


# ── STEP 8: BUILD RESULTS DATAFRAME ──────────────────────────────────────────
results = pd.DataFrame(future_predictions)
results["date"] = pd.to_datetime(results["time"]).dt.strftime("%Y-%m-%d")
results["hour"] = pd.to_datetime(results["time"]).dt.strftime("%H:00")


# ── STEP 9: PRINT FORECAST TABLE ─────────────────────────────────────────────
print("\n" + "=" * 115)
print("                          LAHORE WEATHER FORECAST — NEXT 3 DAYS")
print("=" * 115)
print(f"{'Date':<12} {'Hour':<7} {'T(RF)':>7} {'T(LR)':>7} "
      f"{'T(AVG)':>7} {'Humidity':>9} {'Rain':>8} "
      f"{'Cloud':>7} {'Wind':>9} {'Dew':>7}  Condition")
print("-" * 115)

prev_date = None
for _, row in results.iterrows():
    if row["date"] != prev_date:
        if prev_date is not None:
            print("-" * 115)
        prev_date = row["date"]
    print(
        f"{row['date']:<12} "
        f"{row['hour']:<7} "
        f"{row['temperature_RF']:>5.1f}°C "
        f"{row['temperature_LR']:>5.1f}°C "
        f"{row['temperature_AVG']:>5.1f}°C "
        f"{row['humidity']:>8.1f}% "
        f"{row['precipitation']:>7.2f}mm "
        f"{row['cloud_cover']:>6.1f}% "
        f"{row['wind_speed']:>7.1f}km/h "
        f"{row['dew_point']:>6.1f}°C  "
        f"{row['condition']}"
    )

print("=" * 115)


# ── STEP 10: DAILY SUMMARY ────────────────────────────────────────────────────
print("\n📅 DAILY SUMMARY:")
print("=" * 65)
print(f"{'Date':<13} {'Min°C':>7} {'Max°C':>7} {'Avg°C':>7} "
      f"{'Rain':>8} {'Condition':>15}")
print("-" * 65)

for date, group in results.groupby("date"):
    min_t  = group["temperature_AVG"].min()
    max_t  = group["temperature_AVG"].max()
    avg_t  = group["temperature_AVG"].mean()
    rain   = group["precipitation"].sum()
    common = group["condition_code"].mode()[0]
    cond   = CONDITION_LABELS.get(int(common), ("❓", "Unknown"))[0]
    print(f"{date:<13} {min_t:>6.1f}° {max_t:>6.1f}° "
          f"{avg_t:>6.1f}° {rain:>7.2f}mm  {cond}")

print("=" * 65)


# ── STEP 11: SAVE PREDICTIONS ─────────────────────────────────────────────────
save_cols = [
    "time", "date", "hour",
    "temperature_RF", "temperature_LR", "temperature_AVG",
    "humidity", "precipitation", "cloud_cover",
    "wind_speed", "dew_point", "condition_code", "condition"
]
results[save_cols].to_csv(PREDICTIONS_PATH, index=False)

print(f"\n✅ Predictions saved → {PREDICTIONS_PATH}")
print(f"   From : {results['date'].iloc[0]}  00:00")
print(f"   To   : {results['date'].iloc[-1]}  23:00")
print(f"   Rows : {len(results)} (72 hours = 3 days)")
print("\n🎯 predict.py complete — full pipeline finished!")