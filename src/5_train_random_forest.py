# train_random_forest.py
# PURPOSE: Load pre-split scaled data from scale_split.py, train a
#          Random Forest Regressor, evaluate it, save model + metrics
#          + feature importances for comparison with Linear Regression.
#
# WHY RANDOM FOREST:
#   • Ensemble of decision trees — each tree trained on a random subset
#     of rows (bagging) and features (feature subsampling)
#   • Final prediction = average of all tree predictions (reduces variance)
#   • Handles non-linear relationships that Linear Regression cannot
#   • Built-in feature importance via mean impurity decrease
#   • Does NOT require scaling — but we use scaled data anyway for
#     pipeline consistency (scaling doesn't hurt RF, just adds no benefit)

import pandas as pd
import numpy as np
import joblib
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── PATH SETUP ───────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

X_TRAIN_PATH      = os.path.join(PROJECT_ROOT, "data",   "X_train.csv")
X_TEST_PATH       = os.path.join(PROJECT_ROOT, "data",   "X_test.csv")
Y_TRAIN_PATH      = os.path.join(PROJECT_ROOT, "data",   "y_train.csv")
Y_TEST_PATH       = os.path.join(PROJECT_ROOT, "data",   "y_test.csv")
FEATURE_LIST      = os.path.join(PROJECT_ROOT, "data",   "feature_columns.json")
MODELS_DIR        = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH        = os.path.join(MODELS_DIR,   "random_forest.pkl")
METRICS_PATH      = os.path.join(MODELS_DIR,   "random_forest_metrics.json")
PREDICTIONS_PATH  = os.path.join(PROJECT_ROOT, "data",   "rf_test_predictions.csv")
IMPORTANCE_PATH   = os.path.join(PROJECT_ROOT, "data",   "rf_feature_importance.csv")

os.makedirs(MODELS_DIR, exist_ok=True)


# ── STEP 1: LOAD PRE-SPLIT SCALED DATA ───────────────────────────────────────
# Load outputs of scale_split.py directly — guarantees same split
# and same scaling as Linear Regression for a fair comparison.
X_train = pd.read_csv(X_TRAIN_PATH)
X_test  = pd.read_csv(X_TEST_PATH)
y_train = pd.read_csv(Y_TRAIN_PATH)
y_test  = pd.read_csv(Y_TEST_PATH)

print(f"✅ Loaded pre-split scaled data from scale_split.py")
print(f"   X_train : {X_train.shape}")
print(f"   X_test  : {X_test.shape}")
print(f"   y_train : {y_train.shape}")
print(f"   y_test  : {y_test.shape}")


# ── STEP 2: LOAD & VALIDATE FEATURE COLUMNS ──────────────────────────────────
# Single source of truth — same JSON used by scale_split.py and LR script.
with open(FEATURE_LIST, "r") as f:
    FEATURE_COLS = json.load(f)

missing = [c for c in FEATURE_COLS if c not in X_train.columns]
if missing:
    raise ValueError(
        f"❌ {len(missing)} feature columns missing in X_train:\n{missing}\n"
        f"→ Re-run scale_split.py"
    )

print(f"\n✅ Feature columns verified: {len(FEATURE_COLS)} features")


# ── STEP 3: DEFINE TARGET COLUMNS ────────────────────────────────────────────
# Targets must be NEXT-HOUR shifted values — NOT current-hour values.
# Same targets as Linear Regression for direct side-by-side comparison.
TARGET_COLS = [
    "target_temp",        # next hour temperature      (°C)
    "target_precip",      # next hour precipitation    (mm)
    "target_humidity",    # next hour humidity         (%)
    "target_condition",   # next hour weather condition (0–4)
]

missing_targets = [c for c in TARGET_COLS if c not in y_train.columns]
if missing_targets:
    raise ValueError(
        f"❌ Target columns missing in y_train:\n{missing_targets}\n"
        f"→ Re-run scale_split.py"
    )

print(f"✅ Target columns confirmed: {TARGET_COLS}")


# ── STEP 4: EXTRACT ARRAYS ───────────────────────────────────────────────────
X_tr = X_train[FEATURE_COLS].values
X_te = X_test[FEATURE_COLS].values
y_tr = y_train[TARGET_COLS].values
y_te = y_test[TARGET_COLS].values


# ── STEP 5: TRAIN RANDOM FOREST ──────────────────────────────────────────────
# FIX 1: Removed MultiOutputRegressor wrapper.
#         RandomForestRegressor natively supports multi-output.
#         Wrapping it in MultiOutputRegressor fits a completely SEPARATE
#         forest per target — each forest sees only one target column,
#         losing all cross-target relationships. Native multi-output RF
#         builds trees that consider all targets together.
#
# FIX 2: Tuned hyperparameters for 230k rows:
#         n_estimators=200 + max_depth=25 → ~30-60 min training, severe overfit
#         n_estimators=100 + max_depth=15 → ~3-5 min, good bias-variance balance
#
#   n_estimators  : 100 trees — enough for stable predictions on this dataset
#   max_depth     : 15 — prevents individual trees from memorising training data
#   min_samples_split: 10 — node must have 10+ samples before splitting
#   min_samples_leaf : 4 — each leaf must cover 4+ samples (smooths predictions)
#   max_features  : "sqrt" — each split considers √n_features candidates
#                            (standard RF practice, reduces correlation between trees)
#   random_state  : 42 — reproducibility
#   n_jobs        : -1 — use all CPU cores

print("\n⏳ Training Random Forest...")
print("   Estimated time: 3–6 minutes on 230k rows")
print("   (n_estimators=100, max_depth=15 — balanced for speed + accuracy)\n")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=4,
    max_features="sqrt",
    n_jobs=-1,
    random_state=42
)
model.fit(X_tr, y_tr)

print("✅ Training complete.")


# ── STEP 6: EVALUATE ─────────────────────────────────────────────────────────
# MAE, RMSE, R² for every target — identical structure to LR script
# so evaluate_models.py can load both metrics files and compare directly.
y_pred = model.predict(X_te)

print("\n📊 Random Forest — Evaluation on Test Set")
print("=" * 65)
print(f"{'Target':<20} {'MAE':>10} {'RMSE':>10} {'R²':>10}")
print("-" * 65)

metrics = {}
for i, col in enumerate(TARGET_COLS):
    mae  = mean_absolute_error(y_te[:, i], y_pred[:, i])
    rmse = np.sqrt(mean_squared_error(y_te[:, i], y_pred[:, i]))
    r2   = r2_score(y_te[:, i], y_pred[:, i])

    print(f"{col:<20} {mae:>10.4f} {rmse:>10.4f} {r2:>10.4f}")

    metrics[col] = {
        "MAE":  round(mae,  4),
        "RMSE": round(rmse, 4),
        "R2":   round(r2,   4)
    }

print("=" * 65)

# Overall average metrics
avg_mae  = np.mean([metrics[c]["MAE"]  for c in TARGET_COLS])
avg_rmse = np.mean([metrics[c]["RMSE"] for c in TARGET_COLS])
avg_r2   = np.mean([metrics[c]["R2"]   for c in TARGET_COLS])

print(f"\n📌 Average across all targets:")
print(f"   MAE  : {avg_mae:.4f}")
print(f"   RMSE : {avg_rmse:.4f}")
print(f"   R²   : {avg_r2:.4f}")

metrics["_average"] = {
    "MAE":  round(avg_mae,  4),
    "RMSE": round(avg_rmse, 4),
    "R2":   round(avg_r2,   4)
}


# ── STEP 7: FEATURE IMPORTANCE ───────────────────────────────────────────────
# FIX 3: Feature importance is the biggest advantage RF has over LR.
#         Shows WHICH features drive predictions most — extremely useful
#         for understanding the model and for future feature selection.
#         Importance = mean decrease in impurity across all trees & targets.
#
# For multi-output RF, feature_importances_ is averaged across all targets.
importance_df = pd.DataFrame({
    "feature":    FEATURE_COLS,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False).reset_index(drop=True)

importance_df["importance_pct"] = (
    importance_df["importance"] / importance_df["importance"].sum() * 100
).round(2)

print(f"\n🌲 Top 15 Most Important Features:")
print("-" * 45)
print(f"{'Feature':<25} {'Importance':>10} {'%':>8}")
print("-" * 45)
for _, row in importance_df.head(15).iterrows():
    print(f"{row['feature']:<25} {row['importance']:>10.4f} {row['importance_pct']:>7.2f}%")

importance_df.to_csv(IMPORTANCE_PATH, index=False)
print(f"\n✅ Full feature importance saved → {IMPORTANCE_PATH}")


# ── STEP 8: SAVE METRICS TO JSON ─────────────────────────────────────────────
# evaluate_models.py loads both this file and linear_regression_metrics.json
# to produce side-by-side comparison tables and graphs.
with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=2)

print(f"✅ Metrics saved → {METRICS_PATH}")


# ── STEP 9: SAVE TEST PREDICTIONS TO CSV ─────────────────────────────────────
# Graphing scripts load this to plot predicted vs actual without
# re-running the model (RF inference on 46k rows takes ~30 seconds).
pred_df   = pd.DataFrame(y_pred, columns=[f"pred_{c}"   for c in TARGET_COLS])
actual_df = pd.DataFrame(y_te,   columns=[f"actual_{c}" for c in TARGET_COLS])
results_df = pd.concat([actual_df, pred_df], axis=1)
results_df.to_csv(PREDICTIONS_PATH, index=False)

print(f"✅ Test predictions saved → {PREDICTIONS_PATH}")


# ── STEP 10: SAVE MODEL ──────────────────────────────────────────────────────
joblib.dump(model, MODEL_PATH)
print(f"✅ Model saved → {MODEL_PATH}")


# ── STEP 11: SANITY CHECK ────────────────────────────────────────────────────
print(f"\n📋 Sample predictions vs actuals (first 5 rows):")
print(f"   {'Target':<20} {'Actual':>10} {'Predicted':>10} {'Error':>10}")
print("-" * 55)
for i in range(min(5, len(y_te))):
    for j, col in enumerate(TARGET_COLS):
        actual = y_te[i, j]
        pred   = y_pred[i, j]
        err    = abs(actual - pred)
        print(f"   {col:<20} {actual:>10.3f} {pred:>10.3f} {err:>10.3f}")
    print("   " + "-" * 52)

print("\n🎯 train_random_forest.py complete — ready for evaluate_models.py")