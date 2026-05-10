# train_linear_regression.py
# PURPOSE: Load pre-split scaled data from scale_split.py, train a
#          Multiple Linear Regression model (one per target via
#          MultiOutputRegressor), evaluate it, and save model + metrics.
#          Mathematically grounded in multivariable calculus:
#          each target = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
#          minimized via ∂J/∂βᵢ = 0 → Normal Equation: β = (XᵀX)⁻¹Xᵀy

import pandas as pd
import numpy as np
import joblib
import os
import json
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── PATH SETUP ───────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

X_TRAIN_PATH     = os.path.join(PROJECT_ROOT, "data",   "X_train.csv")
X_TEST_PATH      = os.path.join(PROJECT_ROOT, "data",   "X_test.csv")
Y_TRAIN_PATH     = os.path.join(PROJECT_ROOT, "data",   "y_train.csv")
Y_TEST_PATH      = os.path.join(PROJECT_ROOT, "data",   "y_test.csv")
FEATURE_LIST     = os.path.join(PROJECT_ROOT, "data",   "feature_columns.json")
MODELS_DIR       = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH       = os.path.join(MODELS_DIR,   "linear_regression.pkl")
METRICS_PATH     = os.path.join(MODELS_DIR,   "linear_regression_metrics.json")
PREDICTIONS_PATH = os.path.join(PROJECT_ROOT, "data",   "lr_test_predictions.csv")

os.makedirs(MODELS_DIR, exist_ok=True)


# ── STEP 1: LOAD PRE-SPLIT SCALED DATA ───────────────────────────────────────
# Load the outputs of scale_split.py directly.
# This ensures the model trains on the same scaled data that the
# live prediction pipeline will use — no rescaling inconsistency.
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
# Load feature list from JSON — single source of truth across all scripts.
# Guarantees this script uses the exact same features as scale_split.py
# and the live prediction pipeline.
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
# Targets are NEXT-HOUR shifted values (target_*), NOT current-hour values.
# Using current-hour values as targets = data leakage (trivial identity mapping).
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


# ── STEP 5: TRAIN MULTIPLE LINEAR REGRESSION ─────────────────────────────────
# MultiOutputRegressor fits one separate LinearRegression per target variable.
# This models each target as its own linear function of ALL input features:
#
#   target_temp      = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
#   target_precip    = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
#   target_humidity  = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
#   target_condition = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
#
# This is Multiple Regression (many input features → one output) applied
# independently per target — directly tied to multivariable calculus:
#   • Cost function J(β) is a scalar function of an n-dimensional vector
#   • Minimization uses ∂J/∂βᵢ = 0 for each coefficient (partial derivatives)
#   • Closed-form solution is the Normal Equation: β = (XᵀX)⁻¹Xᵀy
#   • Gradient ∇J(β) is a vector in ℝⁿ — pure multivariable calculus
#   • n_jobs=-1 fits each target's regression in parallel (same math, diff y)

print("\n⏳ Training Multiple Linear Regression (MultiOutputRegressor)...")

model = MultiOutputRegressor(
    LinearRegression(n_jobs=-1),
    n_jobs=-1    # fits each target's model in parallel
)
model.fit(X_tr, y_tr)

# Inspect coefficient vectors — each is an ℝⁿ gradient vector (∇J per target)
print("\n📐 Coefficient shapes (one β vector per target):")
for col, estimator in zip(TARGET_COLS, model.estimators_):
    coef_min = estimator.coef_.min()
    coef_max = estimator.coef_.max()
    print(f"   {col:<20} → coef shape: {estimator.coef_.shape} "
          f"| intercept: {estimator.intercept_:>8.4f} "
          f"| coef range: [{coef_min:.4f}, {coef_max:.4f}]")

print("✅ Training complete.")


# ── STEP 6: EVALUATE ─────────────────────────────────────────────────────────
# Evaluate on test set using MAE, RMSE, and R² — all three required by spec.
# RMSE penalises large errors more than MAE — important for temperature spikes.
# R² measures how much variance the model explains (1.0 = perfect, 0 = baseline).
y_pred = model.predict(X_te)

print("\n📊 Multiple Linear Regression — Evaluation on Test Set")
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

# Overall average metrics across all targets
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


# ── STEP 7: SAVE METRICS TO JSON ─────────────────────────────────────────────
# evaluate_models.py loads this file to compare LR vs Decision Tree.
with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n✅ Metrics saved → {METRICS_PATH}")


# ── STEP 8: SAVE TEST PREDICTIONS TO CSV ─────────────────────────────────────
# Graphing/evaluation scripts load this to plot predicted vs actual
# without re-running the model.
pred_df   = pd.DataFrame(y_pred, columns=[f"pred_{c}"   for c in TARGET_COLS])
actual_df = pd.DataFrame(y_te,   columns=[f"actual_{c}" for c in TARGET_COLS])
results_df = pd.concat([actual_df, pred_df], axis=1)
results_df.to_csv(PREDICTIONS_PATH, index=False)

print(f"✅ Test predictions saved → {PREDICTIONS_PATH}")


# ── STEP 9: SAVE MODEL ───────────────────────────────────────────────────────
joblib.dump(model, MODEL_PATH)
print(f"✅ Model saved → {MODEL_PATH}")


# ── STEP 10: SANITY CHECK ────────────────────────────────────────────────────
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

print("\n🎯 train_linear_regression.py complete — ready for train_decision_tree.py")