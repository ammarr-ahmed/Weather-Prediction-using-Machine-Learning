# evaluate_models.py
# PURPOSE: Load saved predictions + metrics from both models,
#          generate comparison graphs, and produce a final verdict
#          on which model performs better and why.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import json
import os

# ── PATH SETUP ───────────────────────────────────────────────────────────────
# FIX 1: Replaced fragile os.chdir() with explicit root-relative paths.
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Inputs — saved by train_*.py scripts
LR_PREDICTIONS  = os.path.join(PROJECT_ROOT, "data",   "lr_test_predictions.csv")
RF_PREDICTIONS  = os.path.join(PROJECT_ROOT, "data",   "rf_test_predictions.csv")
LR_METRICS      = os.path.join(PROJECT_ROOT, "models", "linear_regression_metrics.json")
RF_METRICS      = os.path.join(PROJECT_ROOT, "models", "random_forest_metrics.json")
TEST_TIMES      = os.path.join(PROJECT_ROOT, "data",   "test_times.csv")
RF_IMPORTANCE   = os.path.join(PROJECT_ROOT, "data",   "rf_feature_importance.csv")

# Outputs
GRAPHS_DIR      = os.path.join(PROJECT_ROOT, "graphs")
os.makedirs(GRAPHS_DIR, exist_ok=True)


# ── STEP 1: LOAD SAVED PREDICTIONS ───────────────────────────────────────────
# FIX 2: Load pre-saved predictions instead of re-running inference.
#         Old code reloaded raw unscaled data and re-split it, meaning
#         models trained on SCALED data were evaluated on UNSCALED data.
#         This makes both MAE and R² values completely invalid.
lr_results = pd.read_csv(LR_PREDICTIONS)
rf_results = pd.read_csv(RF_PREDICTIONS)
test_times = pd.read_csv(TEST_TIMES)
test_times["time"] = pd.to_datetime(test_times["time"])

print(f"✅ Loaded LR predictions  : {lr_results.shape}")
print(f"✅ Loaded RF predictions  : {rf_results.shape}")
print(f"✅ Loaded test timestamps : {len(test_times)} rows")


# ── STEP 2: LOAD SAVED METRICS ───────────────────────────────────────────────
# FIX 3: Load pre-computed metrics from JSON instead of recomputing.
#         Guarantees evaluation uses exact same numbers as training scripts.
with open(LR_METRICS, "r") as f:
    lr_metrics = json.load(f)
with open(RF_METRICS, "r") as f:
    rf_metrics = json.load(f)

print(f"\n✅ Loaded LR metrics from: {LR_METRICS}")
print(f"✅ Loaded RF metrics from: {RF_METRICS}")


# ── STEP 3: TARGET COLUMNS ───────────────────────────────────────────────────
# FIX 4: Must match target_* columns used in training scripts.
TARGET_COLS = [
    "target_temp",
    "target_precip",
    "target_humidity",
    "target_condition",
]

TARGET_LABELS = {
    "target_temp":      "Temperature (°C)",
    "target_precip":    "Precipitation (mm)",
    "target_humidity":  "Humidity (%)",
    "target_condition": "Weather Condition",
}


# ── STEP 4: COMPARISON TABLE ─────────────────────────────────────────────────
# FIX 5: Added RMSE column — required by project spec.
# FIX 6: Winner decided by combined MAE + RMSE + R² score, not MAE alone.
#         A model could win on MAE but lose badly on RMSE (large error spikes).

lr_mae_list  = []
rf_mae_list  = []
lr_rmse_list = []
rf_rmse_list = []
lr_r2_list   = []
rf_r2_list   = []
winners      = []

print("\n" + "=" * 80)
print("              MODEL COMPARISON — ALL TARGETS")
print("=" * 80)
print(f"{'Target':<22} {'LR MAE':>8} {'RF MAE':>8} "
      f"{'LR RMSE':>8} {'RF RMSE':>8} "
      f"{'LR R²':>7} {'RF R²':>7}  {'Winner':>14}")
print("-" * 80)

for col in TARGET_COLS:
    lm  = lr_metrics[col]["MAE"]
    rm  = rf_metrics[col]["MAE"]
    lr_ = lr_metrics[col]["RMSE"]
    rr_ = rf_metrics[col]["RMSE"]
    lr2 = lr_metrics[col]["R2"]
    rr2 = rf_metrics[col]["R2"]

    lr_mae_list.append(lm);   rf_mae_list.append(rm)
    lr_rmse_list.append(lr_); rf_rmse_list.append(rr_)
    lr_r2_list.append(lr2);   rf_r2_list.append(rr2)

    # Score 1 point per metric won (MAE lower, RMSE lower, R² higher)
    rf_score = (rm < lm) + (rr_ < lr_) + (rr2 > lr2)
    lr_score = (lm < rm) + (lr_ < rr_) + (lr2 > rr2)
    if rf_score > lr_score:
        winner = "Random Forest ✅"
    elif lr_score > rf_score:
        winner = "Linear Reg ✅"
    else:
        winner = "Tie 🤝"
    winners.append(winner)

    print(f"{col:<22} {lm:>8.4f} {rm:>8.4f} "
          f"{lr_:>8.4f} {rr_:>8.4f} "
          f"{lr2:>7.4f} {rr2:>7.4f}  {winner}")

print("=" * 80)

# Averages row
print(f"{'AVERAGE':<22} "
      f"{np.mean(lr_mae_list):>8.4f} {np.mean(rf_mae_list):>8.4f} "
      f"{np.mean(lr_rmse_list):>8.4f} {np.mean(rf_rmse_list):>8.4f} "
      f"{np.mean(lr_r2_list):>7.4f} {np.mean(rf_r2_list):>7.4f}")
print("=" * 80)

rf_wins  = sum(1 for w in winners if "Random" in w)
lr_wins  = sum(1 for w in winners if "Linear" in w)
tie_wins = sum(1 for w in winners if "Tie" in w)

print(f"\n🏆 SCORE:  Random Forest {rf_wins}/{len(TARGET_COLS)}  |  "
      f"Linear Regression {lr_wins}/{len(TARGET_COLS)}")
if tie_wins:
    print(f"           Ties {tie_wins}/{len(TARGET_COLS)}")


# ── STEP 5: FINAL VERDICT ────────────────────────────────────────────────────
# FIX 8: Spec requires clearly stating which model is better and WHY.
print("\n" + "=" * 80)
print("📋 FINAL VERDICT")
print("=" * 80)

avg_lr_mae  = np.mean(lr_mae_list)
avg_rf_mae  = np.mean(rf_mae_list)
avg_lr_rmse = np.mean(lr_rmse_list)
avg_rf_rmse = np.mean(rf_rmse_list)
avg_lr_r2   = np.mean(lr_r2_list)
avg_rf_r2   = np.mean(rf_r2_list)

if rf_wins > lr_wins:
    winner_name = "Random Forest"
elif lr_wins > rf_wins:
    winner_name = "Linear Regression"
else:
    # Tie-breaker by aggregate metrics
    if avg_rf_rmse < avg_lr_rmse:
        winner_name = "Random Forest"
    elif avg_lr_rmse < avg_rf_rmse:
        winner_name = "Linear Regression"
    elif avg_rf_mae < avg_lr_mae:
        winner_name = "Random Forest"
    elif avg_lr_mae < avg_rf_mae:
        winner_name = "Linear Regression"
    elif avg_rf_r2 > avg_lr_r2:
        winner_name = "Random Forest"
    else:
        winner_name = "Linear Regression"

if winner_name == "Random Forest":
    print(f"""
✅ WINNER: Random Forest

WHY:
  • Average MAE  : RF {avg_rf_mae:.4f}  vs  LR {avg_lr_mae:.4f}
  • Average RMSE : RF {avg_rf_rmse:.4f}  vs  LR {avg_lr_rmse:.4f}
  • Average R²   : RF {avg_rf_r2:.4f}  vs  LR {avg_lr_r2:.4f}

REASON (technical):
  • Weather patterns are NON-LINEAR (e.g. temperature does not rise
    proportionally with humidity — it interacts with pressure, dew point, etc.)
  • Linear Regression assumes a flat hyperplane in feature space — it cannot
    capture these interactions without manual polynomial feature engineering.
  • Random Forest builds hundreds of decision trees, each learning different
    non-linear partitions of the feature space, then averages their predictions.
  • This ensemble approach naturally handles interaction effects, outliers,
    and seasonal non-linearities that LR misses entirely.

WHEN LINEAR REGRESSION STILL WINS:
  • Interpretability — LR gives exact β coefficients (∂y/∂xᵢ per feature)
  • Speed — LR trains in seconds vs minutes for RF
  • Low-data scenarios — RF needs more data to build reliable trees
""")
else:
    print(f"""
✅ WINNER: Linear Regression

WHY:
  • Average MAE  : LR {avg_lr_mae:.4f}  vs  RF {avg_rf_mae:.4f}
  • Average RMSE : LR {avg_lr_rmse:.4f}  vs  RF {avg_rf_rmse:.4f}
  • Average R²   : LR {avg_lr_r2:.4f}  vs  RF {avg_rf_r2:.4f}

REASON (technical):
  • With 52 engineered features (lags, rolling stats, cyclic time),
    the relationships may already be sufficiently linearised.
  • Lag features like temp_1h_ago, temp_24h_ago capture the dominant
    autocorrelation structure — which is inherently linear.
  • RF may be underperforming due to the 15-level depth cap limiting
    its ability to model fine-grained patterns in 230k rows.
""")

print("=" * 80)


# ── STEP 6: GRAPH 1 — MAE COMPARISON ─────────────────────────────────────────
x     = np.arange(len(TARGET_COLS))
labels = [TARGET_LABELS[c] for c in TARGET_COLS]
width = 0.35

fig, ax = plt.subplots(figsize=(13, 5))
b1 = ax.bar(x - width/2, lr_mae_list, width,
            label="Linear Regression", color="royalblue", alpha=0.85)
b2 = ax.bar(x + width/2, rf_mae_list, width,
            label="Random Forest",     color="seagreen",  alpha=0.85)

for bar in b1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{bar.get_height():.3f}", ha="center", fontsize=8,
            fontweight="bold", color="royalblue")
for bar in b2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{bar.get_height():.3f}", ha="center", fontsize=8,
            fontweight="bold", color="seagreen")

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=10)
ax.set_title("MAE Comparison — All Targets (Lower is Better)", fontsize=13)
ax.set_ylabel("Mean Absolute Error")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "mae_comparison.png"), dpi=150)
plt.close()
print("✅ Graph 1 saved → graphs/mae_comparison.png")


# ── STEP 7: GRAPH 2 — RMSE COMPARISON ────────────────────────────────────────
# FIX 9: RMSE graph was completely missing — added as required by spec.
fig, ax = plt.subplots(figsize=(13, 5))
b3 = ax.bar(x - width/2, lr_rmse_list, width,
            label="Linear Regression", color="royalblue", alpha=0.85)
b4 = ax.bar(x + width/2, rf_rmse_list, width,
            label="Random Forest",     color="seagreen",  alpha=0.85)

for bar in b3:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{bar.get_height():.3f}", ha="center", fontsize=8,
            fontweight="bold", color="royalblue")
for bar in b4:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{bar.get_height():.3f}", ha="center", fontsize=8,
            fontweight="bold", color="seagreen")

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=10)
ax.set_title("RMSE Comparison — All Targets (Lower is Better)", fontsize=13)
ax.set_ylabel("Root Mean Squared Error")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "rmse_comparison.png"), dpi=150)
plt.close()
print("✅ Graph 2 saved → graphs/rmse_comparison.png")


# ── STEP 8: GRAPH 3 — R² COMPARISON ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 5))
b5 = ax.bar(x - width/2, lr_r2_list, width,
            label="Linear Regression", color="royalblue", alpha=0.85)
b6 = ax.bar(x + width/2, rf_r2_list, width,
            label="Random Forest",     color="seagreen",  alpha=0.85)

for bar in b5:
    ypos = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2,
            ypos + (0.005 if ypos >= 0 else -0.02),
            f"{ypos:.3f}", ha="center", fontsize=8,
            fontweight="bold", color="royalblue")
for bar in b6:
    ypos = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2,
            ypos + (0.005 if ypos >= 0 else -0.02),
            f"{ypos:.3f}", ha="center", fontsize=8,
            fontweight="bold", color="seagreen")

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=10)
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_title("R² Score Comparison — All Targets (Higher is Better)", fontsize=13)
ax.set_ylabel("R² Score")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "r2_comparison.png"), dpi=150)
plt.close()
print("✅ Graph 3 saved → graphs/r2_comparison.png")


# ── STEP 9: GRAPH 4 — ACTUAL vs PREDICTED (with real timestamps) ─────────────
# FIX 10: X-axis now shows real dates instead of row index numbers.
PLOT_HOURS = 200

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle(
    f"Actual vs Predicted — Last {PLOT_HOURS} Hours of Test Set",
    fontsize=14, fontweight="bold"
)
axes = axes.flatten()

time_slice = test_times["time"].iloc[-PLOT_HOURS:].values

for i, col in enumerate(TARGET_COLS):
    actual_col = f"actual_{col}"
    lr_pred_col = f"pred_{col}"
    rf_pred_col = f"pred_{col}"

    actual = lr_results[actual_col].iloc[-PLOT_HOURS:].values
    lr_p   = lr_results[lr_pred_col].iloc[-PLOT_HOURS:].values
    rf_p   = rf_results[rf_pred_col].iloc[-PLOT_HOURS:].values

    axes[i].plot(time_slice, actual,
                 label="Actual",            color="black",
                 linewidth=2.0)
    axes[i].plot(time_slice, lr_p,
                 label="Linear Regression", color="royalblue",
                 linestyle="--", alpha=0.8, linewidth=1.2)
    axes[i].plot(time_slice, rf_p,
                 label="Random Forest",     color="seagreen",
                 linestyle="--", alpha=0.8, linewidth=1.2)

    axes[i].set_title(
        f"{TARGET_LABELS[col]}  |  "
        f"LR MAE={lr_metrics[col]['MAE']:.3f}  "
        f"RF MAE={rf_metrics[col]['MAE']:.3f}",
        fontsize=10
    )
    axes[i].set_xlabel("Date", fontsize=8)
    axes[i].tick_params(axis="x", rotation=25, labelsize=7)
    axes[i].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "actual_vs_predicted_all.png"), dpi=150)
plt.close()
print("✅ Graph 4 saved → graphs/actual_vs_predicted_all.png")


# ── STEP 10: GRAPH 5 — RF FEATURE IMPORTANCE ─────────────────────────────────
# FIX 11: Feature importance graph was completely missing.
#          This is the single most useful diagnostic for RF —
#          shows which features actually drive predictions.
if os.path.exists(RF_IMPORTANCE):
    imp_df = pd.read_csv(RF_IMPORTANCE).head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.RdYlGn(
        np.linspace(0.3, 0.9, len(imp_df))[::-1]
    )
    bars = ax.barh(imp_df["feature"][::-1],
                   imp_df["importance_pct"][::-1],
                   color=colors[::-1], alpha=0.85)

    for bar in bars:
        ax.text(bar.get_width() + 0.1,
                bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():.2f}%",
                va="center", fontsize=8)

    ax.set_xlabel("Feature Importance (%)")
    ax.set_title("Random Forest — Top 20 Feature Importances\n"
                 "(Mean Decrease in Impurity across all trees & targets)",
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, "rf_feature_importance.png"), dpi=150)
    plt.close()
    print("✅ Graph 5 saved → graphs/rf_feature_importance.png")
else:
    print("⚠️  rf_feature_importance.csv not found — skipping importance graph.")


# ── DONE ─────────────────────────────────────────────────────────────────────
print(f"\n🎯 evaluate_models.py complete.")
print(f"   All graphs saved to: {GRAPHS_DIR}")
print(f"\n   Graphs generated:")
print(f"   1. mae_comparison.png")
print(f"   2. rmse_comparison.png")
print(f"   3. r2_comparison.png")
print(f"   4. actual_vs_predicted_all.png")
print(f"   5. rf_feature_importance.png")
print(f"\n   Ready for: fetch_live_data.py → predict.py")