# -*- coding: utf-8 -*-
"""
XGBoost Baseline — Phase 2: Leave-One-Tile-Out Cross-Validation
================================================================
Trains XGBoost on 7 tiles, predicts best params for the 8th.
Compares: B0 vs XGBoost-predicted vs Oracle (best in grid).

Key question: Can ML trained on statistical features reliably
predict optimal CSF params? If no -> features are the bottleneck.
"""
import sys, os, json, numpy as np
from pathlib import Path
import xgboost as xgb
from sklearn.model_selection import cross_val_score
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_FILE = PROJECT_ROOT / "experiments" / "results" / "xgboost_baseline" / "xgboost_grid_search_data.json"
OUTPUT_FILE = PROJECT_ROOT / "experiments" / "results" / "xgboost_baseline" / "xgboost_cv_results.json"

# ── Load data ────────────────────────────────────────────────────────
with open(RESULTS_FILE) as f:
    raw = json.load(f)

data = raw["data"]
print(f"Loaded {len(data)} runs from {len(set(d['tile'] for d in data))} tiles")

# ── Build feature matrix ─────────────────────────────────────────────
FEATURE_KEYS = ["z_std", "z_range", "z_skew", "z_kurt", "pt_density",
                "building_ratio", "median_cell_range"]
PARAM_KEYS = ["resolution", "threshold", "rigidness"]

tile_names = sorted(set(d["tile"] for d in data))

def build_xy(runs):
    """Build feature matrix X and target y from runs list."""
    X_list, y_list = [], []
    for r in runs:
        feat = [r["features"][k] for k in FEATURE_KEYS]
        param = [r["params"][k] for k in PARAM_KEYS]
        X_list.append(feat + param)
        y_list.append(r["f1"])
    return np.array(X_list), np.array(y_list)

# ── Leave-One-Tile-Out CV ────────────────────────────────────────────
# B0 F1 per tile (from Phase 1 or known)
B0_F1 = {
    "CO_Plains_0985": 0.9999, "Houston_0325": 0.9985, "FL_Miami": 0.9994,
    "AZ_Phoenix_3690": 0.9831, "San_Francisco": 0.9839, "Denver_w0441": 0.9429,
    "CO_Arapaho_04450B": 0.9785, "CO_CameronPeak": 0.9245,
}

results = {}
all_metrics = defaultdict(list)

print(f"\n{'='*80}")
print("LEAVE-ONE-TILE-OUT XGBOOST CROSS-VALIDATION")
print(f"{'='*80}")

for test_tile in tile_names:
    print(f"\n--- Hold-out: {test_tile} ---")

    # Split data
    test_runs = [d for d in data if d["tile"] == test_tile]
    train_runs = [d for d in data if d["tile"] != test_tile]

    X_train, y_train = build_xy(train_runs)
    X_test, y_test = build_xy(test_runs)

    # Train XGBoost
    model = xgb.XGBRegressor(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)

    # Predict F1 for all test param combos
    y_pred = model.predict(X_test)

    # Training R^2
    train_r2 = model.score(X_train, y_train)
    test_r2 = model.score(X_test, y_test)

    # Select best predicted params
    best_idx = int(np.argmax(y_pred))
    best_pred_f1 = float(y_pred[best_idx])  # predicted F1
    best_actual_f1 = float(y_test[best_idx])  # actual F1 of those params
    best_params = {
        "resolution": float(X_test[best_idx][7]),
        "threshold": float(X_test[best_idx][8]),
        "rigidness": int(X_test[best_idx][9]),
    }

    # Oracle: best actual F1 in grid
    oracle_idx = int(np.argmax(y_test))
    oracle_f1 = float(y_test[oracle_idx])
    oracle_params = {
        "resolution": float(X_test[oracle_idx][7]),
        "threshold": float(X_test[oracle_idx][8]),
        "rigidness": int(X_test[oracle_idx][9]),
    }

    # B0
    b0 = B0_F1.get(test_tile, 0)

    # Prediction error (how close was predicted F1 to actual F1 of those params)
    pred_error = best_pred_f1 - best_actual_f1

    print(f"  B0 F1:              {b0:.4f}")
    print(f"  XGBoost predicted:  {best_pred_f1:.4f} -> actual {best_actual_f1:.4f} (delta={pred_error:+.4f})")
    print(f"  XGBoost params:     res={best_params['resolution']}, thr={best_params['threshold']}, rig={best_params['rigidness']}")
    print(f"  Oracle best:        {oracle_f1:.4f} (res={oracle_params['resolution']}, thr={oracle_params['threshold']}, rig={oracle_params['rigidness']})")
    print(f"  delta vs B0:            {best_actual_f1 - b0:+.4f}")
    print(f"  delta vs Oracle:        {best_actual_f1 - oracle_f1:+.4f}")
    print(f"  Train R2: {train_r2:.4f}  Test R2: {test_r2:.4f}")

    results[test_tile] = {
        "b0_f1": b0,
        "xgb_pred_f1": best_pred_f1,
        "xgb_actual_f1": best_actual_f1,
        "xgb_params": best_params,
        "oracle_f1": oracle_f1,
        "oracle_params": oracle_params,
        "pred_error": pred_error,
        "train_r2": round(train_r2, 4),
        "test_r2": round(test_r2, 4),
        "n_train": len(train_runs),
        "n_test": len(test_runs),
    }

    all_metrics["b0"].append(b0)
    all_metrics["xgb_actual"].append(best_actual_f1)
    all_metrics["oracle"].append(oracle_f1)
    all_metrics["delta_vs_b0"].append(best_actual_f1 - b0)

# ── Summary ───────────────────────────────────────────────────────────
print(f"\n{'='*80}")
print("CROSS-VALIDATION SUMMARY")
print(f"{'='*80}")
print(f"{'Tile':<22} {'B0':>8} {'XGB':>8} {'Oracle':>8} {'deltavsB0':>8} {'deltavsOracle':>8} {'R^2':>8}")
print("-" * 75)
for tile in tile_names:
    r = results[tile]
    print(f"{tile:<22} {r['b0_f1']:>8.4f} {r['xgb_actual_f1']:>8.4f} {r['oracle_f1']:>8.4f} "
          f"{r['xgb_actual_f1']-r['b0_f1']:>+8.4f} {r['xgb_actual_f1']-r['oracle_f1']:>+8.4f} {r['test_r2']:>8.4f}")

print(f"\n{'Means':<22} {np.mean(all_metrics['b0']):>8.4f} {np.mean(all_metrics['xgb_actual']):>8.4f} "
      f"{np.mean(all_metrics['oracle']):>8.4f} {np.mean(all_metrics['delta_vs_b0']):>+8.4f}")

# ── Key conclusions ───────────────────────────────────────────────────
n_better_than_b0 = sum(1 for d in all_metrics['delta_vs_b0'] if d > 0.01)
n_worse_than_b0 = sum(1 for d in all_metrics['delta_vs_b0'] if d < -0.01)

print(f"\n=== KEY FINDINGS ===")
print(f"XGBoost > B0 (by >0.01): {n_better_than_b0}/8 tiles")
print(f"XGBoost < B0 (by >0.01): {n_worse_than_b0}/8 tiles")
print(f"Mean delta vs B0: {np.mean(all_metrics['delta_vs_b0']):+.4f}")
print(f"Mean test R^2: {np.mean([results[t]['test_r2'] for t in tile_names]):.4f}")
print(f"Oracle gap (best possible - B0): {np.mean(all_metrics['oracle']) - np.mean(all_metrics['b0']):+.4f}")
print(f"XGB gap (oracle - xgb): {np.mean(all_metrics['oracle']) - np.mean(all_metrics['xgb_actual']):+.4f}")

# ── Feature importance ───────────────────────────────────────────────
# Train on all data to get global feature importance
X_all, y_all = build_xy(data)
model_all = xgb.XGBRegressor(
    n_estimators=100, max_depth=4, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0,
)
model_all.fit(X_all, y_all)
feature_names = FEATURE_KEYS + PARAM_KEYS
importances = model_all.feature_importances_
print(f"\n=== FEATURE IMPORTANCE (global model) ===")
for name, imp in sorted(zip(feature_names, importances), key=lambda x: -x[1]):
    bar = "#" * int(imp * 50)
    print(f"  {name:<20} {imp:.4f} {bar}")

# ── Save results ─────────────────────────────────────────────────────
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump({
        "per_tile": {t: {
            k: v for k, v in results[t].items()
        } for t in tile_names},
        "summary": {
            "mean_b0": np.mean(all_metrics['b0']),
            "mean_xgb": np.mean(all_metrics['xgb_actual']),
            "mean_oracle": np.mean(all_metrics['oracle']),
            "mean_delta_vs_b0": np.mean(all_metrics['delta_vs_b0']),
            "n_better_than_b0": n_better_than_b0,
            "n_worse_than_b0": n_worse_than_b0,
            "mean_test_r2": np.mean([results[t]['test_r2'] for t in tile_names]),
        },
        "feature_importance": {name: float(imp) for name, imp in zip(feature_names, importances)},
    }, f, indent=2, ensure_ascii=False)

print(f"\nResults saved to: {OUTPUT_FILE}")
