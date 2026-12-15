# -*- coding: utf-8 -*-
"""
XGBoost Baseline -- Phase 3: Direct Parameter Prediction
=========================================================
Can ML directly predict optimal CSF params from terrain stats?

Train: 7 tiles' (features -> best params)
Test: predict params for 8th tile, run PDAL CSF, measure F1

This is the real test: "given only terrain stats, what params should I use?"
"""
import sys, os, json, time, subprocess, numpy as np
from pathlib import Path
import xgboost as xgb
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import laspy

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "usgs_3dep"
RESULTS_FILE = PROJECT_ROOT / "experiments" / "results" / "xgboost_baseline" / "xgboost_grid_search_data.json"
OUTPUT_FILE = PROJECT_ROOT / "experiments" / "results" / "xgboost_baseline" / "xgboost_direct_param_cv.json"
TEMP_DIR = PROJECT_ROOT / "data" / "processed" / "xgboost_temp"

from tools.pdal_config import find_pdal_python
PDAL_PYTHON = find_pdal_python()
if not PDAL_PYTHON:
    raise RuntimeError("PDAL Python not found. Set PDAL_PYTHON env var or: conda install -c conda-forge pdal python-pdal")
BRIDGE_SCRIPT = str(PROJECT_ROOT / "experiments" / "pdal_bridge.py")

TILE_PATH = {
    "CO_Plains_0985":    DATA_DIR / "CO_Plains_2020_13S_FD_0985.laz",
    "Houston_0325":      DATA_DIR / "Houston_B24_15RTP210325.laz",
    "FL_Miami":          DATA_DIR / "FL_Miami_2024_313630_0901.laz",
    "AZ_Phoenix_3690":   DATA_DIR / "AZ_Phoenix_Desert_2020_w0333n3690.laz",
    "San_Francisco":     DATA_DIR / "SanFrancisco_B23_04250245.laz",
    "Denver_w0441":      DATA_DIR / "Denver_DRCOG_2020_w0441n4425.laz",
    "CO_Arapaho_04450B": DATA_DIR / "CO_ArapahoNF_2023_40304450.laz",
    "CO_CameronPeak":    DATA_DIR / "CO_CameronPeak_2021_w2945n1475.laz",
}

B0_PARAMS = {"resolution": 1.0, "threshold": 0.5, "rigidness": 1}

FEATURE_KEYS = ["z_std", "z_range", "z_skew", "z_kurt", "pt_density",
                "building_ratio", "median_cell_range"]
PARAM_KEYS = ["resolution", "threshold", "rigidness"]

# -- Load Phase 1 data --------------------------------------------------
with open(RESULTS_FILE) as f:
    raw = json.load(f)
data = raw["data"]
tile_names = sorted(set(d["tile"] for d in data))

# Find best params per tile from grid search
best_params = {}
tile_features = {}
for tile in tile_names:
    tile_runs = [d for d in data if d["tile"] == tile]
    best = max(tile_runs, key=lambda d: d["f1"])
    best_params[tile] = {k: best["params"][k] for k in PARAM_KEYS}
    tile_features[tile] = {k: best["features"][k] for k in FEATURE_KEYS}

print("Best params per tile (from Phase 1 grid search):")
for tile in tile_names:
    bp = best_params[tile]
    print(f"  {tile:<22} res={bp['resolution']}, thr={bp['threshold']}, rig={bp['rigidness']}")

# -- Build feature matrix for direct param prediction -------------------
# Features: 7 stats. Targets: resolution, threshold, rigidness (3 separate)
X_all = np.array([[tile_features[t][k] for k in FEATURE_KEYS] for t in tile_names])
y_res = np.array([best_params[t]["resolution"] for t in tile_names])
y_thr = np.array([best_params[t]["threshold"] for t in tile_names])
y_rig = np.array([best_params[t]["rigidness"] for t in tile_names])

# -- Helper: run PDAL and compute F1 -----------------------------------
def get_gt(tile_name):
    gt_g_path = str(TEMP_DIR / f"{tile_name}_gt_ground.npy")
    gt_ng_path = str(TEMP_DIR / f"{tile_name}_gt_non_ground.npy")
    if os.path.exists(gt_g_path) and os.path.exists(gt_ng_path):
        return (np.load(gt_g_path).astype(bool), np.load(gt_ng_path).astype(bool))
    las_path = TILE_PATH[tile_name]
    las = laspy.open(str(las_path)).read()
    cls_arr = np.array(las.classification)
    gt_ground = (cls_arr == 2)
    gt_non_ground = (cls_arr != 2) & (cls_arr != 1)
    np.save(gt_g_path, gt_ground)
    np.save(gt_ng_path, gt_non_ground)
    return gt_ground, gt_non_ground

def run_pdal_and_score(tile_name, res, thr, rig):
    """Run PDAL CSF with given params, return F1."""
    las_path = TILE_PATH[tile_name]
    out_path = str(TEMP_DIR / f"{tile_name}_xgb_direct_pred.npy")
    cmd = [PDAL_PYTHON, BRIDGE_SCRIPT, "run_csf", str(las_path),
           str(res), str(thr), str(rig), out_path]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"PDAL failed: {result.stderr[:300]}")
    pred = np.load(out_path).astype(bool)
    gt_ground, gt_non_ground = get_gt(tile_name)
    valid = gt_ground | gt_non_ground
    tp = int((pred & gt_ground & valid).sum())
    fp = int((pred & gt_non_ground & valid).sum())
    fn = int((~pred & gt_ground & valid).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = round(2 * prec * rec / (prec + rec), 6) if (prec + rec) > 0 else 0.0
    return {"f1": f1, "precision": round(prec, 4), "recall": round(rec, 4)}

# B0 scores for reference
B0_F1 = {
    "CO_Plains_0985": 0.9999, "Houston_0325": 0.9985, "FL_Miami": 0.9994,
    "AZ_Phoenix_3690": 0.9831, "San_Francisco": 0.9839, "Denver_w0441": 0.9429,
    "CO_Arapaho_04450B": 0.9785, "CO_CameronPeak": 0.9245,
}

# Oracle F1 from Phase 1
oracle_f1 = {}
for tile in tile_names:
    tile_runs = [d for d in data if d["tile"] == tile]
    oracle_f1[tile] = max(d["f1"] for d in tile_runs)

# -- Leave-One-Tile-Out: Direct Param Prediction ------------------------
print(f"\n{'='*80}")
print("LEAVE-ONE-TILE-OUT: DIRECT PARAMETER PREDICTION")
print(f"{'='*80}")

results = {}
all_metrics = defaultdict(list)

for test_idx, test_tile in enumerate(tile_names):
    print(f"\n--- Hold-out: {test_tile} ---")

    # Split
    train_mask = np.ones(len(tile_names), dtype=bool)
    train_mask[test_idx] = False
    train_tiles = [t for i, t in enumerate(tile_names) if train_mask[i]]

    X_train = X_all[train_mask]
    X_test = X_all[test_idx:test_idx+1]

    # Train 3 separate XGBoost regressors
    models = {}
    preds = {}
    for i, (name, y_train) in enumerate([
        ("resolution", y_res[train_mask]),
        ("threshold", y_thr[train_mask]),
        ("rigidness", y_rig[train_mask]),
    ]):
        model = xgb.XGBRegressor(
            n_estimators=50, max_depth=3, learning_rate=0.1,
            subsample=0.8, random_state=42, verbosity=0,
        )
        model.fit(X_train, y_train)
        pred_val = float(model.predict(X_test)[0])
        models[name] = model
        preds[name] = pred_val

    # Clamp predictions to valid ranges
    pred_res = max(0.3, min(5.0, preds["resolution"]))
    pred_thr = max(0.2, min(1.5, preds["threshold"]))
    pred_rig = max(1, min(3, int(round(preds["rigidness"]))))

    print(f"  Train tiles: {', '.join(train_tiles)}")
    print(f"  Predicted: res={pred_res:.1f}, thr={pred_thr:.1f}, rig={pred_rig}")
    print(f"  Raw preds: res={preds['resolution']:.2f}, thr={preds['threshold']:.2f}, rig={preds['rigidness']:.2f}")
    print(f"  Best (oracle): res={best_params[test_tile]['resolution']}, thr={best_params[test_tile]['threshold']}, rig={best_params[test_tile]['rigidness']}")

    # Run PDAL with predicted params
    print(f"  Running PDAL CSF with predicted params...", end=" ", flush=True)
    t0 = time.time()
    try:
        metrics = run_pdal_and_score(test_tile, pred_res, pred_thr, pred_rig)
        elapsed = time.time() - t0
        print(f"F1={metrics['f1']:.4f} ({elapsed:.0f}s)")
    except Exception as e:
        print(f"FAILED: {str(e)[:200]}")
        metrics = {"f1": None, "precision": None, "recall": None}

    b0 = B0_F1[test_tile]
    oracle = oracle_f1[test_tile]
    actual_f1 = metrics["f1"] if metrics["f1"] is not None else 0

    print(f"  B0 F1:          {b0:.4f}")
    print(f"  XGB-Direct F1:  {actual_f1:.4f}" if actual_f1 else f"  XGB-Direct F1:  FAILED")
    print(f"  Oracle F1:      {oracle:.4f}")
    if actual_f1:
        print(f"  delta vs B0:       {actual_f1 - b0:+.4f}")
        print(f"  delta vs Oracle:   {actual_f1 - oracle:+.4f}")

    results[test_tile] = {
        "b0_f1": b0,
        "oracle_f1": oracle,
        "predicted_params": {"resolution": pred_res, "threshold": pred_thr, "rigidness": pred_rig},
        "raw_preds": {k: round(v, 2) for k, v in preds.items()},
        "oracle_params": best_params[test_tile],
        "actual_f1": actual_f1,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
    }

    if actual_f1:
        all_metrics["b0"].append(b0)
        all_metrics["xgb_direct"].append(actual_f1)
        all_metrics["oracle"].append(oracle)
        all_metrics["delta_vs_b0"].append(actual_f1 - b0)

# -- Summary ------------------------------------------------------------
print(f"\n{'='*80}")
print("DIRECT PARAM PREDICTION SUMMARY")
print(f"{'='*80}")
print(f"{'Tile':<22} {'B0':>8} {'XGB-Dir':>8} {'Oracle':>8} {'deltaB0':>8} {'Params (pred)':>25}")
print("-" * 85)
for tile in tile_names:
    r = results[tile]
    f1_str = f"{r['actual_f1']:>8.4f}" if r['actual_f1'] else "   FAIL"
    delta_str = f"{r['actual_f1']-r['b0_f1']:>+8.4f}" if r['actual_f1'] else "     N/A"
    p = r['predicted_params']
    params_str = f"res={p['resolution']:.1f} thr={p['threshold']:.1f} rig={p['rigidness']}"
    print(f"{tile:<22} {r['b0_f1']:>8.4f} {f1_str} {r['oracle_f1']:>8.4f} {delta_str} {params_str:>25}")

if all_metrics["xgb_direct"]:
    print(f"\n{'Means':<22} {np.mean(all_metrics['b0']):>8.4f} {np.mean(all_metrics['xgb_direct']):>8.4f} "
          f"{np.mean(all_metrics['oracle']):>8.4f} {np.mean(all_metrics['delta_vs_b0']):>+8.4f}")

    n_better = sum(1 for d in all_metrics['delta_vs_b0'] if d > 0.01)
    n_worse = sum(1 for d in all_metrics['delta_vs_b0'] if d < -0.01)
    n_crash = sum(1 for t in tile_names if results[t]['actual_f1'] is None or results[t]['actual_f1'] == 0)

    print(f"\n=== KEY FINDINGS ===")
    print(f"XGB-Direct > B0 (by >0.01): {n_better}/{len(tile_names)}")
    print(f"XGB-Direct < B0 (by >0.01): {n_worse}/{len(tile_names)}")
    print(f"Crashed / zero F1: {n_crash}/{len(tile_names)}")

    # How close to oracle?
    valid_deltas = [results[t]['actual_f1'] - results[t]['oracle_f1']
                    for t in tile_names if results[t]['actual_f1']]
    if valid_deltas:
        print(f"Mean delta vs Oracle: {np.mean(valid_deltas):+.4f}")

# -- Save ---------------------------------------------------------------
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump({
        "per_tile": {t: {k: v for k, v in results[t].items() if k != 'raw_preds'}
                     for t in tile_names},
        "raw_predictions": {t: results[t]['raw_preds'] for t in tile_names},
        "summary": {
            "mean_b0": np.mean(all_metrics['b0']) if all_metrics['b0'] else 0,
            "mean_xgb_direct": np.mean(all_metrics['xgb_direct']) if all_metrics['xgb_direct'] else 0,
            "mean_oracle": np.mean(all_metrics['oracle']) if all_metrics['oracle'] else 0,
        },
    }, f, indent=2, ensure_ascii=False)

print(f"\nResults saved to: {OUTPUT_FILE}")
