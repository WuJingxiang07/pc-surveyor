# -*- coding: utf-8 -*-
"""
XGBoost Baseline Grid Search Experiment (RESUMABLE)
=====================================================
8 tiles × 20 PDAL CSF runs = 160 data points, then leave-one-tile-out CV.

Goal: If ML trained on the same statistical features can't beat B0,
it proves the limitation is in the features, not B1's rule structure.

Phase 1: Grid search (this script) — collect (features, params) → F1
Phase 2: XGBoost CV — train on 7 tiles, predict optimal params for 8th

Resume: saves incrementally after each run. Uses deterministic params
(seed=42), checks for existing pred.npy to skip redundant PDAL calls.
"""
import sys, os, json, time, subprocess, numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import laspy

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "usgs_3dep"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "xgboost_baseline"
TEMP_DIR = PROJECT_ROOT / "data" / "processed" / "xgboost_temp"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

from tools.pdal_config import find_pdal_python
PDAL_PYTHON = find_pdal_python()
if not PDAL_PYTHON:
    raise RuntimeError("PDAL Python not found. Set PDAL_PYTHON env var or: conda install -c conda-forge pdal python-pdal")
BRIDGE_SCRIPT = str(PROJECT_ROOT / "experiments" / "pdal_bridge.py")

# ── 8 tiles spanning terrain diversity ──────────────────────────────
TILES = [
    ("CO_Plains_0985",    DATA_DIR / "CO_Plains_2020_13S_FD_0985.laz"),
    ("Houston_0325",      DATA_DIR / "Houston_B24_15RTP210325.laz"),
    ("FL_Miami",          DATA_DIR / "FL_Miami_2024_313630_0901.laz"),
    ("AZ_Phoenix_3690",   DATA_DIR / "AZ_Phoenix_Desert_2020_w0333n3690.laz"),
    ("San_Francisco",     DATA_DIR / "SanFrancisco_B23_04250245.laz"),
    ("Denver_w0441",      DATA_DIR / "Denver_DRCOG_2020_w0441n4425.laz"),
    ("CO_Arapaho_04450B", DATA_DIR / "CO_ArapahoNF_2023_40304450.laz"),
    ("CO_CameronPeak",    DATA_DIR / "CO_CameronPeak_2021_w2945n1475.laz"),
]

N_RUNS_PER_TILE = 20

# ── Deterministic parameter generation (seed=42, same as original) ──
# Pre-generate all params so they're reproducible even if we resume
np.random.seed(42)
ALL_PARAMS = []
for _ in range(len(TILES) * N_RUNS_PER_TILE):
    ALL_PARAMS.append({
        "resolution": round(np.random.uniform(0.3, 5.0), 1),
        "threshold": round(np.random.uniform(0.2, 1.5), 1),
        "rigidness": int(np.random.choice([1, 2, 3])),
    })
# Assign params to tiles in order
TILE_PARAMS = {}
idx = 0
for tile_name, _ in TILES:
    TILE_PARAMS[tile_name] = ALL_PARAMS[idx:idx + N_RUNS_PER_TILE]
    idx += N_RUNS_PER_TILE

def get_params(tile_name, run_id):
    """Get deterministic params for a given tile+run."""
    return TILE_PARAMS[tile_name][run_id]

# ── Feature extraction (same as B1's input) ─────────────────────────
def extract_features(las_path):
    """Extract statistical features from LAS file."""
    las = laspy.open(str(las_path)).read()
    z_arr = np.array(las.z)
    x_arr = np.array(las.x)
    y_arr = np.array(las.y)

    z_std = float(np.std(z_arr))
    z_range = float(np.max(z_arr) - np.min(z_arr))
    z_mean = float(np.mean(z_arr))
    z_skew = float(np.mean(((z_arr - z_mean) / z_std) ** 3)) if z_std > 0 else 0.0
    z_kurt = float(np.mean(((z_arr - z_mean) / z_std) ** 4)) if z_std > 0 else 0.0

    xy_area = (np.max(x_arr) - np.min(x_arr)) * (np.max(y_arr) - np.min(y_arr))
    pt_density = len(z_arr) / max(xy_area, 1.0)

    # Building ratio (same as B1: 5m grid, std > 3m)
    cell_size = 5.0
    x_bins = np.arange(np.min(x_arr), np.max(x_arr) + cell_size, cell_size)
    y_bins = np.arange(np.min(y_arr), np.max(y_arr) + cell_size, cell_size)
    x_idx = np.digitize(x_arr, x_bins) - 1
    y_idx = np.digitize(y_arr, y_bins) - 1
    cell_stds = {}
    for i in range(len(z_arr)):
        key = (int(x_idx[i]), int(y_idx[i]))
        if key not in cell_stds:
            cell_stds[key] = []
        cell_stds[key].append(z_arr[i])
    n_cells = max(len(cell_stds), 1)
    high_var = sum(1 for pts in cell_stds.values() if len(pts) >= 3 and np.std(pts) > 3.0)
    building_ratio = high_var / n_cells

    cell_ranges = []
    for pts in cell_stds.values():
        if len(pts) >= 3:
            cell_ranges.append(np.max(pts) - np.min(pts))
    median_cell_range = float(np.median(cell_ranges)) if cell_ranges else 0.0

    return {
        "z_std": round(z_std, 2),
        "z_range": round(z_range, 1),
        "z_skew": round(z_skew, 3),
        "z_kurt": round(z_kurt, 3),
        "pt_density": round(pt_density, 2),
        "building_ratio": round(building_ratio, 4),
        "median_cell_range": round(median_cell_range, 2),
        "n_points": len(z_arr),
    }

# ── PDAL via bridge ─────────────────────────────────────────────────
def run_pdal_csf(las_path, res, thr, rig, tile_name, run_label):
    """Run PDAL CSF. Returns predicted ground mask. Skips if .npy exists."""
    out_path = str(TEMP_DIR / f"{tile_name}_{run_label}_pred.npy")
    if os.path.exists(out_path):
        return np.load(out_path).astype(bool)
    cmd = [PDAL_PYTHON, BRIDGE_SCRIPT, "run_csf", str(las_path),
           str(res), str(thr), str(rig), out_path]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"PDAL failed: {result.stderr[:300]}")
    return np.load(out_path).astype(bool)

# ── Ground truth ────────────────────────────────────────────────────
def get_gt(las_path, tile_name):
    gt_g_path = str(TEMP_DIR / f"{tile_name}_gt_ground.npy")
    gt_ng_path = str(TEMP_DIR / f"{tile_name}_gt_non_ground.npy")
    if os.path.exists(gt_g_path) and os.path.exists(gt_ng_path):
        return (np.load(gt_g_path).astype(bool), np.load(gt_ng_path).astype(bool))
    las = laspy.open(str(las_path)).read()
    cls_arr = np.array(las.classification)
    gt_ground = (cls_arr == 2)
    gt_non_ground = (cls_arr != 2) & (cls_arr != 1)
    np.save(gt_g_path, gt_ground)
    np.save(gt_ng_path, gt_non_ground)
    return gt_ground, gt_non_ground

# ── Metrics ─────────────────────────────────────────────────────────
def compute_metrics(pred_ground, gt_ground, gt_non_ground):
    valid = gt_ground | gt_non_ground
    tp = int((pred_ground & gt_ground & valid).sum())
    fp = int((pred_ground & gt_non_ground & valid).sum())
    fn = int((~pred_ground & gt_ground & valid).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = round(2 * prec * rec / (prec + rec), 6) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": f1}

# ── Persistence ─────────────────────────────────────────────────────
RESULTS_FILE = RESULTS_DIR / "xgboost_grid_search_data.json"

def load_results():
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def save_results(all_data):
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump({"n_tiles": len(TILES), "n_runs_per_tile": N_RUNS_PER_TILE,
                   "total_runs": len(all_data), "data": all_data}, f,
                  indent=2, ensure_ascii=False)

# ── Main ────────────────────────────────────────────────────────────
def main():
    existing = load_results()
    all_data = existing["data"] if existing else []
    # Build lookup: (tile, res, thr, rig) → already done
    done_set = set()
    for d in all_data:
        p = d["params"]
        done_set.add((d["tile"], p["resolution"], p["threshold"], p["rigidness"]))

    print(f"Resume: {len(all_data)} runs already saved from {len(set(d['tile'] for d in all_data))} tiles")
    print(f"Params pre-generated: {len(ALL_PARAMS)} total ({len(TILES)} tiles × {N_RUNS_PER_TILE})")

    for tile_name, las_path in TILES:
        print(f"\n{'='*60}")
        print(f"Tile: {tile_name}")
        if not las_path.exists():
            print(f"  SKIP: file not found")
            continue

        # Check how many runs already saved for this tile
        tile_done = sum(1 for d in all_data if d["tile"] == tile_name)
        if tile_done >= N_RUNS_PER_TILE:
            print(f"  SKIP: {tile_done}/{N_RUNS_PER_TILE} runs already saved")
            continue

        # Extract features
        features = extract_features(las_path)
        print(f"  Features: z_std={features['z_std']}, z_range={features['z_range']}, "
              f"bld_ratio={features['building_ratio']:.3f}, dens={features['pt_density']}")

        # Ground truth
        gt_ground, gt_non_ground = get_gt(las_path, tile_name)

        # B0 baseline
        b0_pred = run_pdal_csf(las_path, 1.0, 0.5, 1, tile_name, "B0")
        b0_m = compute_metrics(b0_pred, gt_ground, gt_non_ground)
        print(f"  B0 (res=1.0/thr=0.5/rig=1): F1={b0_m['f1']:.4f}  P={b0_m['precision']:.4f}  R={b0_m['recall']:.4f}")

        # Check for orphan .npy files (pred exists but not in saved JSON)
        orphan_count = 0
        for run_id in range(N_RUNS_PER_TILE):
            pred_path = str(TEMP_DIR / f"{tile_name}_run{run_id}_pred.npy")
            params = get_params(tile_name, run_id)
            key = (tile_name, params["resolution"], params["threshold"], params["rigidness"])
            if key not in done_set and os.path.exists(pred_path):
                orphan_count += 1
        if orphan_count > 0:
            print(f"  Found {orphan_count} orphan .npy files → will compute F1 without re-running PDAL")

        new_runs = 0
        for run_id in range(N_RUNS_PER_TILE):
            params = get_params(tile_name, run_id)
            key = (tile_name, params["resolution"], params["threshold"], params["rigidness"])

            if key in done_set:
                continue  # already in saved JSON

            print(f"  [{run_id+1}/{N_RUNS_PER_TILE}] "
                  f"res={params['resolution']}, thr={params['threshold']}, rig={params['rigidness']}",
                  end=" ", flush=True)
            t0 = time.time()
            try:
                pred = run_pdal_csf(las_path, params["resolution"],
                                    params["threshold"], params["rigidness"],
                                    tile_name, f"run{run_id}")
                m = compute_metrics(pred, gt_ground, gt_non_ground)
                elapsed = time.time() - t0
                print(f"→ F1={m['f1']:.4f} ({elapsed:.0f}s)")
                all_data.append({
                    "tile": tile_name,
                    "features": features,
                    "params": params,
                    "f1": m["f1"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                })
                done_set.add(key)
                new_runs += 1
                # Save after each run for crash-resilience
                if new_runs % 5 == 0:
                    save_results(all_data)
            except Exception as e:
                print(f"FAIL: {str(e)[:200]}")

        print(f"  Tile done: {new_runs} new runs (total saved: {sum(1 for d in all_data if d['tile'] == tile_name)})")
        save_results(all_data)

    # ── Final summary ────────────────────────────────────────────────
    save_results(all_data)
    print(f"\n{'='*60}")
    print(f"GRID SEARCH COMPLETE")
    print(f"Total: {len(all_data)} runs across {len(set(d['tile'] for d in all_data))} tiles")
    print(f"Saved to: {RESULTS_FILE}")

    # Per-tile summary
    print(f"\n{'Tile':<25} {'B0 F1':>8} {'Best F1':>8} {'Mean F1':>8} {'Best Params':>25}")
    print("-" * 80)
    for tile_name, las_path in TILES:
        tile_runs = [d for d in all_data if d["tile"] == tile_name]
        if not tile_runs:
            print(f"{tile_name:<25} {'(no data)':>8}")
            continue
        # Compute B0 from saved data or GT
        b0_run = [d for d in tile_runs if d["params"]["resolution"] == 1.0
                  and d["params"]["threshold"] == 0.5 and d["params"]["rigidness"] == 1]
        if b0_run:
            b0_f1 = b0_run[0]["f1"]
        else:
            # Compute B0 from .npy if available
            b0_pred_path = str(TEMP_DIR / f"{tile_name}_B0_pred.npy")
            if os.path.exists(b0_pred_path):
                b0_pred = np.load(b0_pred_path).astype(bool)
                gt_ground, gt_non_ground = get_gt(las_path, tile_name)
                b0_f1 = compute_metrics(b0_pred, gt_ground, gt_non_ground)["f1"]
            else:
                b0_f1 = 0

        best = max(tile_runs, key=lambda d: d["f1"])
        mean_f1 = np.mean([d["f1"] for d in tile_runs])
        print(f"{tile_name:<25} {b0_f1:>8.4f} {best['f1']:>8.4f} {mean_f1:>8.4f} "
              f"res={best['params']['resolution']}, thr={best['params']['threshold']}, rig={best['params']['rigidness']}")

    # Print per-tile F1 range for paper
    print(f"\n{'='*60}")
    print("F1 RANGE PER TILE (for paper):")
    for tile_name, _ in TILES:
        tile_runs = [d for d in all_data if d["tile"] == tile_name]
        if not tile_runs:
            continue
        f1s = [d["f1"] for d in tile_runs]
        print(f"  {tile_name}: min={min(f1s):.4f}, max={max(f1s):.4f}, mean={np.mean(f1s):.4f}, std={np.std(f1s):.4f}")


if __name__ == "__main__":
    main()
