# -*- coding: utf-8 -*-
"""
B1 Sensitivity Analysis — 5 tiles × 3 variants = 15 PDAL CSF runs
=================================================================
Tests whether B1's reverse-harm is from specific threshold choices
or from inherent limitations of statistical features.

Output: experiments/results/b1_sensitivity/b1_sensitivity_results.json
"""
import sys, os, json, time, subprocess, numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import laspy

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "usgs_3dep"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "b1_sensitivity"
TEMP_DIR = PROJECT_ROOT / "data" / "processed" / "b1_sensitivity_temp"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

from tools.pdal_config import find_pdal_python
PDAL_PYTHON = find_pdal_python()
if not PDAL_PYTHON:
    raise RuntimeError("PDAL Python not found. Set PDAL_PYTHON env var or: conda install -c conda-forge pdal python-pdal")
BRIDGE_SCRIPT = str(PROJECT_ROOT / "experiments" / "pdal_bridge.py")

# ── 5 tiles for sensitivity test ──────────────────────────────────
TILES = [
    ("CO_Arapaho_04450B", DATA_DIR / "CO_ArapahoNF_2023_40304450.laz"),
    ("Denver_w0441",       DATA_DIR / "Denver_DRCOG_2020_w0441n4425.laz"),
    ("MD_4County",         DATA_DIR / "MD_4County_2024_17sod300400.laz"),
    ("CO_Arapaho_04450A",  DATA_DIR / "CO_ArapahoNF_2023_40204450.laz"),
    ("CO_Plains_0985",     DATA_DIR / "CO_Plains_2020_13S_FD_0985.laz"),
]

# ── B1 terrain classification (exact copy from usgs3dep_baseline_runner.py) ──
def classify_terrain(z_arr, x_arr, y_arr):
    """B1 fixed rule — same logic as usgs3dep_baseline_runner.py"""
    z_std = float(np.std(z_arr))
    cell_size = 5.0
    x_bins = np.arange(np.min(x_arr), np.max(x_arr) + cell_size, cell_size)
    y_bins = np.arange(np.min(y_arr), np.max(y_arr) + cell_size, cell_size)
    cell_std_map = {}
    x_idx = np.digitize(x_arr, x_bins) - 1
    y_idx = np.digitize(y_arr, y_bins) - 1
    for i in range(len(z_arr)):
        key = (int(x_idx[i]), int(y_idx[i]))
        if key not in cell_std_map:
            cell_std_map[key] = []
        cell_std_map[key].append(z_arr[i])
    n_cells = max(len(cell_std_map), 1)
    high_var_cells = sum(1 for pts in cell_std_map.values()
                         if len(pts) >= 3 and np.std(pts) > 3.0)
    building_ratio = high_var_cells / n_cells

    if building_ratio > 0.50 and z_std > 15:
        terrain = "steep_urban"
        params = {"resolution": 2.0, "threshold": 0.8, "rigidness": 1}
    elif z_std > 15 or building_ratio > 0.30:
        terrain = "rolling_urban"
        params = {"resolution": 1.5, "threshold": 0.5, "rigidness": 2}
    elif z_std < 3:
        terrain = "flat"
        params = {"resolution": 0.5, "threshold": 0.2, "rigidness": 3}
    else:
        terrain = "gentle"
        params = {"resolution": 1.0, "threshold": 0.3, "rigidness": 2}

    return terrain, params, {"z_std": round(z_std, 1),
                             "z_range": round(float(np.max(z_arr) - np.min(z_arr)), 1),
                             "building_ratio": round(building_ratio * 100, 1)}

# ── B1 variant resolution mapping ──────────────────────────────────
FINE_RES = {"steep_urban": 1.0, "rolling_urban": 1.0, "gentle": 0.5, "flat": 0.3}
COARSE_RES = {"steep_urban": 3.0, "rolling_urban": 2.0, "gentle": 1.5, "flat": 1.0}

# ── PDAL via subprocess ────────────────────────────────────────────
def run_pdal_csf(las_path, res, thr, rig, tile_name, variant):
    out_path = str(TEMP_DIR / f"{tile_name}_{variant}_pred.npy")
    cmd = [PDAL_PYTHON, BRIDGE_SCRIPT, "run_csf", str(las_path),
           str(res), str(thr), str(rig), out_path]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"PDAL failed for {tile_name}/{variant}: {result.stderr[:500]}")
    return np.load(out_path).astype(bool)

# ── Ground truth ──────────────────────────────────────────────────
def get_gt(las_path, tile_name):
    gt_ground_path = str(TEMP_DIR / f"{tile_name}_gt_ground.npy")
    gt_non_ground_path = str(TEMP_DIR / f"{tile_name}_gt_non_ground.npy")
    if os.path.exists(gt_ground_path) and os.path.exists(gt_non_ground_path):
        return (np.load(gt_ground_path).astype(bool),
                np.load(gt_non_ground_path).astype(bool))
    las = laspy.open(str(las_path)).read()
    cls_arr = np.array(las.classification)
    gt_ground = (cls_arr == 2)
    gt_non_ground = (cls_arr != 2) & (cls_arr != 1)
    np.save(gt_ground_path, gt_ground)
    np.save(gt_non_ground_path, gt_non_ground)
    return gt_ground, gt_non_ground

# ── Metrics ────────────────────────────────────────────────────────
def compute_metrics(pred_ground, gt_ground, gt_non_ground):
    valid = gt_ground | gt_non_ground
    tp = int((pred_ground & gt_ground & valid).sum())
    fp = int((pred_ground & gt_non_ground & valid).sum())
    fn = int((~pred_ground & gt_ground & valid).sum())
    tn = int((~pred_ground & gt_non_ground & valid).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}

# ── Main ───────────────────────────────────────────────────────────
def main():
    results = {}
    for tile_name, las_path in TILES:
        print(f"\n{'='*60}")
        print(f"Tile: {tile_name}")
        print(f"File: {las_path}")
        if not las_path.exists():
            print(f"  SKIP: file not found")
            continue

        # Read LAS once for terrain classification
        las = laspy.open(str(las_path)).read()
        z_arr = np.array(las.z)
        x_arr = np.array(las.x)
        y_arr = np.array(las.y)

        terrain, b1_params, stats = classify_terrain(z_arr, x_arr, y_arr)
        print(f"  B1 terrain: {terrain}  z_std={stats['z_std']}m  building_ratio={stats['building_ratio']}%")
        print(f"  B1-original: res={b1_params['resolution']}, thr={b1_params['threshold']}, rig={b1_params['rigidness']}")

        # Get ground truth once
        gt_ground, gt_non_ground = get_gt(las_path, tile_name)
        n_gt_ground = int(gt_ground.sum())
        n_gt_non_ground = int(gt_non_ground.sum())
        print(f"  GT: {n_gt_ground} ground, {n_gt_non_ground} non-ground")

        tile_results = {
            "terrain": terrain,
            "stats": stats,
            "b1_original_params": b1_params,
            "gt_ground": n_gt_ground,
            "gt_non_ground": n_gt_non_ground,
        }

        # Three variants
        variants = [
            ("B1-original", b1_params["resolution"], b1_params["threshold"], b1_params["rigidness"]),
            ("B1-fine",    FINE_RES[terrain],   b1_params["threshold"], b1_params["rigidness"]),
            ("B1-coarse",  COARSE_RES[terrain], b1_params["threshold"], b1_params["rigidness"]),
        ]

        for vname, res, thr, rig in variants:
            print(f"  Running {vname}: res={res}, thr={thr}, rig={rig} ...", end=" ", flush=True)
            t0 = time.time()
            try:
                pred = run_pdal_csf(las_path, res, thr, rig, tile_name, vname)
                m = compute_metrics(pred, gt_ground, gt_non_ground)
                elapsed = time.time() - t0
                print(f"F1={m['f1']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}  ({elapsed:.1f}s)")
                tile_results[vname] = {
                    "resolution": res, "threshold": thr, "rigidness": rig,
                    **m, "wall_time_s": round(elapsed, 1),
                }
            except Exception as e:
                print(f"FAILED: {e}")
                tile_results[vname] = {"error": str(e)[:500]}

        results[tile_name] = tile_results

    # Save results
    out_file = RESULTS_DIR / "b1_sensitivity_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n{'='*60}")
    print(f"Results saved to: {out_file}")

    # Print summary for paper Table 19d
    print(f"\n{'='*60}")
    print("SUMMARY FOR TABLE 19d (copy F1 values):")
    print(f"{'Tile':<25} {'Terrain':<15} {'B0 F1':>8} {'B1-orig':>8} {'B1-fine':>8} {'B1-coarse':>8}")
    print("-" * 75)
    b0_refs = {
        "CO_Arapaho_04450B": 0.9785, "Denver_w0441": 0.9429,
        "MD_4County": 0.9898, "CO_Arapaho_04450A": 0.9632,
        "CO_Plains_0985": 0.9999,
    }
    for tile_name, _ in TILES:
        if tile_name not in results:
            continue
        tr = results[tile_name]
        b0 = b0_refs.get(tile_name, 0)
        b1o = tr.get("B1-original", {}).get("f1", "ERR")
        b1f = tr.get("B1-fine", {}).get("f1", "ERR")
        b1c = tr.get("B1-coarse", {}).get("f1", "ERR")
        terrain = tr.get("terrain", "?")
        print(f"{tile_name:<25} {terrain:<15} {b0:>8.4f} {str(b1o):>8} {str(b1f):>8} {str(b1c):>8}")


if __name__ == "__main__":
    main()
