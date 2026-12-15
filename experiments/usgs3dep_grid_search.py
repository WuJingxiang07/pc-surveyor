# -*- coding: utf-8 -*-
"""
USGS 3DEP Grid Search — PDAL CSF Parameter Optimization
========================================================
Finds optimal F1 per terrain type via random parameter search.
No LLM — pure PDAL CSF, fast.

Output: experiments/results/usgs3dep_baselines/grid_search_results.json
"""
import sys, os, json, time, subprocess, tempfile, numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "usgs_3dep"
TEMP_DIR = PROJECT_ROOT / "data" / "processed" / "usgs3dep_temp"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "usgs3dep_baselines"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Bridge script for subprocess PDAL calls (timeout-safe)
BRIDGE_SCRIPT = str(PROJECT_ROOT / "experiments" / "pdal_bridge.py")
from tools.pdal_config import find_pdal_python
PDAL_PYTHON = find_pdal_python()
if not PDAL_PYTHON:
    raise RuntimeError("PDAL Python not found. Set PDAL_PYTHON env var or: conda install -c conda-forge pdal python-pdal")
PDAL_TIMEOUT = 180  # seconds per CSF run (large tiles can be slow)

# Key tiles for grid search (one per failure mode)
KEY_TILES = [
    "CO_ArapahoNF_2023_40304450.laz",   # Mountain forest (biggest B1 failure)
    "AK_Fairbanks_Arctic_2017_FB17_0001.laz",  # Arctic tundra (Agent worst failure)
    "Denver_DRCOG_2020_w0441n4425.laz", # Urban/suburban (B1 -0.114)
    "NY_Hudson_2022_w0414n4870.laz",    # Hardest overall (B0 only 0.822)
    "CO_CameronPeak_2021_w2945n1475.laz", # Extreme relief (z_range 643m)
]

N_RANDOM = 40  # random parameter combos per tile

def run_pdal_csf(las_path, res, thr, rig):
    """Run PDAL CSF via subprocess with timeout. Returns predicted ground mask.

    Uses pdal_bridge.py in a separate process so that PDAL hangs don't
    freeze the grid search. Timeout kills the subprocess and raises."""
    tmp_path = tempfile.mktemp(suffix='.npy', prefix='gridsearch_pred_')
    try:
        cmd = [PDAL_PYTHON, BRIDGE_SCRIPT, "run_csf", str(las_path),
               str(res), str(thr), str(rig), tmp_path]
        result = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=PDAL_TIMEOUT)
        if result.returncode != 0:
            raise RuntimeError(f"PDAL bridge exit {result.returncode}: "
                             f"{result.stderr[:300]}")
        pred = np.load(tmp_path).astype(bool)
        return pred
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

def compute_metrics(pred, gt_ground, gt_non_ground):
    valid = gt_ground | gt_non_ground
    tp = int((pred & gt_ground & valid).sum())
    fp = int((pred & gt_non_ground & valid).sum())
    fn = int((~pred & gt_ground & valid).sum())
    tn = int((~pred & gt_non_ground & valid).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "type1": round(fn / (tp + fn) if (tp + fn) > 0 else 0, 4),
        "type2": round(fp / (fp + tn) if (fp + tn) > 0 else 0, 4),
        "tp": tp, "fp": fp, "fn": fn, "n_pred_ground": int(pred.sum()),
        "n_gt_ground": int(gt_ground.sum()),
    }

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_RANDOM)
    ap.add_argument("--tiles", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tiles_to_run = args.tiles if args.tiles else KEY_TILES
    rng = np.random.RandomState(args.seed)

    output_path = RESULTS_DIR / "grid_search_results.json"
    all_results = {}
    if output_path.exists():
        with open(output_path) as fp:
            all_results = json.load(fp)

    # Parameter space
    resolutions = [0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]
    thresholds = [0.2, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5]
    rigidnesses = [1, 2, 3]

    print(f"{'='*80}")
    print(f"USGS 3DEP Grid Search: {len(tiles_to_run)} tiles x {args.n} combos each")
    print(f"Parameter space: res={resolutions}, thr={thresholds}, rig={rigidnesses}")
    print(f"Total: {len(tiles_to_run) * args.n} PDAL runs")
    print(f"{'='*80}")

    for tile_idx, fname in enumerate(tiles_to_run):
        if fname not in os.listdir(DATA_DIR):
            print(f"SKIP: {fname} not found")
            continue

        las_path = DATA_DIR / fname
        tile_key = fname.replace('.laz', '')

        if tile_key in all_results and len(all_results[tile_key].get('runs', [])) >= args.n:
            print(f"\n[{tile_idx+1}/{len(tiles_to_run)}] {fname} — SKIP (already done)")
            continue

        print(f"\n[{tile_idx+1}/{len(tiles_to_run)}] {fname}")

        # Load pre-computed ground truth masks (from baseline experiment)
        gt_ground_path = TEMP_DIR / f"{tile_key}_gt_ground.npy"
        gt_non_ground_path = TEMP_DIR / f"{tile_key}_gt_non_ground.npy"
        if not gt_ground_path.exists() or not gt_non_ground_path.exists():
            print(f"  ERROR: GT masks missing — run usgs3dep_baseline_runner.py first")
            continue
        gt_ground = np.load(str(gt_ground_path)).astype(bool)
        gt_non_ground = np.load(str(gt_non_ground_path)).astype(bool)
        n_gt_ground = int(gt_ground.sum())
        n_gt_non_ground = int(gt_non_ground.sum())
        has_good_labels = n_gt_non_ground > 1000

        tile_results = all_results.get(tile_key, {
            "file": fname,
            "n_points": int(len(gt_ground)),
            "gt_ground": n_gt_ground,
            "gt_non_ground": n_gt_non_ground,
            "has_good_labels": has_good_labels,
            "runs": [],
        })
        existing_params = {(r['resolution'], r['threshold'], r['rigidness'])
                          for r in tile_results.get('runs', [])}

        # Generate random combos (skip already-run)
        combos_to_run = []
        while len(combos_to_run) < args.n:
            res = resolutions[rng.randint(len(resolutions))]
            thr = thresholds[rng.randint(len(thresholds))]
            rig = rigidnesses[rng.randint(len(rigidnesses))]
            if (res, thr, rig) not in existing_params:
                combos_to_run.append((res, thr, rig))
                existing_params.add((res, thr, rig))
            if len(combos_to_run) + len(existing_params) >= len(resolutions) * len(thresholds) * len(rigidnesses):
                break

        best_f1 = max((r.get('f1', 0) for r in tile_results.get('runs', [])), default=0)

        for i, (res, thr, rig) in enumerate(combos_to_run):
            t0 = time.time()
            try:
                pred = run_pdal_csf(las_path, res, thr, rig)
                metrics = compute_metrics(pred, gt_ground, gt_non_ground)
                metrics["resolution"] = res
                metrics["threshold"] = thr
                metrics["rigidness"] = rig
                metrics["elapsed_s"] = round(time.time() - t0, 1)
                tile_results["runs"].append(metrics)

                if metrics["f1"] > best_f1:
                    best_f1 = metrics["f1"]
                    tile_results["best"] = {k: metrics[k] for k in
                        ["resolution", "threshold", "rigidness", "precision",
                         "recall", "f1", "type1", "type2", "tp", "fp", "fn"]}
                    print(f"  [{i+1}/{len(combos_to_run)}] res={res:.1f} thr={thr:.1f} rig={rig} "
                          f"F1={metrics['f1']:.4f} *NEW BEST* ({metrics['elapsed_s']:.0f}s)")
                else:
                    print(f"  [{i+1}/{len(combos_to_run)}] res={res:.1f} thr={thr:.1f} rig={rig} "
                          f"F1={metrics['f1']:.4f} ({metrics['elapsed_s']:.0f}s)")
            except Exception as e:
                print(f"  [{i+1}/{len(combos_to_run)}] res={res:.1f} thr={thr:.1f} rig={rig} ERROR: {e}")
                tile_results["runs"].append({
                    "resolution": res, "threshold": thr, "rigidness": rig,
                    "error": str(e)[:200],
                })

            # Save after each combo
            all_results[tile_key] = tile_results
            with open(output_path, 'w') as fp:
                json.dump(all_results, fp, indent=2, ensure_ascii=False)

        # Print best for this tile
        if tile_results.get("best"):
            b = tile_results["best"]
            print(f"  >> BEST: res={b['resolution']:.1f} thr={b['threshold']:.1f} "
                  f"rig={b['rigidness']} F1={b['f1']:.4f} "
                  f"P={b['precision']:.4f} R={b['recall']:.4f}")

    # Final summary
    print(f"\n{'='*80}")
    print("GRID SEARCH COMPLETE")
    print(f"{'='*80}")
    print(f"{'Tile':45s} {'B0 F1':>8s} {'Agent F1':>8s} {'Grid Best':>9s} {'Best Params':>20s}")
    print('-'*100)

    # Load B0/Agent results for comparison
    baseline_path = RESULTS_DIR / "usgs3dep_results.json"
    if baseline_path.exists():
        with open(baseline_path) as fp:
            baseline = {r['file']: r for r in json.load(fp)}
    else:
        baseline = {}

    for fname in tiles_to_run:
        tile_key = fname.replace('.laz', '')
        tr = all_results.get(tile_key, {})
        br = baseline.get(fname, {})

        b0_f1 = br.get('B0', {}).get('f1')
        ag_f1 = br.get('Agent', {}).get('metrics', {}).get('f1')
        best = tr.get('best', {})

        b0s = f'{b0_f1:.4f}' if b0_f1 else '--'
        ags = f'{ag_f1:.4f}' if ag_f1 else '--'
        bests = f'{best.get("f1", 0):.4f}' if best else '--'
        params_s = f'res={best["resolution"]:.1f}/thr={best["threshold"]:.1f}/rig={best["rigidness"]}' if best else ''

        gap_to_best = f' (gap={best["f1"]-ag_f1:+.4f})' if ag_f1 and best and best.get('f1') else ''
        print(f'{fname:45s} {b0s:>8s} {ags:>8s} {bests:>9s} {params_s:>20s}{gap_to_best}')

if __name__ == "__main__":
    main()
