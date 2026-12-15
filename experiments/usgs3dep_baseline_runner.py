# -*- coding: utf-8 -*-
"""
USGS 3DEP 20-Tile Baseline Extension Experiment — v2
=====================================================
Uses subprocess for PDAL (via miniconda Python) + project Python for Agent.
Phase 1: B0 (PDAL default) + B1 (fixed rule)
Phase 2: Agent adaptive S3

Output: experiments/results/usgs3dep_baselines/usgs3dep_results.json
"""
import sys, os, json, time, subprocess, numpy as np
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import laspy

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "usgs_3dep"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "usgs3dep_baselines"
TEMP_DIR = PROJECT_ROOT / "data" / "processed" / "usgs3dep_temp"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

from tools.pdal_config import find_pdal_python
PDAL_PYTHON = find_pdal_python()
if not PDAL_PYTHON:
    raise RuntimeError("PDAL Python not found. Set PDAL_PYTHON env var or: conda install -c conda-forge pdal python-pdal")
BRIDGE_SCRIPT = str(PROJECT_ROOT / "experiments" / "pdal_bridge.py")

# ── Subprocess helpers ────────────────────────────────────────────
def run_pdal_csf_via_bridge(las_path, res, thr, rig, tile_name):
    """Run PDAL CSF via miniconda Python bridge, return pred ground mask."""
    out_path = str(TEMP_DIR / f"{tile_name}_pred.npy")
    cmd = [PDAL_PYTHON, BRIDGE_SCRIPT, "run_csf", str(las_path),
           str(res), str(thr), str(rig), out_path]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"PDAL bridge failed: {result.stderr[:500]}")
    pred = np.load(out_path).astype(bool)
    return pred

def compute_gt_masks(las_path, tile_name):
    """Extract ground truth masks from LAS file, save as .npy."""
    gt_ground_path = str(TEMP_DIR / f"{tile_name}_gt_ground.npy")
    gt_non_ground_path = str(TEMP_DIR / f"{tile_name}_gt_non_ground.npy")

    if os.path.exists(gt_ground_path) and os.path.exists(gt_non_ground_path):
        return (np.load(gt_ground_path).astype(bool),
                np.load(gt_non_ground_path).astype(bool))

    las = laspy.open(str(las_path)).read()
    cls_arr = np.array(las.classification)
    gt_ground = (cls_arr == 2)
    gt_non_ground = (cls_arr != 2) & (cls_arr != 1)  # exclude unclassified
    np.save(gt_ground_path, gt_ground)
    np.save(gt_non_ground_path, gt_non_ground)
    return gt_ground, gt_non_ground

# ── Metrics (pure numpy, no PDAL) ──────────────────────────────────
def compute_metrics(pred_ground, gt_ground, gt_non_ground):
    valid = gt_ground | gt_non_ground
    tp = int((pred_ground & gt_ground & valid).sum())
    fp = int((pred_ground & gt_non_ground & valid).sum())
    fn = int((~pred_ground & gt_ground & valid).sum())
    tn = int((~pred_ground & gt_non_ground & valid).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    type1 = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    type2 = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "type1_error": round(type1, 4), "type2_error": round(type2, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "gt_ground": int(gt_ground.sum()), "gt_non_ground": int(gt_non_ground.sum()),
        "n_pred_ground": int(pred_ground.sum()),
    }

# ── B1 terrain classification ─────────────────────────────────────
def classify_terrain(z_arr, x_arr, y_arr):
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

# ── Agent S3 ──────────────────────────────────────────────────────
def run_agent_s3(las_path, tile_name):
    """Run Agent in S3 ground filter mode using project Python."""
    from agent.agent_core import create_agent, strip_emoji

    executor = create_agent(
        verbose=False,
        enable_cross_run_memory=False,
        temperature=0,
    )

    sc_dir = PROJECT_ROOT / "data" / "processed" / "usgs3dep_agent" / tile_name
    if sc_dir.exists():
        import shutil
        shutil.rmtree(str(sc_dir))
    sc_dir.mkdir(parents=True, exist_ok=True)

    task = (
        "对这份LAS点云做地面滤波：先用las_info分析点云特性（密度、高程范围、地形特征），"
        "然后用analyze_terrain_advanced做多尺度地形分析，根据分析结果选择合适的PDAL CSF参数"
        "（通过ground_filter_pdal工具，参数包括resolution、threshold、rigidness）。"
        "滤波后用evaluate_ground_filter评估结果质量。如果地面点比例不合理则调整参数重试"
        "（最多3次）。完成后用compute_stats生成统计报告。"
    )

    t0 = time.time()
    success = False
    error = None
    output_text = ""
    steps = 0
    chosen_params = None

    try:
        result = executor.invoke({
            "input": f"{task}\n\n数据文件路径: {las_path}\n输出目录: {sc_dir}"
        })
        output_text = strip_emoji(result.get("output", ""))
        success = True
        steps = len(result.get("intermediate_steps", []))
        # Extract chosen parameters from output
        for line in output_text.split('\n'):
            if ('resolution' in line.lower() and
                ('0.' in line or '1.' in line or '2.' in line or
                 '3.' in line or '4.' in line or '5.' in line)):
                import re
                res_match = re.search(r'(?:res\w*|resolution)\s*[=:]\s*([\d.]+)', line, re.IGNORECASE)
                thr_match = re.search(r'(?:thr\w*|threshold)\s*[=:]\s*([\d.]+)', line, re.IGNORECASE)
                rig_match = re.search(r'(?:rig\w*|rigidness)\s*[=:]\s*(\d+)', line, re.IGNORECASE)
                if res_match:
                    chosen_params = {
                        "resolution": float(res_match.group(1)),
                        "threshold": float(thr_match.group(1)) if thr_match else 0.5,
                        "rigidness": int(rig_match.group(1)) if rig_match else 1,
                    }
                    break
        # Fallback: try to find any params in output
        if not chosen_params:
            for line in output_text.split('\n'):
                import re
                res_match = re.search(r'(?:res\w*|resolution)\s*[=:]\s*([\d.]+)', line, re.IGNORECASE)
                if res_match:
                    thr_match = re.search(r'(?:thr\w*|threshold)\s*[=:]\s*([\d.]+)', line, re.IGNORECASE)
                    rig_match = re.search(r'(?:rig\w*|rigidness)\s*[=:]\s*(\d+)', line, re.IGNORECASE)
                    chosen_params = {
                        "resolution": float(res_match.group(1)),
                        "threshold": float(thr_match.group(1)) if thr_match else 0.5,
                        "rigidness": int(rig_match.group(1)) if rig_match else 1,
                    }
                    break
    except Exception as e:
        error = str(e)[:500]

    elapsed = time.time() - t0
    return {
        "tile": tile_name,
        "success": success,
        "elapsed_s": round(elapsed, 1),
        "steps": steps,
        "chosen_params": chosen_params,
        "error": error,
        "output_preview": output_text[:800],
    }


# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["b0b1", "agent", "all"], default="all")
    ap.add_argument("--tiles", nargs="*", default=None)
    ap.add_argument("--skip-agent", action="store_true")
    args = ap.parse_args()

    all_tiles = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.laz')])
    if args.tiles:
        all_tiles = [t for t in all_tiles if any(p in t for p in args.tiles)]

    output_path = RESULTS_DIR / "usgs3dep_results.json"

    # Load existing results if any
    all_results = []
    if output_path.exists():
        with open(output_path) as fp:
            all_results = json.load(fp)
    existing_files = {r['file'] for r in all_results}

    print(f"{'='*80}")
    print(f"USGS 3DEP Baseline Extension v2: {len(all_tiles)} tiles")
    print(f"Phase: {args.phase} | Existing results: {len(all_results)}")
    print(f"{'='*80}")

    for idx, fname in enumerate(all_tiles):
        tile_name = fname.replace('.laz', '')

        if fname in existing_files and 'Agent' in [r for r in all_results if r['file'] == fname][0]:
            print(f"\n[{idx+1}/{len(all_tiles)}] {fname} — SKIP (already done)")
            continue

        las_path = DATA_DIR / fname
        print(f"\n[{idx+1}/{len(all_tiles)}] {fname}")

        # Find or create result entry
        result = None
        for r in all_results:
            if r['file'] == fname:
                result = r
                break
        if result is None:
            result = {"file": fname}
            all_results.append(result)

        # ── Load data for B0/B1 ──
        if args.phase in ("b0b1", "all") and ('B0' not in result or 'B1' not in result):
            las = laspy.open(str(las_path)).read()
            n_points = len(las.points)
            z_arr = np.array(las.z)
            x_arr = np.array(las.x)
            y_arr = np.array(las.y)
            gt_ground, gt_non_ground = compute_gt_masks(las_path, tile_name)
            has_good_labels = int(gt_non_ground.sum()) > 1000

            result["n_points"] = n_points
            result["gt_ground"] = int(gt_ground.sum())
            result["gt_non_ground"] = int(gt_non_ground.sum())
            result["has_good_labels"] = has_good_labels
            result["z_range"] = round(float(z_arr.max() - z_arr.min()), 1)
            result["z_std"] = round(float(z_arr.std()), 1)

            # B0
            print("  B0 (res=1.0/thr=0.5/rig=1)...", end=" ", flush=True)
            t0 = time.time()
            try:
                pred_b0 = run_pdal_csf_via_bridge(las_path, 1.0, 0.5, 1, tile_name)
                metrics_b0 = compute_metrics(pred_b0, gt_ground, gt_non_ground)
                result["B0"] = {
                    "params": {"resolution": 1.0, "threshold": 0.5, "rigidness": 1},
                    "elapsed_s": round(time.time() - t0, 1),
                    **metrics_b0,
                }
                label_q = "F1" if has_good_labels else "Recall-only"
                print(f"F1={metrics_b0['f1']:.4f} ({label_q})")
            except Exception as e:
                print(f"ERROR: {e}")
                result["B0"] = {"error": str(e)[:200]}

            # B1
            terrain, b1_params, b1_stats = classify_terrain(z_arr, x_arr, y_arr)
            print(f"  B1 terrain={terrain} ({b1_params})...", end=" ", flush=True)
            t0 = time.time()
            try:
                pred_b1 = run_pdal_csf_via_bridge(las_path, **b1_params, tile_name=tile_name+"_b1")
                metrics_b1 = compute_metrics(pred_b1, gt_ground, gt_non_ground)
                result["B1"] = {
                    "terrain": terrain,
                    "terrain_stats": b1_stats,
                    "params": b1_params,
                    "elapsed_s": round(time.time() - t0, 1),
                    **metrics_b1,
                }
                print(f"F1={metrics_b1['f1']:.4f} | B0->B1 delta={metrics_b1['f1']-result['B0']['f1']:+.4f}")
            except Exception as e:
                print(f"ERROR: {e}")
                result["B1"] = {"error": str(e)[:200], "terrain": terrain, "params": b1_params}

        # ── Agent ──
        if args.phase in ("agent", "all") and not args.skip_agent and 'Agent' not in result:
            print("  Agent (S3 ground filter)...", flush=True)
            agent_result = run_agent_s3(str(las_path), tile_name)
            result["Agent"] = {
                "success": agent_result["success"],
                "elapsed_s": agent_result["elapsed_s"],
                "steps": agent_result["steps"],
                "chosen_params": agent_result["chosen_params"],
            }
            if agent_result["error"]:
                result["Agent"]["error"] = agent_result["error"]
                print(f"    FAILED: {agent_result['error'][:200]}")
            else:
                if agent_result["chosen_params"]:
                    cp = agent_result["chosen_params"]
                    try:
                        t0 = time.time()
                        gt_ground, gt_non_ground = compute_gt_masks(las_path, tile_name)
                        pred_agent = run_pdal_csf_via_bridge(
                            las_path, cp["resolution"], cp["threshold"],
                            cp["rigidness"], tile_name + "_agent")
                        metrics_agent = compute_metrics(pred_agent, gt_ground, gt_non_ground)
                        result["Agent"]["metrics"] = {
                            **metrics_agent,
                            "elapsed_pdal_s": round(time.time() - t0, 1),
                        }
                        result["Agent"]["params_used"] = cp
                        print(f"    F1={metrics_agent['f1']:.4f} "
                              f"(res={cp['resolution']}, thr={cp['threshold']}, rig={cp['rigidness']}) "
                              f"[{agent_result['elapsed_s']:.0f}s, {agent_result['steps']} steps]")
                    except Exception as e:
                        result["Agent"]["metrics_error"] = str(e)[:200]
                        print(f"    PDAL eval failed: {e}")
                else:
                    result["Agent"]["params_not_found"] = True
                    print(f"    Agent ran but params could not be extracted.")
                    print(f"    Output preview: {agent_result['output_preview'][:300]}")

        # Save after each tile
        with open(output_path, 'w') as fp:
            json.dump(all_results, fp, indent=2, ensure_ascii=False)

    # ── Final Summary ──
    print(f"\n{'='*80}")
    print(f"COMPLETE: {len(all_results)} tiles")
    print(f"{'='*80}")
    print(f"\n{'Tile':42s} {'B0 F1':>8s} {'B1 F1':>8s} {'Agent F1':>8s} {'B0->Agent':>9s} {'Labels':>8s}")
    print('-' * 90)
    for r in all_results:
        b0_f1 = r.get('B0', {}).get('f1', None)
        b1_f1 = r.get('B1', {}).get('f1', None)
        agent_f1 = None
        if 'Agent' in r and 'metrics' in r['Agent']:
            agent_f1 = r['Agent']['metrics'].get('f1', None)
        b0_str = f"{b0_f1:.4f}" if b0_f1 is not None else "N/A"
        b1_str = f"{b1_f1:.4f}" if b1_f1 is not None else "N/A"
        agent_str = f"{agent_f1:.4f}" if agent_f1 is not None else "N/A"
        delta = f"{agent_f1 - b0_f1:+.4f}" if (b0_f1 is not None and agent_f1 is not None) else "N/A"
        label_q = "F1" if r.get('has_good_labels') else "Recall"
        print(f"{r['file']:42s} {b0_str:>8s} {b1_str:>8s} {agent_str:>8s} {delta:>9s} {label_q:>8s}")

if __name__ == "__main__":
    main()
