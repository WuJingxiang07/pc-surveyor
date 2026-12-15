# -*- coding: utf-8 -*-
"""
Stronger Baseline Comparison Script
====================================
Three baselines against Agent adaptive CSF:

B0: PDAL CSF default (res=1.0, thr=0.5, rig=1) - "out of the box"
B1: Fixed-rule baseline - terrain stats -> simple if-else -> CSF params
B2: Agent adaptive (from existing results, for comparison)

Runs on: Alameda real + Chicago/Kansas/Colorado synthetic
Ground truth: USGS class=2 (Alameda), synthetic class=2/1 (perfect)
"""
import sys, json, time, numpy as np
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pdal
import laspy

DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "stronger_baselines"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("Alameda_real", DATA_DIR / "alameda_urban_merged.las", "real_usgs"),
    ("Chicago_flat", DATA_DIR / "flat_urban_chicago.las", "synthetic_perfect"),
    ("Kansas_farmland", DATA_DIR / "farmland_rural_kansas.las", "synthetic_perfect"),
    ("Colorado_mountain", DATA_DIR / "mountain_forest_colorado.las", "synthetic_perfect"),
]

# ============================================================
# Helper: run PDAL CSF and compute metrics
# ============================================================
def run_pdal_csf(las_path, cloth_res, class_thr, rigid):
    """Run PDAL CSF and return pred_ground mask + n_ground"""
    pipeline_json = {
        "pipeline": [
            str(las_path),
            {"type": "filters.csf", "resolution": cloth_res, "threshold": class_thr, "rigidness": rigid},
        ]
    }
    pipe = pdal.Pipeline(json.dumps(pipeline_json))
    pipe.execute()
    arr = pipe.arrays[0]
    pred_ground = (arr["Classification"] == 2)
    return pred_ground, pred_ground.sum()

def compute_metrics(pred_ground, gt_ground, gt_non_ground):
    """Compute Precision/Recall/F1/TI/TII"""
    valid = gt_ground | gt_non_ground
    tp = (pred_ground & gt_ground & valid).sum()
    fp = (pred_ground & gt_non_ground & valid).sum()
    fn = (~pred_ground & gt_ground & valid).sum()
    tn = (~pred_ground & gt_non_ground & valid).sum()

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    ti = fn / (tp + fn) if (tp + fn) > 0 else 0
    tii = fp / (fp + tn) if (fp + tn) > 0 else 0

    return {
        "Precision": round(prec, 4), "Recall": round(rec, 4), "F1": round(f1, 4),
        "Type_I_Error": round(ti, 4), "Type_II_Error": round(tii, 4),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }

# ============================================================
# B0: PDAL CSF Default Parameters
# ============================================================
DEFAULT_RES, DEFAULT_THR, DEFAULT_RIG = 1.0, 0.5, 1

print("=" * 80)
print("B0: PDAL CSF DEFAULT PARAMETERS (res=1.0, thr=0.5, rig=1)")
print("=" * 80)

b0_results = []

for ds_name, ds_path, gt_type in DATASETS:
    print(f"\n--- {ds_name} ---")

    las = laspy.read(str(ds_path))
    gt_labels = np.array(las.classification)
    gt_ground = (gt_labels == 2)
    gt_non_ground = (gt_labels == 1)
    n_gt_ground = gt_ground.sum()

    t0 = time.time()
    pred_ground, n_pred = run_pdal_csf(ds_path, DEFAULT_RES, DEFAULT_THR, DEFAULT_RIG)
    elapsed = time.time() - t0

    metrics = compute_metrics(pred_ground, gt_ground, gt_non_ground)
    metrics["dataset"] = ds_name
    metrics["baseline"] = "B0_PDAL_default"
    metrics["params"] = f"res={DEFAULT_RES},thr={DEFAULT_THR},rig={DEFAULT_RIG}"
    metrics["pred_ground"] = int(n_pred)
    metrics["gt_ground"] = int(n_gt_ground)
    metrics["time_sec"] = round(elapsed, 1)
    b0_results.append(metrics)

    print(f"  F1={metrics['F1']:.4f} Prec={metrics['Precision']:.4f} Rec={metrics['Recall']:.4f} "
          f"TI={metrics['Type_I_Error']:.4f} TII={metrics['Type_II_Error']:.4f} "
          f"ground={n_pred:,}/{n_gt_ground:,} ({elapsed:.1f}s)")

# ============================================================
# B1: Fixed-Rule Baseline (Terrain Stats -> Rule -> CSF Params)
# ============================================================
print(f"\n{'='*80}")
print("B1: FIXED-RULE BASELINE (Terrain stats -> if-else rules -> CSF params)")
print("=" * 80)

def terrain_based_rules(las_path):
    """
    Mimic what a simple, non-AI rule engine would do:
    Read terrain stats, apply if-else rules from paper Table 3.
    These are EXACTLY the rules a domain expert would hardcode.
    """
    las = laspy.read(str(las_path))
    z = np.array(las.z)
    z_std = np.std(z)
    z_range = z.max() - z.min()

    # Estimate building coverage via 5m grid
    x, y = np.array(las.x), np.array(las.y)
    grid_size = 5.0
    cols = int((x.max() - x.min()) / grid_size) + 1
    rows = int((y.max() - y.min()) / grid_size) + 1

    if cols > 1 and rows > 1:
        x_idx = np.clip(((x - x.min()) / grid_size).astype(np.int64), 0, cols - 1)
        y_idx = np.clip(((y - y.min()) / grid_size).astype(np.int64), 0, rows - 1)
        flat_idx = y_idx * cols + x_idx
        n_cells = rows * cols
        # Vectorized: count points per cell
        grid_count = np.bincount(flat_idx, minlength=n_cells).reshape(rows, cols)
        # Vectorized: sum of squared deviations per cell
        z_mean = z.mean()
        sq_dev = (z - z_mean) ** 2
        grid_sum_sq = np.bincount(flat_idx, weights=sq_dev, minlength=n_cells).reshape(rows, cols)
        # Cell std
        with np.errstate(divide='ignore', invalid='ignore'):
            cell_std = np.sqrt(np.where(grid_count > 0, grid_sum_sq / grid_count, 0))
        building_cells = int((cell_std > 3.0).sum())
        total_cells = int((grid_count > 0).sum())
        building_ratio = building_cells / total_cells if total_cells > 0 else 0
    else:
        building_ratio = 0

    # Simple decision tree (paper Table 3 rules, hardcoded)
    if z_std < 5:
        terrain = "flat"
        if building_ratio > 0.3:
            cfg = (1.0, 0.3, 3)  # flat urban: hard cloth, tight threshold
            rule = "flat_urban"
        else:
            cfg = (1.0, 0.5, 2)  # flat natural: medium
            rule = "flat_natural"
    elif z_std < 15:
        terrain = "rolling"
        if building_ratio > 0.3:
            cfg = (1.5, 0.5, 2)  # rolling urban: medium
            rule = "rolling_urban"
        else:
            cfg = (2.0, 0.5, 1)  # rolling rural: softer
            rule = "rolling_rural"
    else:
        terrain = "steep"
        if building_ratio > 0.4:
            cfg = (2.0, 0.8, 1)  # steep urban: soft cloth, wide threshold
            rule = "steep_urban"
        else:
            cfg = (3.0, 1.0, 1)  # steep forest: very soft
            rule = "steep_forest"

    return {
        "z_std": round(z_std, 2), "z_range": round(z_range, 2),
        "building_ratio": round(building_ratio, 3),
        "terrain": terrain, "rule": rule,
        "csf_params": cfg,
    }

b1_results = []

for ds_name, ds_path, gt_type in DATASETS:
    print(f"\n--- {ds_name} ---")

    las = laspy.read(str(ds_path))
    gt_labels = np.array(las.classification)
    gt_ground = (gt_labels == 2)
    gt_non_ground = (gt_labels == 1)
    n_gt_ground = gt_ground.sum()
    z = np.array(las.z)

    # Run fixed-rule classification
    terrain_info = terrain_based_rules(ds_path)
    res, thr, rig = terrain_info["csf_params"]

    print(f"  Terrain: z_std={terrain_info['z_std']}m, z_range={terrain_info['z_range']}m, "
          f"building%={terrain_info['building_ratio']:.1%}")
    print(f"  Rule triggered: {terrain_info['rule']} -> res={res}, thr={thr}, rig={rig}")

    t0 = time.time()
    pred_ground, n_pred = run_pdal_csf(ds_path, res, thr, rig)
    elapsed = time.time() - t0

    metrics = compute_metrics(pred_ground, gt_ground, gt_non_ground)
    metrics["dataset"] = ds_name
    metrics["baseline"] = "B1_fixed_rule"
    metrics["params"] = f"res={res},thr={thr},rig={rig}"
    metrics["rule"] = terrain_info["rule"]
    metrics["terrain"] = terrain_info["terrain"]
    metrics["z_std"] = terrain_info["z_std"]
    metrics["building_ratio"] = terrain_info["building_ratio"]
    metrics["pred_ground"] = int(n_pred)
    metrics["gt_ground"] = int(n_gt_ground)
    metrics["time_sec"] = round(elapsed, 1)
    b1_results.append(metrics)

    print(f"  F1={metrics['F1']:.4f} Prec={metrics['Precision']:.4f} Rec={metrics['Recall']:.4f} "
          f"TI={metrics['Type_I_Error']:.4f} TII={metrics['Type_II_Error']:.4f} "
          f"ground={n_pred:,}/{n_gt_ground:,} ({elapsed:.1f}s)")


# ============================================================
# Summary: B0 vs B1 vs Agent (Agent = best from synthetic_accuracy_pdal results)
# ============================================================
# Agent best params (from synthetic_accuracy_pdal.py run):
AGENT_BEST = {
    "Chicago_flat":     {"F1": 0.9984, "Prec": 0.9979, "Rec": 0.9988, "TI": 0.0012, "TII": 0.0020, "params": "res=0.5,thr=0.3,rig=1"},
    "Kansas_farmland":  {"F1": 0.9917, "Prec": 0.9988, "Rec": 0.9846, "TI": 0.0154, "TII": 0.0012, "params": "res=0.5,thr=0.3,rig=1"},
    "Colorado_mountain":{"F1": 0.7638, "Prec": 0.9560, "Rec": 0.6359, "TI": 0.3641, "TII": 0.0454, "params": "res=0.5,thr=0.5,rig=1"},
    "Alameda_real":     {"F1": 0.6070, "Prec": 0.4550, "Rec": 0.9110, "TI": 0.0890, "TII": 0.1658, "params": "res=0.5,thr=0.3,rig=2"},
}

print(f"\n{'='*80}")
print("COMPARISON: B0 (PDAL default) vs B1 (Fixed-rule) vs Agent (adaptive)")
print(f"{'='*80}")
print(f"{'Dataset':<22} {'Method':<20} {'F1':<8} {'Prec':<8} {'Recall':<8} {'TI':<8} {'TII':<8} {'Params'}")
print("-" * 100)

for ds_name, _, _ in DATASETS:
    # B0
    r0 = [r for r in b0_results if r["dataset"] == ds_name][0]
    print(f"{ds_name:<22} {'B0_PDAL_default':<20} {r0['F1']:<8.4f} {r0['Precision']:<8.4f} "
          f"{r0['Recall']:<8.4f} {r0['Type_I_Error']:<8.4f} {r0['Type_II_Error']:<8.4f} {r0['params']}")
    # B1
    r1 = [r for r in b1_results if r["dataset"] == ds_name][0]
    print(f"{ds_name:<22} {'B1_fixed_rule':<20} {r1['F1']:<8.4f} {r1['Precision']:<8.4f} "
          f"{r1['Recall']:<8.4f} {r1['Type_I_Error']:<8.4f} {r1['Type_II_Error']:<8.4f} {r1['params']} ({r1['rule']})")
    # Agent
    if ds_name in AGENT_BEST:
        a = AGENT_BEST[ds_name]
        print(f"{ds_name:<22} {'Agent_adaptive':<20} {a['F1']:<8.4f} {a['Prec']:<8.4f} "
              f"{a['Rec']:<8.4f} {a.get('TI',0):<8.4f} {a.get('TII',0):<8.4f} {a['params']} (best)")
    print()

# ============================================================
# Delta Analysis
# ============================================================
print(f"{'='*80}")
print("DELTA ANALYSIS: How much does each baseline improve?")
print(f"{'='*80}")
print(f"{'Dataset':<22} {'B0_F1':<8} {'B1_F1':<8} {'Agent_F1':<8} {'B0→B1':<10} {'B1→Agent':<10} {'B0→Agent':<10} {'Interpretation'}")
print("-" * 100)

for ds_name, _, _ in DATASETS:
    b0_f1 = [r for r in b0_results if r["dataset"] == ds_name][0]["F1"]
    b1_f1 = [r for r in b1_results if r["dataset"] == ds_name][0]["F1"]
    agent_f1 = AGENT_BEST.get(ds_name, {}).get("F1", 0)

    d_default_to_rule = b1_f1 - b0_f1
    d_rule_to_agent = agent_f1 - b1_f1
    d_default_to_agent = agent_f1 - b0_f1

    # Interpret each transition
    parts = []
    if d_default_to_rule > 0.03:
        parts.append(f"Rules beat default (+{d_default_to_rule:+.3f})")
    elif d_default_to_rule < -0.03:
        parts.append(f"Rules HURT ({d_default_to_rule:+.3f})")
    else:
        parts.append(f"Rules ≈ default ({d_default_to_rule:+.3f})")

    if d_rule_to_agent > 0.05:
        parts.append(f"Agent>>Rules (+{d_rule_to_agent:+.3f})")
    elif d_rule_to_agent > 0.01:
        parts.append(f"Agent>Rules (+{d_rule_to_agent:+.3f})")
    else:
        parts.append(f"Agent≈Rules ({d_rule_to_agent:+.3f})")

    if d_default_to_agent > 0.05:
        parts.append(f"NET: Agent wins (+{d_default_to_agent:+.3f})")
    elif d_default_to_agent > 0.01:
        parts.append(f"NET: marginal ({d_default_to_agent:+.3f})")
    else:
        parts.append(f"NET: default OK ({d_default_to_agent:+.3f})")

    print(f"{ds_name:<22} {b0_f1:<8.4f} {b1_f1:<8.4f} {agent_f1:<8.4f} {d_default_to_rule:+.4f}     {d_rule_to_agent:+.4f}      {d_default_to_agent:+.4f}      {' | '.join(parts)}")

# Save
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
out_path = RESULTS_DIR / f"baseline_comparison_{ts}.json"
all_baselines = {"B0_default": b0_results, "B1_fixed_rule": b1_results, "Agent_best": AGENT_BEST}
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(all_baselines, f, ensure_ascii=False, indent=2)
print(f"\nSaved: {out_path}")
print("Done!")
