# -*- coding: utf-8 -*-
"""
Compute ground filtering accuracy on synthetic datasets using PDAL CSF.
Synthetic datasets have PERFECT ground truth (class=2=ground, class=1=non-ground).
"""
import sys, json, time, numpy as np
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pdal
import laspy

DATA_DIR = PROJECT_ROOT / "data" / "raw"

SYNTH_DATASETS = [
    ("Chicago_flat_urban", DATA_DIR / "flat_urban_chicago.las", "Flat urban + buildings"),
    ("Kansas_farmland", DATA_DIR / "farmland_rural_kansas.las", "Farmland rural"),
    ("Colorado_mountain_forest", DATA_DIR / "mountain_forest_colorado.las", "Mountain forest"),
]

# Parameter grids per terrain type (matching the ISPRS optimization strategy)
PARAM_GRIDS = {
    "Chicago_flat_urban": [
        (0.5, 0.3, 1, "CSF-res0.5-thr0.3-rig1"),
        (1.0, 0.5, 1, "CSF-res1.0-thr0.5-rig1"),
        (1.0, 0.3, 2, "CSF-res1.0-thr0.3-rig2"),
        (0.5, 0.2, 3, "CSF-res0.5-thr0.2-rig3"),
    ],
    "Kansas_farmland": [
        (1.0, 0.5, 2, "CSF-res1.0-thr0.5-rig2"),
        (2.0, 0.5, 1, "CSF-res2.0-thr0.5-rig1"),
        (1.5, 0.4, 2, "CSF-res1.5-thr0.4-rig2"),
        (3.0, 0.7, 1, "CSF-res3.0-thr0.7-rig1"),
    ],
    "Colorado_mountain_forest": [
        (2.0, 0.6, 1, "CSF-res2.0-thr0.6-rig1"),
        (3.0, 1.0, 1, "CSF-res3.0-thr1.0-rig1"),
        (2.0, 0.8, 2, "CSF-res2.0-thr0.8-rig2"),
        (1.5, 0.5, 1, "CSF-res1.5-thr0.5-rig1"),
    ],
}

print("=" * 70)
print("PDAL CSF Accuracy on Synthetic Datasets (Perfect Ground Truth)")
print("=" * 70)

all_results = []

for ds_name, ds_path, ds_desc in SYNTH_DATASETS:
    print(f"\n{'='*60}")
    print(f"Dataset: {ds_name} - {ds_desc}")
    print(f"File: {ds_path}")

    # Read ground truth from LAS
    las = laspy.read(str(ds_path))
    points = np.vstack([las.x, las.y, las.z]).T
    n_total = len(points)

    gt_labels = np.array(las.classification)
    gt_ground = (gt_labels == 2)
    gt_non_ground = (gt_labels == 1)
    n_gt_ground = gt_ground.sum()
    n_gt_non_ground = gt_non_ground.sum()

    print(f"  Total points: {n_total:,}")
    print(f"  GT ground: {n_gt_ground:,} ({100*n_gt_ground/n_total:.1f}%)")
    print(f"  GT non-ground: {n_gt_non_ground:,} ({100*n_gt_non_ground/n_total:.1f}%)")
    print(f"  Elevation: {points[:,2].min():.2f} ~ {points[:,2].max():.2f}m")

    param_grids = PARAM_GRIDS.get(ds_name, [(2.0, 0.5, 2, "CSF-default")])
    best_f1 = 0
    best_config = None

    for cloth_res, class_thr, rigid, label in param_grids:
        t0 = time.time()
        print(f"  [{label}] res={cloth_res}, thr={class_thr}, rig={rigid}...", end=" ", flush=True)

        try:
            # Build PDAL pipeline for CSF ground filtering
            pipeline_json = {
                "pipeline": [
                    str(ds_path),
                    {
                        "type": "filters.csf",
                        "resolution": cloth_res,
                        "threshold": class_thr,
                        "rigidness": rigid,
                    },
                    {
                        "type": "filters.range",
                        "limits": f"Classification[2:2]",
                    },
                ]
            }

            pipeline = pdal.Pipeline(json.dumps(pipeline_json))
            pipeline.execute()
            ground_points = pipeline.arrays[0]
            n_pred_ground = len(ground_points)

            # Build a mask from PDAL output: which original points were classified as ground (class=2)
            # PDAL CSF sets Classification=2 for ground points
            # Re-run pipeline without range filter to get all points with classification
            pipeline_full = {
                "pipeline": [
                    str(ds_path),
                    {
                        "type": "filters.csf",
                        "resolution": cloth_res,
                        "threshold": class_thr,
                        "rigidness": rigid,
                    },
                ]
            }

            pipe = pdal.Pipeline(json.dumps(pipeline_full))
            pipe.execute()
            all_classified = pipe.arrays[0]
            pred_class = all_classified["Classification"]
            pred_ground = (pred_class == 2)

            # Compute metrics against ground truth (only on labeled points: class 1 or 2)
            valid = gt_ground | gt_non_ground
            tp = (pred_ground & gt_ground & valid).sum()
            fp = (pred_ground & gt_non_ground & valid).sum()
            fn = (~pred_ground & gt_ground & valid).sum()
            tn = (~pred_ground & gt_non_ground & valid).sum()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            type_i = fn / (tp + fn) if (tp + fn) > 0 else 0
            type_ii = fp / (fp + tn) if (fp + tn) > 0 else 0

            elapsed = time.time() - t0

            result = {
                "dataset": ds_name,
                "config": label,
                "cloth_resolution": cloth_res,
                "class_threshold": class_thr,
                "rigidness": rigid,
                "total_points": n_total,
                "gt_ground": int(n_gt_ground),
                "gt_non_ground": int(n_gt_non_ground),
                "pred_ground": int(n_pred_ground),
                "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1": round(f1, 4),
                "Type_I_Error": round(type_i, 4),
                "Type_II_Error": round(type_ii, 4),
                "time_sec": round(elapsed, 1),
            }
            all_results.append(result)

            print(f"F1={f1:.4f} Prec={precision:.4f} Rec={recall:.4f} "
                  f"TI={type_i:.4f} TII={type_ii:.4f} ground={n_pred_ground:,} ({elapsed:.1f}s)")

            if f1 > best_f1:
                best_f1 = f1
                best_config = result

        except Exception as e:
            print(f"[FAIL] {e}")

    if best_config:
        print(f"  [BEST] {best_config['config']}: F1={best_f1:.4f} "
              f"Prec={best_config['Precision']:.4f} Rec={best_config['Recall']:.4f}")

# Summary table
print(f"\n{'='*90}")
print("Synthetic Data Accuracy Summary (PDAL CSF)")
print(f"{'='*90}")
print(f"{'Dataset':<28} {'Config':<30} {'F1':<8} {'Prec':<8} {'Recall':<8} {'TI':<8} {'TII':<8}")
print("-" * 90)
for r in all_results:
    print(f"{r['dataset']:<28} {r['config']:<30} {r['F1']:<8.4f} {r['Precision']:<8.4f} "
          f"{r['Recall']:<8.4f} {r['Type_I_Error']:<8.4f} {r['Type_II_Error']:<8.4f}")

# Per-dataset best
print(f"\n== Per-Dataset Best ==")
for ds_name, _, ds_desc in SYNTH_DATASETS:
    ds_results = [r for r in all_results if r["dataset"] == ds_name]
    if ds_results:
        best = max(ds_results, key=lambda x: x["F1"])
        print(f"  {ds_name}: F1={best['F1']:.4f} Prec={best['Precision']:.4f} Rec={best['Recall']:.4f} "
              f"({best['config']})")

# Save
OUT_DIR = PROJECT_ROOT / "experiments" / "results" / "multi_site"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
out_path = OUT_DIR / f"synthetic_accuracy_pdal_{ts}.json"
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)
print(f"\nSaved: {out_path}")
print("Done!")
