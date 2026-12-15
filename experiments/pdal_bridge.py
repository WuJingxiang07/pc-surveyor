# -*- coding: utf-8 -*-
"""PDAL bridge — called via subprocess from project Python (which lacks PDAL)."""
import sys, json, os, numpy as np
import pdal, laspy

def run_csf(las_path, resolution, threshold, rigidness, output_cls_path):
    """Run PDAL CSF, save predicted ground mask as .npy."""
    pipeline_json = {
        "pipeline": [
            las_path,
            {"type": "filters.csf", "resolution": resolution,
             "threshold": threshold, "rigidness": rigidness},
        ]
    }
    pipe = pdal.Pipeline(json.dumps(pipeline_json))
    pipe.execute()
    arr = pipe.arrays[0]
    pred_ground = (arr["Classification"] == 2).astype(np.uint8)
    np.save(output_cls_path, pred_ground)

def compute_metrics_from_mask(pred_mask_path, gt_ground_path, gt_non_ground_path):
    """Load masks and compute metrics."""
    pred = np.load(pred_mask_path).astype(bool)
    gt_ground = np.load(gt_ground_path).astype(bool)
    gt_non_ground = np.load(gt_non_ground_path).astype(bool)

    valid = gt_ground | gt_non_ground
    tp = int((pred & gt_ground & valid).sum())
    fp = int((pred & gt_non_ground & valid).sum())
    fn = int((~pred & gt_ground & valid).sum())
    tn = int((~pred & gt_non_ground & valid).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    type1 = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    type2 = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print(json.dumps({
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "type1_error": round(type1, 4), "type2_error": round(type2, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_pred_ground": int(pred.sum()),
        "n_gt_ground": int(gt_ground.sum()),
        "n_gt_non_ground": int(gt_non_ground.sum()),
    }))

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run_csf":
        run_csf(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]),
                int(sys.argv[5]), sys.argv[6])
    elif cmd == "compute_metrics":
        compute_metrics_from_mask(sys.argv[2], sys.argv[3], sys.argv[4])
