# -*- coding: utf-8 -*-
"""
B1 Step 1: CSF + PMF (在Miniconda Python 3.13下运行)
====================================================
运行 PDAL CSF 和 PMF，保存地面点掩码为 .npy 文件。
后续步骤（PTD + 投票）在项目 Python 3.9 下运行。

用法：
  python experiments/b1_csf_pmf.py
"""
import json
import time
import sys
from pathlib import Path

import numpy as np
import laspy
import pdal
from scipy.spatial import KDTree
from scipy.ndimage import grey_opening

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW = DATA_DIR / "raw" / "alameda_urban_merged.las"
OUT_DIR = DATA_DIR / "processed" / "b1_tin_fusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PDAL_CSF_CLASSIFIED = DATA_DIR / "processed" / "d2_cross_validation" / "pdal_csf_classified.las"

print("=" * 80)
print("B1 Step 1: PDAL CSF + PMF (Miniconda Python 3.13)")
print("=" * 80)

# ============================================================
# 0. 加载数据
# ============================================================
print("\n--- 加载数据 ---")
raw_las = laspy.read(str(RAW))
n_total = len(raw_las.xyz)
xyz = np.column_stack([
    np.asarray(raw_las.x, dtype=np.float64),
    np.asarray(raw_las.y, dtype=np.float64),
    np.asarray(raw_las.z, dtype=np.float64),
])
usgs_ground = np.asarray(raw_las.classification) == 2
print(f"总点数: {n_total:,} | USGS地面点: {usgs_ground.sum():,} ({usgs_ground.sum()/n_total*100:.1f}%)")
print(f"XY范围: [{xyz[:,0].min():.0f}, {xyz[:,0].max():.0f}]")
print(f"Z范围: [{xyz[:,2].min():.1f}, {xyz[:,2].max():.1f}]m")

# 保存数据和 USGS 标签供后续步骤
np.save(OUT_DIR / "xyz.npy", xyz)
np.save(OUT_DIR / "usgs_ground.npy", usgs_ground)
print(f"数据已保存: xyz.npy ({xyz.nbytes/1024**2:.0f}MB), usgs_ground.npy")


def compute_metrics(pred_ground, label=""):
    tp = int((pred_ground & usgs_ground).sum())
    fp = int((pred_ground & ~usgs_ground).sum())
    fn = int((~pred_ground & usgs_ground).sum())
    tn = int((~pred_ground & ~usgs_ground).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-10)
    return {
        "label": label, "n_ground": int(pred_ground.sum()),
        "ground_pct": round(pred_ground.sum() / n_total * 100, 2),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precision": round(prec, 4), "Recall": round(rec, 4), "F1": round(f1, 4),
        "Type_I_Error": round(fn / max(tp + fn, 1), 4),
        "Type_II_Error": round(fp / max(fp + tn, 1), 4),
    }


# ============================================================
# 1. PDAL CSF
# ============================================================
print("\n" + "=" * 80)
print("第一步: PDAL CSF")
print("=" * 80)

if PDAL_CSF_CLASSIFIED.exists():
    print(f"  复用已有结果: {PDAL_CSF_CLASSIFIED}")
    p = laspy.read(str(PDAL_CSF_CLASSIFIED))
    csf_ground = np.asarray(p.classification) == 2
else:
    print("  运行 PDAL CSF...")
    t0 = time.time()
    csf_out = OUT_DIR / "pdal_csf_classified.las"
    (pdal.Reader(str(RAW))
     | pdal.Filter.csf(resolution=0.5, threshold=0.3, rigidness=2, iterations=500)
     | pdal.Writer(str(csf_out), forward='all')
    ).execute()
    print(f"  完成, t={time.time()-t0:.1f}s")
    p = laspy.read(str(csf_out))
    csf_ground = np.asarray(p.classification) == 2

csf_m = compute_metrics(csf_ground, "PDAL CSF")
np.save(OUT_DIR / "csf_ground.npy", csf_ground)
print(f"  地面点: {csf_m['n_ground']:,} ({csf_m['ground_pct']:.1f}%)")
print(f"  Precision={csf_m['Precision']:.4f}  Recall={csf_m['Recall']:.4f}  "
      f"F1={csf_m['F1']:.4f}")


# ============================================================
# 2. PMF
# ============================================================
print("\n" + "=" * 80)
print("第二步: PMF (渐进形态学滤波)")
print("=" * 80)


def run_pmf(xyz, cell_size=1.0, max_window=30.0, slope=0.3,
            init_thr=0.5, max_thr=3.0):
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    cols = int(np.ceil((x_max - x_min) / cell_size)) + 1
    rows = int(np.ceil((y_max - y_min) / cell_size)) + 1

    grid_z = np.full((rows, cols), np.inf)
    grid_mask = np.full((rows, cols), -1, dtype=int)
    col_idx = np.floor((x - x_min) / cell_size).astype(int)
    row_idx = np.floor((y - y_min) / cell_size).astype(int)

    for i in range(len(z)):
        r, c = row_idx[i], col_idx[i]
        if 0 <= r < rows and 0 <= c < cols:
            if z[i] < grid_z[r, c]:
                grid_z[r, c] = z[i]
                grid_mask[r, c] = i

    valid_mask = np.isfinite(grid_z)
    b_values = [cell_size]
    while b_values[-1] * 2 <= max_window:
        b_values.append(b_values[-1] * 2)
    if b_values[-1] < max_window:
        b_values.append(max_window)

    ground_grid = valid_mask.copy()
    for bk in b_values:
        if bk < cell_size * 2:
            continue
        dh_t = min(init_thr + slope * bk, max_thr)
        wp = max(2, int(bk / cell_size))
        if wp % 2 == 0:
            wp += 1
        structure = np.ones((wp, wp))
        z_filled = grid_z.copy()
        z_filled[~valid_mask] = np.nanmax(grid_z[valid_mask]) + 100
        try:
            opened = grey_opening(z_filled, footprint=structure)
        except Exception:
            continue
        diff = z_filled - opened
        ground_grid = ground_grid & (diff < dh_t)

    pmf_ground = np.zeros(len(z), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            if ground_grid[r, c] and grid_mask[r, c] >= 0:
                in_cell = (row_idx == r) & (col_idx == c)
                cell_z = z[in_cell]
                min_z = grid_z[r, c]
                pmf_ground[in_cell] = (cell_z - min_z) < 1.0
    return pmf_ground


pmf_configs = [
    ("PMF-平衡", 2.0, 30.0, 0.3, 0.5, 3.0),
    ("PMF-宽松", 3.0, 40.0, 0.3, 0.5, 3.5),
]

best_pmf = None
for label, cs, mw, st, it_p, mt in pmf_configs:
    t0 = time.time()
    pmf_g = run_pmf(xyz, cs, mw, st, it_p, mt)
    m = compute_metrics(pmf_g, label)
    t = time.time() - t0
    print(f"  {label:14s} cell={cs:.0f} win={mw:.0f} "
          f"P={m['Precision']:.4f} R={m['Recall']:.4f} F1={m['F1']:.4f} t={t:.1f}s")
    if best_pmf is None or m['F1'] > best_pmf['metrics']['F1']:
        best_pmf = {"ground": pmf_g, "metrics": m,
                    "params": (cs, mw, st, it_p, mt), "label": label}

pmf_ground = best_pmf["ground"]
pmf_m = best_pmf["metrics"]
np.save(OUT_DIR / "pmf_ground.npy", pmf_ground)
print(f"\n  PMF 最优: {best_pmf['label']} F1={pmf_m['F1']:.4f}")

# ============================================================
# 保存摘要
# ============================================================
summary = {
    "step": "B1 Step 1: CSF + PMF",
    "pdal_csf": csf_m,
    "pmf": {**pmf_m, "best_params": {
        "cell_size": best_pmf["params"][0],
        "max_window": best_pmf["params"][1],
        "slope": best_pmf["params"][2],
        "init_thr": best_pmf["params"][3],
        "max_thr": best_pmf["params"][4],
    }},
}
with open(OUT_DIR / "b1_step1_summary.json", 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(f"\nStep 1 完成。结果已保存到 {OUT_DIR}")
print("下一步: python experiments/b1_ptd_voting.py")
