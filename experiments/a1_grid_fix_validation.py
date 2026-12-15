"""
A1: 解除网格限制 — 自研CSF精度验证
===================================
测试修复后的自研CSF（grid limit 2000→5000）在Alameda上的提升

用法：
  cd .
  python experiments/a1_grid_fix_validation.py
"""
import json, time, sys
from pathlib import Path
import numpy as np
import laspy
from scipy.ndimage import generic_filter

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW = DATA_DIR / "raw" / "alameda_urban_merged.las"
OUT_DIR = DATA_DIR / "processed" / "a1_grid_fix"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("A1: 解除网格限制 — 自研CSF精度验证")
print(f"修复: grid limit 2000 → 5000 (动态粗化替代硬截断)")
print(f"数据: Alameda County, 2,928,120点")
print("=" * 80)

raw = laspy.read(str(RAW))
points = raw.xyz
n_total = len(points)
usgs_ground = np.asarray(raw.classification) == 2
print(f"USGS地面点: {usgs_ground.sum():,} ({usgs_ground.sum()/n_total*100:.1f}%)")
print(f"XY范围: {points[:,0].min():.0f}-{points[:,0].max():.0f}m × {points[:,1].min():.0f}-{points[:,1].max():.0f}m")
print(f"Z范围: {points[:,2].min():.1f}-{points[:,2].max():.1f}m")


def self_csf_filter(points, cloth_resolution=2.0, class_threshold=0.5, rigidness=3, iterations=500):
    """
    自研CSF地面滤波（纯Python实现，含网格限制修复）
    返回: ground_mask (bool array)
    """
    z_max = points[:, 2].max()
    inverted_z = z_max - points[:, 2]

    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()

    grid_cols = int((x_max - x_min) / cloth_resolution) + 1
    grid_rows = int((y_max - y_min) / cloth_resolution) + 1

    # [A1修复] 动态限制，5000→均匀粗化
    MAX_GRID = 5000
    actual_res = cloth_resolution
    if grid_cols > MAX_GRID or grid_rows > MAX_GRID:
        scale = max(grid_cols, grid_rows) / MAX_GRID
        actual_res = cloth_resolution * scale
        grid_cols = int((x_max - x_min) / actual_res) + 1
        grid_rows = int((y_max - y_min) / actual_res) + 1

    # 布料网格
    cloth_grid = np.full((grid_rows, grid_cols), np.inf)
    col_indices = ((points[:, 0] - x_min) / actual_res).astype(int)
    row_indices = ((points[:, 1] - y_min) / actual_res).astype(int)

    valid = (col_indices >= 0) & (col_indices < grid_cols) & \
            (row_indices >= 0) & (row_indices < grid_rows)

    for i in np.where(valid)[0]:
        r, c = row_indices[i], col_indices[i]
        if inverted_z[i] < cloth_grid[r, c]:
            cloth_grid[r, c] = inverted_z[i]

    mask_inf = np.isinf(cloth_grid)
    cloth_grid[mask_inf] = np.nan
    cloth = cloth_grid.copy()
    cloth[np.isnan(cloth)] = z_max

    # NOTE: this map is used only by the self-implemented CSF; reported experiments use pdal_tools.ground_filter_pdal, which passes rigidness unchanged to PDAL (no 3.0/1.0 factor).
    rigidness_map = {1: 3.0, 2: 2.0, 3: 1.0}
    ri = rigidness_map.get(rigidness, 2.0)

    for _ in range(iterations):
        cloth_old = cloth.copy()
        # 上下约束
        cloth[1:, :] = np.where(
            np.abs(cloth[1:, :] - cloth[:-1, :]) > ri * actual_res,
            (cloth[1:, :] + cloth[:-1, :]) / 2, cloth[1:, :])
        cloth[:-1, :] = np.where(
            np.abs(cloth[:-1, :] - cloth_old[1:, :]) > ri * actual_res,
            (cloth[:-1, :] + cloth_old[1:, :]) / 2, cloth[:-1, :])
        # 左右约束
        cloth[:, 1:] = np.where(
            np.abs(cloth[:, 1:] - cloth[:, :-1]) > ri * actual_res,
            (cloth[:, 1:] + cloth[:, :-1]) / 2, cloth[:, 1:])
        cloth[:, :-1] = np.where(
            np.abs(cloth[:, :-1] - cloth_old[:, 1:]) > ri * actual_res,
            (cloth[:, :-1] + cloth_old[:, 1:]) / 2, cloth[:, :-1])
        # 不能穿透
        cloth = np.maximum(cloth, cloth_grid)

    # 分类
    cloth_values = np.full(len(points), np.nan)
    for i in np.where(valid)[0]:
        r, c = row_indices[i], col_indices[i]
        cloth_values[i] = cloth[r, c]

    dist_to_cloth = inverted_z - cloth_values
    ground_mask = dist_to_cloth < class_threshold
    return ground_mask


# 参数扫描
params = [
    ("极精细", 0.3, 0.2, 3),
    ("精细", 0.5, 0.3, 2),
    ("精细-软", 0.5, 0.5, 1),
    ("平衡", 1.0, 0.3, 2),
    ("平衡-软", 1.0, 0.5, 1),
    ("中等", 1.5, 0.5, 2),
    ("中等-软", 1.5, 0.8, 1),
    ("粗放", 2.0, 0.5, 2),
    ("粗放-软", 2.0, 1.0, 1),
    ("宽松", 3.0, 0.8, 1),
    ("很宽松", 4.0, 1.0, 1),
    ("陡坡特化", 5.0, 1.2, 1),
]

print(f"\n{'参数组':<14} {'res':>5} {'thr':>5} {'rig':>3} {'地面点':>10} {'P':>7} {'R':>7} {'F1':>7} {'t(s)':>7}")
print("-" * 72)

best = None
results = []
for label, cr, ct, ri in params:
    t0 = time.time()
    try:
        pg = self_csf_filter(points, cloth_resolution=cr, class_threshold=ct, rigidness=ri)
        t = time.time() - t0

        tp = int((pg & usgs_ground).sum())
        fp = int((pg & ~usgs_ground).sum())
        fn = int((~pg & usgs_ground).sum())
        prec = tp / max(tp+fp, 1)
        rec = tp / max(tp+fn, 1)
        f1 = 2*prec*rec/max(prec+rec, 1e-10)

        results.append({"label": label, "res": cr, "thr": ct, "rig": ri,
                        "n": int(pg.sum()), "P": round(prec,4), "R": round(rec,4),
                        "F1": round(f1,4), "t": round(t,1)})

        marker = "↑NEW" if best and f1 > best["F1"] + 0.001 else ("≈" if best and abs(f1-best["F1"]) < 0.001 else " ")
        print(f"  [{marker}] {label:<10} {cr:>5.1f} {ct:>5.1f} {ri:>3} {pg.sum():>10,} {prec:>7.4f} {rec:>7.4f} {f1:>7.4f} {t:>6.1f}s")

        if best is None or f1 > best["F1"]:
            best = {"label": label, "P": prec, "R": rec, "F1": f1, "n": int(pg.sum()),
                    "res": cr, "thr": ct, "rig": ri, "t": t}
    except Exception as e:
        t = time.time() - t0
        print(f"  [X] {label:<10} ERROR: {str(e)[:60]}")
        results.append({"label": label, "error": str(e), "t": round(t,1)})

# 汇总
print(f"\n{'='*80}")
print(f"A1 结果汇总")
print(f"{'='*80}")

old_f1 = 0.163
old_prec = 0.280
old_rec = 0.114

if best:
    improvement_f1 = (best["F1"] - old_f1) / old_f1 * 100
    improvement_rec = (best["R"] - old_rec) / old_rec * 100
    print(f"\n{'指标':<20} {'修复前(v3)':>12} {'修复后(最优)':>12} {'提升':>12}")
    print("-" * 58)
    print(f"{'F1':<20} {old_f1:>12.4f} {best['F1']:>12.4f} {improvement_f1:>+11.1f}%")
    print(f"{'Precision':<20} {old_prec:>12.4f} {best['P']:>12.4f} {(best['P']-old_prec)/old_prec*100:>+11.1f}%")
    print(f"{'Recall':<20} {old_rec:>12.4f} {best['R']:>12.4f} {improvement_rec:>+11.1f}%")
    print(f"\n最优参数: res={best['res']}, thr={best['thr']}, rig={best['rig']}")
    print(f"地面点: {best['n']:,} ({best['n']/n_total*100:.1f}%)")

pdal_f1 = 0.607
if best:
    gap_before = pdal_f1 - old_f1
    gap_after = pdal_f1 - best["F1"]
    print(f"\n{'='*80}")
    print(f"自研CSF vs PDAL CSF 差距")
    print(f"{'='*80}")
    print(f"  修复前差距: {gap_before:.4f} (自研{old_f1:.4f} vs PDAL{pdal_f1:.4f})")
    print(f"  修复后差距: {gap_after:.4f} (自研{best['F1']:.4f} vs PDAL{pdal_f1:.4f})")
    print(f"  差距缩小:   {gap_before-gap_after:.4f} ({(gap_before-gap_after)/gap_before*100:.1f}%)")

# 保存
report = {
    "task": "A1: Grid constraint fix validation",
    "change": "grid limit 2000→5000 with dynamic coarsening",
    "date": time.strftime("%Y-%m-%d %H:%M"),
    "baseline_before": {"F1": old_f1, "Precision": old_prec, "Recall": old_rec},
    "results": results,
}
if best:
    report["best"] = best
    report["improvement"] = {"F1_pct": round(improvement_f1, 1), "Recall_pct": round(improvement_rec, 1),
                             "gap_to_pdal_before": round(gap_before, 4), "gap_to_pdal_after": round(gap_after, 4)}

with open(OUT_DIR / "a1_report.json", 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print(f"\n报告已保存: {OUT_DIR / 'a1_report.json'}")
print("A1 完成。")
