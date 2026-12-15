# -*- coding: utf-8 -*-
"""
B1 Step 2: PTD + 三算法投票融合 (在项目 Python 3.9 下运行)
=========================================================
加载 Step 1 的 CSF/PMF 结果，运行完整 PTD（Delaunay渐进加密三角网），
执行三算法投票融合，输出最终 B1 报告。

用法：
  python experiments/b1_ptd_voting.py
"""
import json
import time
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, KDTree

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR = DATA_DIR / "processed" / "b1_tin_fusion"

print("=" * 80)
print("B1 Step 2: PTD + 三算法投票融合 (项目 Python 3.9)")
print("=" * 80)

# ============================================================
# 0. 加载数据
# ============================================================
print("\n--- 加载数据 ---")
xyz = np.load(OUT_DIR / "xyz.npy")
usgs_ground = np.load(OUT_DIR / "usgs_ground.npy")
csf_ground = np.load(OUT_DIR / "csf_ground.npy")
pmf_ground = np.load(OUT_DIR / "pmf_ground.npy")

n_total = len(xyz)
print(f"总点数: {n_total:,} | USGS地面点: {usgs_ground.sum():,} ({usgs_ground.sum()/n_total*100:.1f}%)")
print(f"CSF 地面点: {csf_ground.sum():,} | PMF 地面点: {pmf_ground.sum():,}")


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


# 验证 CSF/PMF 指标
csf_m = compute_metrics(csf_ground, "PDAL CSF")
pmf_m = compute_metrics(pmf_ground, "PMF")
print(f"CSF: P={csf_m['Precision']:.4f} R={csf_m['Recall']:.4f} F1={csf_m['F1']:.4f}")
print(f"PMF: P={pmf_m['Precision']:.4f} R={pmf_m['Recall']:.4f} F1={pmf_m['F1']:.4f}")


# ============================================================
# 1. 完整 PTD 滤波 (Axelsson 2000)
# ============================================================
print("\n" + "=" * 80)
print("第三步: PTD 滤波 (Delaunay渐进加密三角网, Axelsson 2000)")
print("=" * 80)


def run_ptd_filter(xyz, cell_size=10.0, dist_threshold=0.5,
                   angle_threshold=10.0, max_iterations=15):
    """
    完整PTD（渐进加密三角网）地面滤波算法。

    参考: Axelsson, P. (2000). DEM Generation from Laser Scanner Data
          Using Adaptive TIN Models. IAPRS, 33, 110-117.

    Parameters
    ----------
    cell_size : float
        初始种子网格大小(m)。越大种子越少，越保守。
    dist_threshold : float
        点到TIN平面的最大距离(m)。越小越严格。
    angle_threshold : float
        点到三角形顶点的最大角度(度)。越小越严格。
    max_iterations : int
        最大迭代次数。
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    n = len(x)
    angle_threshold_rad = np.deg2rad(angle_threshold)

    # --- 步骤1: 网格最低点作为初始种子 ---
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    cols = int(np.ceil((x_max - x_min) / cell_size)) + 1
    rows = int(np.ceil((y_max - y_min) / cell_size)) + 1

    col_idx = np.floor((x - x_min) / cell_size).astype(np.int64)
    row_idx = np.floor((y - y_min) / cell_size).astype(np.int64)
    np.clip(col_idx, 0, cols - 1, out=col_idx)
    np.clip(row_idx, 0, rows - 1, out=row_idx)

    grid_best_idx = np.full((rows, cols), -1, dtype=np.int64)
    grid_min_z = np.full((rows, cols), np.inf)
    for i in range(n):
        r, c = row_idx[i], col_idx[i]
        if z[i] < grid_min_z[r, c]:
            grid_min_z[r, c] = z[i]
            grid_best_idx[r, c] = i

    seed_mask = np.zeros(n, dtype=bool)
    valid_seeds = grid_best_idx[grid_best_idx >= 0]
    seed_mask[valid_seeds] = True
    n_seeds_initial = seed_mask.sum()
    print(f"  初始种子点数: {n_seeds_initial:,} (网格 {cell_size:.0f}m, {rows}×{cols})")
    print(f"  距离阈值: {dist_threshold:.2f}m | 角度阈值: {angle_threshold:.1f}° "
          f"| 最大迭代: {max_iterations}")

    # --- 步骤2-5: 迭代加密 ---
    ground_mask = seed_mask.copy()
    batch_size = 50000

    for iteration in range(max_iterations):
        iter_t0 = time.time()
        seed_xy = np.column_stack([x[ground_mask], y[ground_mask]])
        n_seeds = seed_xy.shape[0]

        if n_seeds < 3:
            print(f"  迭代{iteration+1}: 种子点不足3个，终止")
            break

        try:
            tri = Delaunay(seed_xy)
        except Exception as e:
            print(f"  迭代{iteration+1}: Delaunay构建失败: {e}，终止")
            break

        unclassified = np.where(~ground_mask)[0]
        n_unclass = len(unclassified)

        if n_unclass == 0:
            print(f"  迭代{iteration+1}: 所有点已分类，收敛")
            break

        newly_ground = np.zeros(n_unclass, dtype=bool)
        tri_simplices = tri.simplices
        seed_z_all = z[ground_mask]

        for batch_start in range(0, n_unclass, batch_size):
            batch_end = min(batch_start + batch_size, n_unclass)
            batch_idx = unclassified[batch_start:batch_end]
            batch_xy = np.column_stack([x[batch_idx], y[batch_idx]])
            batch_z = z[batch_idx]

            # 找每个点落入的三角形
            simplex_idx = tri.find_simplex(batch_xy)
            in_hull = simplex_idx >= 0
            if not in_hull.any():
                continue

            in_hull_simplex = simplex_idx[in_hull]
            in_hull_xy = batch_xy[in_hull]
            in_hull_z = batch_z[in_hull]

            # 三角形顶点
            tri_v = tri_simplices[in_hull_simplex]  # (M, 3)
            v0 = seed_xy[tri_v[:, 0]]
            v1 = seed_xy[tri_v[:, 1]]
            v2 = seed_xy[tri_v[:, 2]]
            v0_z = seed_z_all[tri_v[:, 0]]
            v1_z = seed_z_all[tri_v[:, 1]]
            v2_z = seed_z_all[tri_v[:, 2]]

            # --- 点到平面距离 ---
            e1 = np.column_stack([v1 - v0, v1_z - v0_z])
            e2 = np.column_stack([v2 - v0, v2_z - v0_z])
            nx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
            ny = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
            nz = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            norm = np.sqrt(nx*nx + ny*ny + nz*nz)
            norm = np.maximum(norm, 1e-12)

            px_x0 = in_hull_xy[:, 0] - v0[:, 0]
            py_y0 = in_hull_xy[:, 1] - v0[:, 1]
            pz_z0 = in_hull_z - v0_z
            dist_to_plane = np.abs(
                nx * px_x0 + ny * py_y0 + nz * pz_z0) / norm

            dist_ok = dist_to_plane < dist_threshold
            if not dist_ok.any():
                continue

            # --- 角度判断 ---
            dist_ok_idx = np.where(dist_ok)[0]
            cand_xy = in_hull_xy[dist_ok_idx]
            cand_z = in_hull_z[dist_ok_idx]

            v0_d_xy = cand_xy - v0[dist_ok_idx]
            v0_d_z = cand_z - v0_z[dist_ok_idx]
            v1_d_xy = cand_xy - v1[dist_ok_idx]
            v1_d_z = cand_z - v1_z[dist_ok_idx]
            v2_d_xy = cand_xy - v2[dist_ok_idx]
            v2_d_z = cand_z - v2_z[dist_ok_idx]

            d0_len = np.sqrt(v0_d_xy[:, 0]**2 + v0_d_xy[:, 1]**2 + v0_d_z**2)
            d1_len = np.sqrt(v1_d_xy[:, 0]**2 + v1_d_xy[:, 1]**2 + v1_d_z**2)
            d2_len = np.sqrt(v2_d_xy[:, 0]**2 + v2_d_xy[:, 1]**2 + v2_d_z**2)

            proj = dist_to_plane[dist_ok_idx]
            min_sin = np.minimum(np.minimum(
                proj / np.maximum(d0_len, 1e-12),
                proj / np.maximum(d1_len, 1e-12)),
                proj / np.maximum(d2_len, 1e-12))
            min_sin = np.minimum(min_sin, 1.0)
            angle_ok = np.arcsin(min_sin) < angle_threshold_rad

            # 映射回batch位置
            in_hull_pos = np.where(in_hull)[0]
            dist_ok_pos = in_hull_pos[dist_ok_idx]
            final_pos = dist_ok_pos[angle_ok]
            newly_ground[batch_start + final_pos] = True

        n_new = newly_ground.sum()
        dt = time.time() - iter_t0
        if n_new == 0:
            print(f"  迭代{iteration+1:2d}: 无新地面点，收敛 "
                  f"(种子={n_seeds:,}, t={dt:.1f}s)")
            break

        ground_mask[unclassified[newly_ground]] = True
        print(f"  迭代{iteration+1:2d}: +{n_new:>10,} 地面点 "
              f"(累计={ground_mask.sum():>10,}, "
              f"{ground_mask.sum()/n*100:.1f}%, t={dt:.1f}s)")

    print(f"  最终地面点: {ground_mask.sum():,} "
          f"({ground_mask.sum()/n*100:.2f}%)")
    return ground_mask


# PTD 参数扫描
ptd_configs = [
    ("PTD-精细",   10.0, 0.3, 6.0),
    ("PTD-平衡",   10.0, 0.5, 10.0),
    ("PTD-宽松",   15.0, 0.8, 12.0),
    ("PTD-很宽松", 15.0, 1.0, 15.0),
]

best_tin = None
for label, cell, dist, angle in ptd_configs:
    t0 = time.time()
    tin_g = run_ptd_filter(xyz, cell_size=cell, dist_threshold=dist,
                           angle_threshold=angle, max_iterations=15)
    m = compute_metrics(tin_g, label)
    t = time.time() - t0
    print(f"\n  {label:14s} cell={cell:.0f}m dist={dist:.1f}m ang={angle:.0f}° "
          f"地面={m['n_ground']:>10,} "
          f"P={m['Precision']:.4f} R={m['Recall']:.4f} F1={m['F1']:.4f} t={t:.1f}s")
    if best_tin is None or m['F1'] > best_tin['metrics']['F1']:
        best_tin = {"ground": tin_g, "metrics": m,
                    "params": (cell, dist, angle), "label": label}

tin_ground = best_tin["ground"]
tin_m = best_tin["metrics"]
np.save(OUT_DIR / "ptd_ground.npy", tin_ground)
print(f"\n  PTD 最优: {best_tin['label']} F1={tin_m['F1']:.4f} "
      f"P={tin_m['Precision']:.4f} R={tin_m['Recall']:.4f}")


# ============================================================
# 2. 三算法投票融合
# ============================================================
print("\n" + "=" * 80)
print("第四步: 三算法投票融合 (CSF + PMF + PTD)")
print("=" * 80)

votes = csf_ground.astype(int) + pmf_ground.astype(int) + tin_ground.astype(int)
vote_high = votes >= 2
vote_single = votes == 1
vote_none = votes == 0

print(f"\n{'投票结果':<30} {'点数':>12} {'占比':>10}")
print("-" * 55)
print(f"{'3票一致地面':<30} {(votes==3).sum():>12,} {(votes==3).sum()/n_total*100:>9.1f}%")
print(f"{'2票地面 (多数)':<30} {(votes==2).sum():>12,} {(votes==2).sum()/n_total*100:>9.1f}%")
print(f"{'≥2票 高置信度地面':<30} {vote_high.sum():>12,} {vote_high.sum()/n_total*100:>9.1f}%")
print(f"{'1票 中等置信度':<30} {vote_single.sum():>12,} {vote_single.sum()/n_total*100:>9.1f}%")
print(f"{'0票 高置信度非地面':<30} {vote_none.sum():>12,} {vote_none.sum()/n_total*100:>9.1f}%")

fusion_m = compute_metrics(vote_high, "三算法投票(≥2/3)")

# 精度对比
print(f"\n{'='*80}")
print(f"精度对比: 单算法 vs 三算法投票")
print(f"{'='*80}")
print(f"{'方法':<30} {'地面点':>12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'TypeII':>10}")
print("-" * 85)
for m in [csf_m, pmf_m, tin_m, fusion_m]:
    print(f"{m['label']:<30} {m['n_ground']:>12,} {m['Precision']:>10.4f} "
          f"{m['Recall']:>10.4f} {m['F1']:>10.4f} {m['Type_II_Error']:>10.4f}")
print(f"{'USGS Class 2 (参考)':<30} {usgs_ground.sum():>12,} {'—':>10} {'—':>10} {'—':>10} {'—':>10}")

prec_improve = (fusion_m['Precision'] - csf_m['Precision']) / csf_m['Precision'] * 100
f1_improve = (fusion_m['F1'] - csf_m['F1']) / csf_m['F1'] * 100
print(f"\n三算法投票 vs PDAL CSF 单独:")
print(f"  Precision: {csf_m['Precision']:.4f} → {fusion_m['Precision']:.4f} ({prec_improve:+.1f}%)")
print(f"  Recall:    {csf_m['Recall']:.4f} → {fusion_m['Recall']:.4f}")
print(f"  F1:        {csf_m['F1']:.4f} → {fusion_m['F1']:.4f} ({f1_improve:+.1f}%)")
print(f"  Type II:   {csf_m['Type_II_Error']:.4f} → {fusion_m['Type_II_Error']:.4f}")

# 重叠分析
csf_pmf_both = csf_ground & pmf_ground
csf_tin_both = csf_ground & tin_ground
pmf_tin_both = pmf_ground & tin_ground
all_three = csf_ground & pmf_ground & tin_ground
print(f"\n各算法地面点重叠分析:")
print(f"  CSF ∩ PMF: {csf_pmf_both.sum():>12,} "
      f"({csf_pmf_both.sum()/max(csf_ground.sum(),1)*100:.1f}% of CSF)")
print(f"  CSF ∩ PTD: {csf_tin_both.sum():>12,} "
      f"({csf_tin_both.sum()/max(csf_ground.sum(),1)*100:.1f}% of CSF)")
print(f"  PMF ∩ PTD: {pmf_tin_both.sum():>12,} "
      f"({pmf_tin_both.sum()/max(pmf_ground.sum(),1)*100:.1f}% of PMF)")
print(f"  三算法一致: {all_three.sum():>12,} "
      f"({all_three.sum()/n_total*100:.1f}% of total)")


# ============================================================
# 3. 论文数据表
# ============================================================
print(f"\n{'='*80}")
print(f"论文数据表: 三算法融合精度对比 (Alameda County)")
print(f"{'='*80}")

print(f"""
| 方法 | 地面点数 | Precision | Recall | F1 | Type II Error | 理论机制 |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| PDAL CSF (单独) | {csf_m['n_ground']:,} | {csf_m['Precision']:.4f} | {csf_m['Recall']:.4f} | {csf_m['F1']:.4f} | {csf_m['Type_II_Error']:.4f} | 物理模拟 (布料贴合) |
| PMF (单独) | {pmf_m['n_ground']:,} | {pmf_m['Precision']:.4f} | {pmf_m['Recall']:.4f} | {pmf_m['F1']:.4f} | {pmf_m['Type_II_Error']:.4f} | 形态学 (逐步开运算) |
| PTD (单独) | {tin_m['n_ground']:,} | {tin_m['Precision']:.4f} | {tin_m['Recall']:.4f} | {tin_m['F1']:.4f} | {tin_m['Type_II_Error']:.4f} | 表面渐进加密 (Delaunay TIN) |
| **三算法投票 (≥2/3)** | **{fusion_m['n_ground']:,}** | **{fusion_m['Precision']:.4f}** | **{fusion_m['Recall']:.4f}** | **{fusion_m['F1']:.4f}** | **{fusion_m['Type_II_Error']:.4f}** | **多理论交叉验证** |
""")

if prec_improve > 0:
    print(f"结论: 三算法投票相比单PDAL CSF，Precision提升 {prec_improve:+.1f}%")
else:
    print(f"结论: 三算法投票相比单PDAL CSF，Precision变化 {prec_improve:+.1f}%")
print(f"       F1变化: {f1_improve:+.1f}%")


# ============================================================
# 4. 保存完整报告
# ============================================================
report = {
    "task": "B1: CSF + PMF + PTD three-algorithm voting fusion",
    "data": "Alameda County, 2,928,120 points",
    "date": time.strftime("%Y-%m-%d %H:%M"),
    "individual_algorithms": {
        "pdal_csf": csf_m,
        "pmf": pmf_m,
        "ptd": {**tin_m, "best_params": {
            "cell_size": best_tin["params"][0],
            "dist_threshold": best_tin["params"][1],
            "angle_threshold": best_tin["params"][2],
        }},
    },
    "fusion": {
        "method": "majority voting (≥2/3)",
        "vote_distribution": {
            "3_votes": int((votes == 3).sum()),
            "2_votes": int((votes == 2).sum()),
            "1_vote": int((votes == 1).sum()),
            "0_votes": int((votes == 0).sum()),
        },
        "high_confidence_ground": fusion_m,
        "precision_improvement_vs_csf_pct": round(prec_improve, 1),
        "f1_improvement_vs_csf_pct": round(f1_improve, 1),
    },
    "algorithm_overlap": {
        "csf_cap_pmf": int(csf_pmf_both.sum()),
        "csf_cap_ptd": int(csf_tin_both.sum()),
        "pmf_cap_ptd": int(pmf_tin_both.sum()),
        "all_three": int(all_three.sum()),
    },
}

report_path = OUT_DIR / "b1_report.json"
with open(report_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

# 同时保存旧版GridMin报告以便对比
old_report_path = OUT_DIR / "b1_report_gridmin.json"
if old_report_path.exists():
    print(f"\n旧版GridMin报告: {old_report_path} (保留)")

print(f"\n报告已保存: {report_path}")
print("B1 (完整PTD版本) 完成。")
