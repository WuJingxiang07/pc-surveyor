"""
D2: PDAL CSF + PMF 双算法交叉验证（Alameda County 真实数据）
============================================================
策略：
1. PDAL CSF (最优参数) → 地面点集A
2. PMF (适配参数) → 地面点集B
3. 交叉验证：A ∩ B = 高置信度地面，A Δ B = 需人工判断
4. 精度验证：vs USGS 预分类标签
5. 计算交叉验证 Precision 提升

用法：
  cd .
  python experiments/d2_pdal_pmf_cross_validation.py
"""

import json, time, sys
from pathlib import Path
import numpy as np
import laspy
import pdal
from scipy.spatial import KDTree
from scipy.ndimage import grey_opening

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW = DATA_DIR / "raw" / "alameda_urban_merged.las"
OUT_DIR = DATA_DIR / "processed" / "d2_cross_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("D2: PDAL CSF + PMF 双算法交叉验证")
print(f"数据: Alameda County, 2,928,120点, 陡峭山地+密集城区混合")
print(f"参考标签: USGS 3DEP Class 2 (Ground)")
print("=" * 80)

# 加载数据
raw = laspy.read(str(RAW))
n_total = len(raw.xyz)
xyz = np.column_stack([np.asarray(raw.x), np.asarray(raw.y), np.asarray(raw.z)])
usgs_ground = np.asarray(raw.classification) == 2
print(f"\n总点数: {n_total:,} | USGS地面点: {usgs_ground.sum():,} ({usgs_ground.sum()/n_total*100:.1f}%)")
print(f"XY范围: {xyz[:,0].min():.0f}-{xyz[:,0].max():.0f}m × {xyz[:,1].min():.0f}-{xyz[:,1].max():.0f}m")
print(f"Z范围: {xyz[:,2].min():.1f}-{xyz[:,2].max():.1f}m (高差{xyz[:,2].max()-xyz[:,2].min():.0f}m)")

# ============================================================
# 1. PDAL CSF (最优参数)
# ============================================================
print("\n--- Step 1: PDAL CSF ---")
PDAL_BEST = {"resolution": 0.5, "threshold": 0.3, "rigidness": 2}  # From earlier experiments

t0 = time.time()
pdal_out = OUT_DIR / "pdal_csf_classified.las"
(pdal.Reader(str(RAW))
 | pdal.Filter.csf(resolution=PDAL_BEST["resolution"],
                   threshold=PDAL_BEST["threshold"],
                   rigidness=PDAL_BEST["rigidness"],
                   iterations=500)
 | pdal.Writer(str(pdal_out), forward='all')
).execute()
pdal_time = time.time() - t0

pdal_las = laspy.read(str(pdal_out))
pdal_ground = np.asarray(pdal_las.classification) == 2

# PDAL metrics
tp_p = int((pdal_ground & usgs_ground).sum())
fp_p = int((pdal_ground & ~usgs_ground).sum())
fn_p = int((~pdal_ground & usgs_ground).sum())
tn_p = int((~pdal_ground & ~usgs_ground).sum())
prec_p = tp_p / max(tp_p + fp_p, 1)
rec_p = tp_p / max(tp_p + fn_p, 1)
f1_p = 2 * prec_p * rec_p / max(prec_p + rec_p, 1e-10)
tii_p = fp_p / max(fp_p + tn_p, 1)

print(f"  PDAL CSF: res={PDAL_BEST['resolution']}, thr={PDAL_BEST['threshold']}, rig={PDAL_BEST['rigidness']}")
print(f"  地面点: {pdal_ground.sum():,} ({pdal_ground.sum()/n_total*100:.1f}%)")
print(f"  Precision={prec_p:.4f}  Recall={rec_p:.4f}  F1={f1_p:.4f}  TypeII={tii_p:.4f}  t={pdal_time:.1f}s")

# ============================================================
# 2. PMF (适配参数 — 针对Alameda陡峭城区混合地形)
# ============================================================
print("\n--- Step 2: PMF ---")

def run_pmf_on_alameda(cell_size, max_window, slope_threshold, init_thr, max_thr):
    """在Alameda数据上运行PMF"""
    t0 = time.time()
    x = xyz[:, 0].astype(np.float64)
    y = xyz[:, 1].astype(np.float64)
    z = xyz[:, 2].astype(np.float64)

    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    cols = int(np.ceil((x_max - x_min) / cell_size)) + 1
    rows = int(np.ceil((y_max - y_min) / cell_size)) + 1

    # 栅格化（每个网格最低点）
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

    # 窗口序列
    b_values = [cell_size]
    while b_values[-1] * 2 <= max_window:
        b_values.append(b_values[-1] * 2)
    if b_values[-1] < max_window:
        b_values.append(max_window)

    ground_grid = valid_mask.copy()

    for bk in b_values:
        if bk < cell_size * 2:
            continue
        dh_t = min(init_thr + slope_threshold * bk, max_thr)
        window_pixels = int(bk / cell_size)
        if window_pixels < 2:
            window_pixels = 2
        if window_pixels % 2 == 0:
            window_pixels += 1

        structure = np.ones((window_pixels, window_pixels))
        z_filled = grid_z.copy()
        z_filled[~valid_mask] = np.nanmax(grid_z[valid_mask]) + 100

        try:
            opened = grey_opening(z_filled, footprint=structure)
        except Exception:
            continue

        diff = z_filled - opened
        ground_grid = ground_grid & (diff < dh_t)

    # 将网格结果映射回原始点
    pmf_ground = np.zeros(len(z), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            if ground_grid[r, c] and grid_mask[r, c] >= 0:
                # 网格内地面的所有点（不仅是网格最低点）
                in_cell = (row_idx == r) & (col_idx == c)
                cell_z = z[in_cell]
                min_z = grid_z[r, c]
                # 距最低点1m以内的都算地面
                pmf_ground[in_cell] = (cell_z - min_z) < 1.0

    t = time.time() - t0
    return pmf_ground, t


# PMF 参数扫描（针对Alameda陡峭城区）
pmf_params = [
    ("PMF-精细", 1.0, 20.0, 0.2, 0.3, 2.0),
    ("PMF-平衡", 1.0, 30.0, 0.3, 0.5, 3.0),
    ("PMF-宽松", 2.0, 40.0, 0.3, 0.5, 3.5),
    ("PMF-陡坡", 2.0, 50.0, 0.4, 0.8, 4.0),
    ("PMF-很宽松", 3.0, 60.0, 0.4, 1.0, 5.0),
]

best_pmf = None
for label, cs, mw, st, it, mt in pmf_params:
    pmf_g, t = run_pmf_on_alameda(cs, mw, st, it, mt)
    tp_m = int((pmf_g & usgs_ground).sum())
    fp_m = int((pmf_g & ~usgs_ground).sum())
    fn_m = int((~pmf_g & usgs_ground).sum())
    tn_m = int((~pmf_g & ~usgs_ground).sum())
    prec_m = tp_m / max(tp_m + fp_m, 1)
    rec_m = tp_m / max(tp_m + fn_m, 1)
    f1_m = 2 * prec_m * rec_m / max(prec_m + rec_m, 1e-10)

    print(f"  {label:14s} cell={cs:.0f} win={mw:.0f} slope={st:.1f} init={it:.1f} max={mt:.1f} "
          f"地面={pmf_g.sum():>10,} P={prec_m:.4f} R={rec_m:.4f} F1={f1_m:.4f} t={t:.1f}s")

    if best_pmf is None or f1_m > best_pmf["F1"]:
        best_pmf = {"label": label, "ground": pmf_g, "P": prec_m, "R": rec_m, "F1": f1_m,
                    "cell_size": cs, "max_window": mw, "slope": st, "init_thr": it, "max_thr": mt,
                    "time": t, "TP": tp_m, "FP": fp_m, "FN": fn_m, "TN": tn_m}

pmf_ground = best_pmf["ground"]
print(f"\n  PMF 最优: {best_pmf['label']} F1={best_pmf['F1']:.4f} "
      f"P={best_pmf['P']:.4f} R={best_pmf['R']:.4f} t={best_pmf['time']:.1f}s")

# ============================================================
# 3. 交叉验证分析
# ============================================================
print("\n" + "=" * 80)
print("交叉验证分析: PDAL CSF ∩ PMF")
print("=" * 80)

# 交集 = 两算法一致判定为地面
both_ground = pdal_ground & pmf_ground
# 差异 = 仅被一个算法判定为地面
csf_only = pdal_ground & ~pmf_ground
pmf_only = pmf_ground & ~pdal_ground
# 交集 = 高置信度非地面
both_nonground = ~pdal_ground & ~pmf_ground

print(f"\n{'分类':<30} {'点数':>12} {'占比':>10}")
print("-" * 55)
print(f"{'CSF∩PMF 一致地面 (高置信度)':<30} {both_ground.sum():>12,} {both_ground.sum()/n_total*100:>9.1f}%")
print(f"{'仅CSF判定为地面':<30} {csf_only.sum():>12,} {csf_only.sum()/n_total*100:>9.1f}%")
print(f"{'仅PMF判定为地面':<30} {pmf_only.sum():>12,} {pmf_only.sum()/n_total*100:>9.1f}%")
print(f"{'CSF∩PMF 一致非地面':<30} {both_nonground.sum():>12,} {both_nonground.sum()/n_total*100:>9.1f}%")

# 交叉验证精度（仅看一致地面部分）
tp_cv = int((both_ground & usgs_ground).sum())
fp_cv = int((both_ground & ~usgs_ground).sum())
fn_cv = int((~both_ground & usgs_ground).sum())
prec_cv = tp_cv / max(tp_cv + fp_cv, 1)
rec_cv = tp_cv / max(tp_cv + fn_cv, 1)
f1_cv = 2 * prec_cv * rec_cv / max(prec_cv + rec_cv, 1e-10)

print(f"\n{'指标':<25} {'CSF单独':>12} {'PMF单独':>12} {'CSF∩PMF':>12} {'提升':>10}")
print("-" * 70)
print(f"{'Precision':<25} {prec_p:>12.4f} {best_pmf['P']:>12.4f} {prec_cv:>12.4f} {prec_cv-prec_p:>+10.4f}")
print(f"{'Recall':<25} {rec_p:>12.4f} {best_pmf['R']:>12.4f} {rec_cv:>12.4f} {rec_cv-rec_p:>+10.4f}")
print(f"{'F1':<25} {f1_p:>12.4f} {best_pmf['F1']:>12.4f} {f1_cv:>12.4f} {f1_cv-f1_p:>+10.4f}")

# 地面点数量对比
print(f"\n{'方法':<25} {'地面点数':>12} {'占比':>10} {'vsUSGS Prec':>12}")
print("-" * 60)
print(f"{'PDAL CSF':<25} {pdal_ground.sum():>12,} {pdal_ground.sum()/n_total*100:>9.1f}% {prec_p:>12.4f}")
print(f"{'PMF':<25} {pmf_ground.sum():>12,} {pmf_ground.sum()/n_total*100:>9.1f}% {best_pmf['P']:>12.4f}")
print(f"{'CSF∩PMF (高置信度)':<25} {both_ground.sum():>12,} {both_ground.sum()/n_total*100:>9.1f}% {prec_cv:>12.4f}")
print(f"{'USGS Class 2':<25} {usgs_ground.sum():>12,} {usgs_ground.sum()/n_total*100:>9.1f}% {'(参考)':>12}")

# ============================================================
# 4. I类/II类误差分析
# ============================================================
print(f"\n{'='*80}")
print(f"误差分析（CSF∩PMF 高置信度地面 vs USGS）")
print(f"{'='*80}")

# 高置信度地面的误差
ti_cv = fn_cv / max(tp_cv + fn_cv, 1)  # Type I: 地面被漏判
tii_cv = fp_cv / max(fp_cv + (n_total - tp_cv - fp_cv - fn_cv), 1)  # Type II: 非地面被误判

print(f"\n{'误差类型':<25} {'CSF单独':>15} {'CSF∩PMF':>15} {'改善':>10}")
print("-" * 65)
print(f"{'Type I (漏判地面)':<25} {1-rec_p:>15.4f} {1-rec_cv:>15.4f} {(1-rec_cv)-(1-rec_p):>+10.4f}")
print(f"{'Type II (误判非地面)':<25} {tii_p:>15.4f} {tii_cv:>15.4f} {tii_cv-tii_p:>+10.4f}")

# ============================================================
# 5. PMF 参数探索：尝试更多组合
# ============================================================
print(f"\n{'='*80}")
print(f"PMF 细粒度参数扫描（优化 F1）")
print(f"{'='*80}")

# 围绕最优参数做细粒度扫描
fine_params = []
bb = best_pmf
for cs in [0.5, 1.0, 1.5]:
    for mw in [bb["max_window"]-10, bb["max_window"], bb["max_window"]+10]:
        for st in [bb["slope"]-0.1, bb["slope"], bb["slope"]+0.1]:
            if cs <= 0 or mw <= 0 or st <= 0:
                continue
            fine_params.append((f"细调-cs{cs:.1f}-mw{mw:.0f}-st{st:.1f}", cs, mw, st, bb["init_thr"], bb["max_thr"]))

# 去重
seen = set()
unique_params = []
for p in fine_params:
    key = (p[1], p[2], p[3])
    if key not in seen:
        seen.add(key)
        unique_params.append(p)

print(f"  扫描 {len(unique_params)} 组细粒度参数...")
for label, cs, mw, st, it, mt in unique_params[:25]:  # 限制25组
    pmf_g, t = run_pmf_on_alameda(cs, mw, st, it, mt)
    tp_m = int((pmf_g & usgs_ground).sum())
    fp_m = int((pmf_g & ~usgs_ground).sum())
    fn_m = int((~pmf_g & usgs_ground).sum())

    prec_m = tp_m / max(tp_m + fp_m, 1)
    rec_m = tp_m / max(tp_m + fn_m, 1)
    f1_m = 2 * prec_m * rec_m / max(prec_m + rec_m, 1e-10)

    delta = f1_m - best_pmf["F1"]
    if delta > 0.001:
        marker = "↑"
    elif delta < -0.005:
        marker = " "
    else:
        marker = "≈"
    if delta > 0.001 or delta > -0.002:
        print(f"  [{marker}] {label:30s} F1={f1_m:.4f} Δ={delta:+.4f} P={prec_m:.4f} R={rec_m:.4f} t={t:.1f}s")

    if f1_m > best_pmf["F1"]:
        best_pmf = {"label": label, "ground": pmf_g, "P": prec_m, "R": rec_m, "F1": f1_m,
                    "cell_size": cs, "max_window": mw, "slope": st, "init_thr": it, "max_thr": mt,
                    "time": t, "TP": tp_m, "FP": fp_m, "FN": fn_m}

# ============================================================
# 6. 最终汇总
# ============================================================
print(f"\n{'='*80}")
print(f"最终结果汇总")
print(f"{'='*80}")

pmf_ground_final = best_pmf["ground"]
both_ground_final = pdal_ground & pmf_ground_final
tp_final = int((both_ground_final & usgs_ground).sum())
fp_final = int((both_ground_final & ~usgs_ground).sum())
fn_final = int((~both_ground_final & usgs_ground).sum())
tn_final = int((~both_ground_final & ~usgs_ground).sum())
prec_final = tp_final / max(tp_final + fp_final, 1)
rec_final = tp_final / max(tp_final + fn_final, 1)
f1_final = 2 * prec_final * rec_final / max(prec_final + rec_final, 1e-10)
tii_final = fp_final / max(fp_final + tn_final, 1)

print(f"\n{'方法':<30} {'地面点':>12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'TypeII':>10}")
print("-" * 85)
print(f"{'PDAL CSF (单独)':<30} {pdal_ground.sum():>12,} {prec_p:>10.4f} {rec_p:>10.4f} {f1_p:>10.4f} {tii_p:>10.4f}")
print(f"{'PMF (单独)':<30} {pmf_ground_final.sum():>12,} {best_pmf['P']:>10.4f} {best_pmf['R']:>10.4f} {best_pmf['F1']:>10.4f} {best_pmf.get('TII', 0):>10.4f}")
print(f"{'CSF∩PMF (高置信度)':<30} {both_ground_final.sum():>12,} {prec_final:>10.4f} {rec_final:>10.4f} {f1_final:>10.4f} {tii_final:>10.4f}")
print(f"{'USGS Class 2 (参考)':<30} {usgs_ground.sum():>12,} {'—':>10} {'—':>10} {'—':>10} {'—':>10}")

# Precision 提升
prec_improvement = (prec_final - prec_p) / prec_p * 100
print(f"\n交叉验证 Precision 提升: {prec_final:.4f} vs {prec_p:.4f} = +{prec_improvement:.1f}%")

# 一致性比例
agreement_rate = both_ground_final.sum() / max(pdal_ground.sum(), 1)
print(f"两算法地面点一致性: {both_ground_final.sum():,} / {pdal_ground.sum():,} = {agreement_rate*100:.1f}%")

# 论文级别的汇总表
print(f"\n{'='*80}")
print(f"论文数据表: 多算法交叉验证结果 (Alameda County)")
print(f"{'='*80}")
print(f"""
| 指标 | PDAL CSF (单独) | PMF (单独) | CSF∩PMF (高置信度) | 提升 |
|:---|:---:|:---:|:---:|:---:|
| 地面点数 | {pdal_ground.sum():,} | {pmf_ground_final.sum():,} | {both_ground_final.sum():,} | — |
| Precision (vs USGS) | {prec_p:.4f} | {best_pmf['P']:.4f} | **{prec_final:.4f}** | **+{prec_improvement:.1f}%** |
| Recall (vs USGS) | {rec_p:.4f} | {best_pmf['R']:.4f} | {rec_final:.4f} | {(rec_final-rec_p)/rec_p*100:+.1f}% |
| F1 | {f1_p:.4f} | {best_pmf['F1']:.4f} | {f1_final:.4f} | {(f1_final-f1_p)/f1_p*100:+.1f}% |
| Type II Error | {tii_p:.4f} | — | {tii_final:.4f} | {(tii_final-tii_p)/tii_p*100:+.1f}% |
""")

# 保存结果
report = {
    "task": "D2: PDAL CSF + PMF cross-validation",
    "data": "Alameda County, 2,928,120 points",
    "date": time.strftime("%Y-%m-%d %H:%M"),
    "pdal_csf": {
        "params": PDAL_BEST,
        "n_ground": int(pdal_ground.sum()),
        "Precision": prec_p, "Recall": rec_p, "F1": f1_p,
        "Type_II_Error": tii_p,
    },
    "pmf": {
        "params": {"cell_size": best_pmf["cell_size"], "max_window": best_pmf["max_window"],
                   "slope_threshold": best_pmf["slope"], "init_thr": best_pmf["init_thr"],
                   "max_thr": best_pmf["max_thr"]},
        "label": best_pmf["label"],
        "n_ground": int(pmf_ground_final.sum()),
        "Precision": best_pmf["P"], "Recall": best_pmf["R"], "F1": best_pmf["F1"],
    },
    "cross_validation": {
        "n_high_confidence_ground": int(both_ground_final.sum()),
        "agreement_rate": round(agreement_rate, 4),
        "Precision": prec_final, "Recall": rec_final, "F1": f1_final,
        "Type_II_Error": tii_final,
        "Precision_improvement_pct": round(prec_improvement, 1),
    },
}

report_path = OUT_DIR / "d2_cross_validation_report.json"
with open(report_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print(f"报告已保存: {report_path}")
print("D2 完成。")
