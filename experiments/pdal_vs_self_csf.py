"""
PDAL CSF vs 自研CSF 精度对比实验
================================
使用 PDAL 3.5.3 新版 Python API（Reader/Filter/Writer + | 管道组合）
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import laspy
import pdal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA_DIR / "raw" / "alameda_urban_merged.las"
OUTPUT_DIR = DATA_DIR / "processed" / "pdal_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_usgs_labels(file_path):
    """读取 USGS 预分类中的 Class 2 (Ground) 标签"""
    las = laspy.read(str(file_path))
    classification = las.classification
    ground_label = np.asarray(classification) == 2
    return ground_label, np.asarray(classification)


def compute_metrics(predicted_ground, true_ground):
    """计算 Precision, Recall, F1, Cohen's Kappa"""
    tp = int(np.sum(predicted_ground & true_ground))
    fp = int(np.sum(predicted_ground & ~true_ground))
    fn = int(np.sum(~predicted_ground & true_ground))
    tn = int(np.sum(~predicted_ground & ~true_ground))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-10)
    total = tp + fp + fn + tn
    p_o = (tp + tn) / total
    p_e = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total ** 2)
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else 0
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "Kappa": round(kappa, 4),
        "地面点数": int(np.sum(predicted_ground)),
        "地面点比例": f"{100*np.sum(predicted_ground)/len(predicted_ground):.1f}%",
    }


def run_pdal_csf_classify(input_file, output_file, cloth_resolution, class_threshold, rigidness, iterations=500):
    """
    PDAL CSF 地面分类（完整输出，保留 classification 维度）
    API: Reader | Filter.csf | Writer
    """
    pipeline = (
        pdal.Reader(str(input_file))
        | pdal.Filter.csf(
            resolution=cloth_resolution,
            threshold=class_threshold,
            rigidness=rigidness,
            iterations=iterations,
        )
        | pdal.Writer(str(output_file), forward='all')
    )
    pipeline.execute()
    return output_file


PARAM_COMBOS = [
    ("平坦城区", 0.5, 0.2, 3),
    ("缓坡丘陵", 2.0, 0.5, 2),
    ("陡峭山地", 5.0, 1.0, 1),
    ("Agent推荐v3", 4.5, 1.2, 1),
    ("Agent推荐v1", 3.0, 0.8, 1),
]


def main():
    print("=" * 70)
    print("PDAL CSF vs 自研CSF 精度对比实验")
    print("数据: Alameda County, 2,928,120点")
    print("=" * 70)

    # 1. 加载标签
    print("\n[1/3] 加载 USGS 地面标签...")
    usgs_ground, usgs_class = load_usgs_labels(RAW_FILE)
    n_total = len(usgs_ground)
    n_usgs = int(usgs_ground.sum())
    print(f"  总点: {n_total:,}  USGS地面: {n_usgs:,} (13.2%)  未分类: {(usgs_class==1).sum():,} (86.6%)")

    # 2. PDAL CSF 分类
    print("\n[2/3] 运行 PDAL CSF (C++ 工业实现，无网格限制)...")
    t0 = time.time()
    pdal_output = OUTPUT_DIR / "pdal_csf_classified.las"
    run_pdal_csf_classify(
        RAW_FILE, pdal_output,
        cloth_resolution=4.5, class_threshold=1.2, rigidness=1
    )
    t_pdal = time.time() - t0
    print(f"  PDAL CSF 完成: {t_pdal:.1f}s")

    # 读 PDAL 结果
    pdal_las = laspy.read(str(pdal_output))
    pdal_ground = np.asarray(pdal_las.classification) == 2
    n_pdal = int(pdal_ground.sum())
    metrics_pdal = compute_metrics(pdal_ground, usgs_ground)

    # 3. 自研 CSF
    print("\n[3/3] 运行自研CSF (Python 简化实现)...")
    from tools.pointcloud_tools import ground_filter as gf_tool

    t0 = time.time()
    self_gnd = OUTPUT_DIR / "self_csf_ground.las"
    self_ng = OUTPUT_DIR / "self_csf_nonground.las"
    gf_tool.func(
        str(RAW_FILE), str(self_gnd), str(self_ng),
        cloth_resolution=4.5, class_threshold=1.2, rigidness=1
    )
    t_self = time.time() - t0
    print(f"  自研CSF 完成: {t_self:.1f}s")

    # 构建自研CSF预测标签（坐标匹配）
    raw_xyz = laspy.read(str(RAW_FILE)).xyz
    self_xyz = laspy.read(str(self_gnd)).xyz
    from scipy.spatial import KDTree
    tree = KDTree(raw_xyz[:, :2])
    _, idx = tree.query(self_xyz[:, :2], k=1)
    self_ground_pred = np.zeros(n_total, dtype=bool)
    self_ground_pred[idx] = True
    n_self = int(self_ground_pred.sum())
    metrics_self = compute_metrics(self_ground_pred, usgs_ground)

    # 4. 多参数组扫描
    print("\n" + "=" * 70)
    print("多参数组 PDAL 扫描")
    print("-" * 60)
    print(f"{'参数组':<16} {'分辨率':>6} {'阈值':>6} {'刚性':>4} {'地面点':>10} {'比例':>8}")
    print("-" * 60)
    for label, cr, ct, ri in PARAM_COMBOS:
        t0 = time.time()
        out = OUTPUT_DIR / f"pdal_{label}.las"
        run_pdal_csf_classify(RAW_FILE, out, cloth_resolution=cr, class_threshold=ct, rigidness=ri)
        t = time.time() - t0
        lg = laspy.read(str(out))
        n_g = int((np.asarray(lg.classification) == 2).sum())
        print(f"{label:<16} {cr:>6.1f} {ct:>6.1f} {ri:>4} {n_g:>10,} {100*n_g/n_total:>7.1f}%  ({t:.1f}s)")

    # 5. 汇总报告
    print("\n" + "=" * 70)
    print("核心对比: PDAL CSF vs 自研CSF (同参数: resolution=4.5, threshold=1.2, rigidness=1)")
    print("-" * 65)
    print(f"{'指标':<20} {'PDAL CSF':>13} {'自研CSF':>13} {'差值':>13}")
    print("-" * 65)
    print(f"{'地面点数':<20} {n_pdal:>13,} {n_self:>13,} {n_pdal-n_self:>+13,}")
    print(f"{'耗时(s)':<20} {t_pdal:>13.1f} {t_self:>13.1f} {t_pdal-t_self:>+13.1f}")
    for key in ['Precision', 'Recall', 'F1', 'Kappa']:
        vp = metrics_pdal[key]
        vs = metrics_self[key]
        print(f"{key:<20} {vp:>13.4f} {vs:>13.4f} {vp-vs:>+13.4f}")
    print("-" * 65)

    F1_improvement = metrics_pdal['F1'] - metrics_self['F1']
    print(f"\nF1 提升: {F1_improvement:+.4f} ({(F1_improvement/metrics_self['F1']*100):+.1f}%)")

    # 保存报告
    report = {
        "数据": "Alameda County 2,928,120点",
        "PDAL": {"耗时_s": round(t_pdal, 1), **metrics_pdal},
        "自研CSF": {"耗时_s": round(t_self, 1), **metrics_self},
        "F1差值": round(F1_improvement, 4),
        "说明": "PDAL C++实现 vs 纯Python自研CSF，同参数对比",
    }
    with open(OUTPUT_DIR / "report.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n报告: {OUTPUT_DIR / 'report.json'}")
    return report


if __name__ == "__main__":
    main()
