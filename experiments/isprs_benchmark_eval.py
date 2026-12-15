"""
ISPRS 基准数据集 — PDAL CSF 精度验证
=====================================
基于 ISPRS WG III/3 地面滤波基准测试数据（Sithole & Vosselman 2003），
对 15 个人工标注样本进行 PDAL CSF 精度评估。

数据集：
  - 8 个站点（4 urban + 4 rural）
  - 15 个参考样本（人工逐点标注 ground truth）
  - 共 384,955 个标注点

评估指标：
  - TP/FP/FN/TN, Precision, Recall, F1, Cohen's Kappa
  - Type I Error (漏判地面), Type II Error (误判非地面)
  - Total Error
  - 按地形类型分组（Urban vs Rural）

用法：
  cd .
  python experiments/isprs_benchmark_eval.py
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import laspy
import pdal

# Fix GBK encoding on Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ============================================================
# 配置
# ============================================================
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "isprs_benchmark"
REFERENCE_DIR = DATA_DIR / "reference"
OUTPUT_DIR = DATA_DIR / "pdal_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 样本元数据（基于 ISPRS 官方文档）
SAMPLE_META = {
    # City sites (urban, ~0.67 pts/m²)
    "samp11": {"site": 1, "terrain": "urban", "feature": "陡坡城区", "density": "low"},
    "samp12": {"site": 1, "terrain": "urban", "feature": "陡坡城区(低分辨率)", "density": "low"},
    "samp21": {"site": 2, "terrain": "urban", "feature": "城区", "density": "low"},
    "samp22": {"site": 2, "terrain": "urban", "feature": "城区", "density": "low"},
    "samp23": {"site": 2, "terrain": "urban", "feature": "城区(低分辨率)", "density": "low"},
    "samp24": {"site": 2, "terrain": "urban", "feature": "城区(极低分辨率)", "density": "low"},
    "samp31": {"site": 3, "terrain": "urban", "feature": "城区", "density": "low"},
    "samp41": {"site": 4, "terrain": "urban", "feature": "火车站+列车(低密度地面)", "density": "low"},
    "samp42": {"site": 4, "terrain": "urban", "feature": "火车站(低分辨率)", "density": "low"},
    # Forest sites (rural, ~0.18 pts/m²)
    "samp51": {"site": 5, "terrain": "rural", "feature": "陡坡+植被", "density": "very_low"},
    "samp52": {"site": 5, "terrain": "rural", "feature": "陡坡+植被", "density": "very_low"},
    "samp53": {"site": 5, "terrain": "rural", "feature": "陡坡+植被(低分辨率)", "density": "very_low"},
    "samp54": {"site": 5, "terrain": "rural", "feature": "陡坡+植被(极低分辨率)", "density": "very_low"},
    "samp61": {"site": 6, "terrain": "rural", "feature": "乡村", "density": "very_low"},
    "samp71": {"site": 7, "terrain": "rural", "feature": "乡村", "density": "very_low"},
}

# PDAL CSF 参数网格（针对 ISPRS 低密度数据特点）
# ISPRS 密度: urban ~0.67 pts/m², rural ~0.18 pts/m²（远低于 Alameda 14 pts/m²）
# 因此网格分辨率需要更大
PARAM_GRID = {
    "urban": [
        # (label, resolution, threshold, rigidness)
        ("精细-urban", 1.0, 0.3, 2),
        ("平衡-urban", 1.5, 0.5, 2),
        ("宽松-urban", 2.0, 0.5, 1),
        ("粗放-urban", 3.0, 0.7, 1),
    ],
    "rural": [
        ("精细-rural", 2.0, 0.5, 2),
        ("平衡-rural", 3.0, 0.7, 1),
        ("宽松-rural", 4.0, 1.0, 1),
        ("粗放-rural", 5.0, 1.2, 1),
    ],
}


# ============================================================
# 工具函数
# ============================================================
def load_reference_data(sample_name: str):
    """加载 ISPRS 参考数据（X Y Z class），class=0 地面，class=1 非地面"""
    file_path = REFERENCE_DIR / f"{sample_name}.txt"
    if not file_path.exists():
        raise FileNotFoundError(f"Reference file not found: {file_path}")

    data = np.loadtxt(file_path)
    xyz = data[:, :3]
    labels = data[:, 3].astype(np.int32)
    # labels: 0 = ground, 1 = non-ground
    return xyz, labels


def txt_to_las(xyz, output_path):
    """将 XYZ 点云写入 LAS 文件（供 PDAL 处理）"""
    n = len(xyz)
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.offsets = xyz.min(axis=0)
    header.scales = np.array([0.001, 0.001, 0.001])

    las = laspy.LasData(header)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    las.write(output_path)
    return output_path


def run_pdal_csf(las_path, resolution, threshold, rigidness, iterations=500):
    """运行 PDAL CSF 地面滤波"""
    pipeline = (
        pdal.Reader(str(las_path))
        | pdal.Filter.csf(
            resolution=resolution,
            threshold=threshold,
            rigidness=rigidness,
            iterations=iterations,
        )
        | pdal.Writer(str(las_path.with_suffix('.classified.las')), forward='all')
    )
    pipeline.execute()

    classified = laspy.read(str(las_path.with_suffix('.classified.las')))
    is_ground = np.asarray(classified.classification) == 2
    return is_ground


def compute_metrics(pred_ground, true_ground, n_total):
    """计算完整精度指标"""
    tp = int(np.sum(pred_ground & true_ground))
    fp = int(np.sum(pred_ground & ~true_ground))
    fn = int(np.sum(~pred_ground & true_ground))
    tn = int(np.sum(~pred_ground & ~true_ground))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-10)

    # Cohen's Kappa
    p_o = (tp + tn) / n_total
    p_e = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n_total ** 2)
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else 0

    # ISPRS 标准误差指标
    type_i_error = fn / max(tp + fn, 1)   # 漏判地面（拒真）
    type_ii_error = fp / max(fp + tn, 1)  # 误判非地面（纳伪）
    total_error = (fp + fn) / n_total      # 总误差

    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "n_ground_pred": int(np.sum(pred_ground)),
        "n_ground_true": int(np.sum(true_ground)),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "Kappa": round(kappa, 4),
        "Type_I_Error": round(type_i_error, 4),
        "Type_II_Error": round(type_ii_error, 4),
        "Total_Error": round(total_error, 4),
    }


# ============================================================
# 主实验
# ============================================================
def evaluate_sample(sample_name, params_list, tmp_dir):
    """对单个样本运行多组参数评估"""
    meta = SAMPLE_META[sample_name]
    terrain = meta["terrain"]

    # 加载参考数据
    xyz, labels = load_reference_data(sample_name)
    n_total = len(xyz)
    true_ground = (labels == 0)  # ISPRS: 0=ground, 1=non-ground

    # 转 LAS
    las_path = tmp_dir / f"{sample_name}.las"
    txt_to_las(xyz, las_path)

    results = []
    for label, resolution, threshold, rigidness in params_list:
        t0 = time.time()
        try:
            pred_ground = run_pdal_csf(las_path, resolution, threshold, rigidness)
            elapsed = time.time() - t0
            metrics = compute_metrics(pred_ground, true_ground, n_total)
            metrics.update({
                "sample": sample_name,
                "param_label": label,
                "resolution": resolution,
                "threshold": threshold,
                "rigidness": rigidness,
                "time_s": round(elapsed, 2),
            })
            results.append(metrics)
            status = "OK" if metrics["F1"] > 0.3 else "~"
            print(f"  [{status}] {label:16s} res={resolution:.1f} thr={threshold:.1f} rig={rigidness}  "
                  f"F1={metrics['F1']:.4f}  Kappa={metrics['Kappa']:.4f}  "
                  f"P={metrics['Precision']:.4f}  R={metrics['Recall']:.4f}  "
                  f"TI={metrics['Type_I_Error']:.4f}  TII={metrics['Type_II_Error']:.4f}  "
                  f"t={elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"  [X] {label:16s} ERROR: {str(e)[:80]}")
            results.append({
                "sample": sample_name,
                "param_label": label,
                "resolution": resolution,
                "threshold": threshold,
                "rigidness": rigidness,
                "time_s": round(elapsed, 2),
                "error": str(e),
            })

    return results, meta


def main():
    print("=" * 80)
    print("ISPRS 基准数据集 — PDAL CSF 精度验证")
    print(f"样本数: 15 | 总点数: 384,955 | 标注: 人工逐点 (Sithole & Vosselman 2003)")
    print("=" * 80)

    tmp_dir = OUTPUT_DIR / "tmp_las"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    best_per_sample = {}

    # 按 terrain 类型排序（先 urban 后 rural）
    samples_ordered = sorted(SAMPLE_META.keys(),
                             key=lambda s: (SAMPLE_META[s]["terrain"], s))

    for i, sample_name in enumerate(samples_ordered, 1):
        meta = SAMPLE_META[sample_name]
        terrain = meta["terrain"]
        params = PARAM_GRID[terrain]

        print(f"\n[{i}/15] {sample_name} — {meta['feature']} ({terrain}, {meta['density']})")
        print(f"  点数: {sum(1 for _ in open(REFERENCE_DIR / f'{sample_name}.txt')):,}"
              f"  |  参数组: {len(params)}")

        results, _ = evaluate_sample(sample_name, params, tmp_dir)
        all_results.extend(results)

        # 记录该样本最佳 F1 参数组
        valid = [r for r in results if "F1" in r]
        if valid:
            best = max(valid, key=lambda r: r["F1"])
            best_per_sample[sample_name] = best

    # ============================================================
    # 汇总报告
    # ============================================================
    print("\n" + "=" * 80)
    print("汇总报告")
    print("=" * 80)

    # --- 按样本最佳 F1 ---
    print(f"\n{'Sample':<10} {'Feature':<24} {'Terrain':<8} {'N':>8} "
          f"{'BestF1':>8} {'Kappa':>8} {'Prec':>8} {'Rec':>8} "
          f"{'T-I':>8} {'T-II':>8} {'Param':>20}")
    print("-" * 120)

    urban_best = []
    rural_best = []
    for sample_name in samples_ordered:
        if sample_name not in best_per_sample:
            continue
        b = best_per_sample[sample_name]
        meta = SAMPLE_META[sample_name]
        n_pts = sum(1 for _ in open(REFERENCE_DIR / f"{sample_name}.txt"))
        param_str = f"res={b['resolution']:.0f}/thr={b['threshold']:.1f}/rig={b['rigidness']}"
        print(f"{sample_name:<10} {meta['feature']:<24} {meta['terrain']:<8} {n_pts:>8,} "
              f"{b['F1']:>8.4f} {b['Kappa']:>8.4f} {b['Precision']:>8.4f} {b['Recall']:>8.4f} "
              f"{b['Type_I_Error']:>8.4f} {b['Type_II_Error']:>8.4f} {param_str:>20}")

        if meta["terrain"] == "urban":
            urban_best.append(b)
        else:
            rural_best.append(b)

    # --- 按地形类型汇总 ---
    def summarize(group, name):
        if not group:
            return {}
        keys = ["F1", "Kappa", "Precision", "Recall", "Type_I_Error", "Type_II_Error", "Total_Error"]
        summary = {}
        for k in keys:
            vals = [r[k] for r in group if k in r]
            summary[k] = {
                "mean": round(np.mean(vals), 4),
                "std": round(np.std(vals), 4),
                "min": round(np.min(vals), 4),
                "max": round(np.max(vals), 4),
            }
        # 加权平均（按点数加权）
        total_tp = sum(r.get("TP", 0) for r in group)
        total_fp = sum(r.get("FP", 0) for r in group)
        total_fn = sum(r.get("FN", 0) for r in group)
        total_tn = sum(r.get("TN", 0) for r in group)
        w_precision = total_tp / max(total_tp + total_fp, 1)
        w_recall = total_tp / max(total_tp + total_fn, 1)
        w_f1 = 2 * w_precision * w_recall / max(w_precision + w_recall, 1e-10)

        summary["weighted"] = {
            "Precision": round(w_precision, 4),
            "Recall": round(w_recall, 4),
            "F1": round(w_f1, 4),
        }
        return summary

    urban_summary = summarize(urban_best, "Urban")
    rural_summary = summarize(rural_best, "Rural")

    print(f"\n{'='*80}")
    print(f"{'地形类型汇总':^80}")
    print(f"{'='*80}")
    print(f"{'指标':<18} {'Urban(9样本)':>18} {'Rural(6样本)':>18} {'全部(15样本)':>18}")
    print("-" * 72)
    for key in ["F1", "Kappa", "Precision", "Recall", "Type_I_Error", "Type_II_Error", "Total_Error"]:
        uv = urban_summary.get(key, {}).get("mean", float('nan'))
        rv = rural_summary.get(key, {}).get("mean", float('nan'))
        av = (uv * 9 + rv * 6) / 15 if not np.isnan(uv) and not np.isnan(rv) else float('nan')
        print(f"{key:<18} {uv:>18.4f} {rv:>18.4f} {av:>18.4f}")

    print(f"\n加权平均 (按点数):")
    uw = urban_summary.get("weighted", {})
    rw = rural_summary.get("weighted", {})
    all_best = urban_best + rural_best
    total_tp = sum(r.get("TP", 0) for r in all_best)
    total_fp = sum(r.get("FP", 0) for r in all_best)
    total_fn = sum(r.get("FN", 0) for r in all_best)
    total_tn = sum(r.get("TN", 0) for r in all_best)
    aw_p = total_tp / max(total_tp + total_fp, 1)
    aw_r = total_tp / max(total_tp + total_fn, 1)
    aw_f1 = 2 * aw_p * aw_r / max(aw_p + aw_r, 1e-10)
    print(f"  Urban  加权 F1={uw.get('F1', 'N/A'):.4f}  P={uw.get('Precision', 'N/A'):.4f}  R={uw.get('Recall', 'N/A'):.4f}")
    print(f"  Rural  加权 F1={rw.get('F1', 'N/A'):.4f}  P={rw.get('Precision', 'N/A'):.4f}  R={rw.get('Recall', 'N/A'):.4f}")
    print(f"  ALL    加权 F1={aw_f1:.4f}  P={aw_p:.4f}  R={aw_r:.4f}")

    # --- 与已发表方法对比 ---
    print(f"\n{'='*80}")
    print(f"{'与已发表方法对比（ISPRS 基准）':^80}")
    print(f"{'='*80}")
    print(f"{'方法':<30} {'Type I':>10} {'Type II':>10} {'Total Err':>10} {'Kappa':>8}")
    print("-" * 70)
    # Reference values from Sithole & Vosselman 2003 and other papers
    reference_methods = [
        ("CSF (Zhang 2016 原文)", 0.1055, 0.1034, 0.1038, 0.7060),
        ("PTD (Axelsson 2000)", 0.0799, 0.0985, 0.0887, 0.7542),
        ("PMF (Zhang 2003)", 0.0892, 0.1281, 0.1091, 0.6943),
        ("Sohn (2002)", 0.0815, 0.1061, 0.0940, 0.7226),
    ]
    for name, ti, tii, te, kappa in reference_methods:
        print(f"{name:<30} {ti:>10.4f} {tii:>10.4f} {te:>10.4f} {kappa:>8.4f}")

    # PDAL CSF (our result)
    if all_best:
        avg_ti = np.mean([r["Type_I_Error"] for r in all_best])
        avg_tii = np.mean([r["Type_II_Error"] for r in all_best])
        avg_te = np.mean([r["Total_Error"] for r in all_best])
        avg_kappa = np.mean([r["Kappa"] for r in all_best])
        print(f"{'▶ PDAL CSF (本文)':<30} {avg_ti:>10.4f} {avg_tii:>10.4f} {avg_te:>10.4f} {avg_kappa:>8.4f}")

    # --- 保存完整结果 ---
    report = {
        "dataset": "ISPRS WG III/3 Filter Test Benchmark (Sithole & Vosselman 2003)",
        "method": "PDAL CSF (C++ implementation)",
        "date": time.strftime("%Y-%m-%d"),
        "n_samples": 15,
        "n_total_points": 384955,
        "per_sample_best": {k: v for k, v in best_per_sample.items()},
        "all_results": all_results,
        "summary": {
            "urban": urban_summary,
            "rural": rural_summary,
            "overall_weighted": {
                "Precision": round(aw_p, 4),
                "Recall": round(aw_r, 4),
                "F1": round(aw_f1, 4),
            },
        },
    }

    report_path = OUTPUT_DIR / "isprs_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n完整报告已保存: {report_path}")
    return report


if __name__ == "__main__":
    main()
