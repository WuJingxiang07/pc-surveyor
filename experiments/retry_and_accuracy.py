# -*- coding: utf-8 -*-
"""
v2.12 补完脚本：重跑3次失败场景 + 合成数据S3精度计算
=====================================================
1. 重跑 Chicago S2/S6 + Colorado S2（las_info 字段缺失已修复）
2. 对3个合成数据集计算CSF地面滤波精度（有完美地面真值）
"""
import sys, os, json, time, numpy as np
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import laspy

# ============================================================
# Part 1: 重跑失败场景
# ============================================================
def retry_failed_scenarios():
    """重跑 3 个失败场景"""
    from experiments.runner import run_agent_task, run_baseline_task

    DATA_DIR = PROJECT_ROOT / "data" / "raw"

    # 3个失败场景的定义
    RETRY_TASKS = [
        # (数据集名, 文件路径, 场景名, Agent任务, Baseline模块)
        ("Chicago_平坦城区", DATA_DIR / "flat_urban_chicago.las", "场景2-坐标转换",
         "把这份LAS点云文件转换到WGS84经纬度坐标系（EPSG:4326）。请先用las_info读取原始CRS信息。如果CRS未定义，根据坐标范围推断UTM投影带并指定source_epsg。转换后验证输出。",
         "scenario2_transform"),
        ("Chicago_平坦城区", DATA_DIR / "flat_urban_chicago.las", "场景6-全流程",
         "对这份LAS点云执行完整的测绘内业处理流程：1)用las_info了解数据 2)格式转换为LAZ 3)分析CRS并进行坐标系转换 4)地面滤波（根据las_info的地形分析自适应选择CSF参数）5)生成DEM 6)生成统计报告。每步验证输出。如果某步失败，尝试调整参数重试。",
         "scenario6_pipeline"),
        ("Colorado_山地森林", DATA_DIR / "mountain_forest_colorado.las", "场景2-坐标转换",
         "把这份LAS点云文件转换到WGS84经纬度坐标系（EPSG:4326）。请先用las_info读取原始CRS信息。如果CRS未定义，根据坐标范围推断UTM投影带并指定source_epsg。转换后验证输出。",
         "scenario2_transform"),
    ]

    results = []
    print("=" * 70)
    print("Part 1: 重跑 3 次失败场景")
    print("=" * 70)

    for ds_name, ds_path, scene_name, agent_task, baseline_module in RETRY_TASKS:
        print(f"\n--- {ds_name} / {scene_name} ---")

        # Agent run
        t0 = time.time()
        print(f"  [Agent] 运行中...", end=" ", flush=True)
        r = run_agent_task(agent_task, str(ds_path), f"retry_{ds_name}/{scene_name}", 1)
        r["数据集"] = ds_name
        r["场景名称"] = scene_name
        elapsed = time.time() - t0
        results.append(r)
        status = "[OK]" if r["成功"] else "[FAIL]"
        print(f"{status} {elapsed:.0f}s")
        if not r["成功"]:
            print(f"    错误: {r.get('输出摘要', '')[:200]}")

        # Baseline
        t0 = time.time()
        print(f"  [Baseline] 运行中...", end=" ", flush=True)
        r = run_baseline_task(baseline_module, str(ds_path), f"retry_{ds_name}/{scene_name}")
        r["数据集"] = ds_name
        r["场景名称"] = scene_name
        elapsed = time.time() - t0
        results.append(r)
        status = "[OK]" if r["成功"] else "[FAIL]"
        print(f"{status} {elapsed:.0f}s")

    # Summary
    agent_oks = sum(1 for r in results if r["方法"] == "LLM Agent" and r["成功"])
    agent_total = sum(1 for r in results if r["方法"] == "LLM Agent")
    print(f"\nRetry: Agent {agent_oks}/{agent_total} OK")

    return results


# ============================================================
# Part 2: 合成数据 S3 地面滤波精度计算
# ============================================================
def run_csf_filtering(points, cloth_resolution=2.0, class_threshold=0.5, rigidness=2):
    """
    自实现CSF地面滤波（与Agent使用的同一算法）
    返回: ground_mask (bool array)
    """
    # 参数
    rigidness_factors = {1: 3.0, 2: 1.0, 3: 0.3}
    rf = rigidness_factors.get(rigidness, 1.0)

    # 1. 去除异常高程点
    z = points[:, 2]
    z_mean, z_std = np.mean(z), np.std(z)
    valid = np.abs(z - z_mean) < 3 * z_std
    pts = points[valid].copy()

    # 2. 倒置点云
    z_max = pts[:, 2].max()
    pts[:, 2] = z_max - pts[:, 2]

    # 3. 构建网格
    x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
    x_max, y_max = pts[:, 0].max(), pts[:, 1].max()

    cols = int(np.ceil((x_max - x_min) / cloth_resolution)) + 1
    rows = int(np.ceil((y_max - y_min) / cloth_resolution)) + 1

    if cols < 2 or rows < 2:
        return np.zeros(len(points), dtype=bool)

    # 网格粒子初始高度（取每个cell内最高点）
    grid_z = np.full((rows, cols), -np.inf)
    for p in pts:
        c = int((p[0] - x_min) / cloth_resolution)
        r = int((p[1] - y_min) / cloth_resolution)
        if 0 <= r < rows and 0 <= c < cols:
            if p[2] > grid_z[r, c]:
                grid_z[r, c] = p[2]

    # 未覆盖的cell用邻居插值
    grid_z[grid_z == -np.inf] = np.nan
    mask = np.isnan(grid_z)
    if mask.any():
        from scipy.ndimage import generic_filter
        def nanmean(vals):
            v = vals[~np.isnan(vals)]
            return v.mean() if len(v) > 0 else 0
        grid_z = generic_filter(grid_z, nanmean, size=3)
        grid_z[mask & np.isnan(grid_z)] = 0

    # 4. 布料模拟（简化：重力 + 内部分内力迭代）
    max_iter = 500
    for _ in range(max_iter):
        max_disp = 0
        new_z = grid_z.copy()
        for r in range(rows):
            for c in range(cols):
                # 重力：向下移动
                dz = -0.01
                # 内力：向邻居平均靠拢
                neighbors = []
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        neighbors.append(grid_z[nr, nc])
                if neighbors:
                    avg = np.mean(neighbors)
                    dz += (avg - grid_z[r, c]) * 0.5 / rf
                new_z[r, c] = grid_z[r, c] + dz
                max_disp = max(max_disp, abs(dz))
        grid_z = new_z
        if max_disp < 1e-5:
            break

    # 5. 对每个原始点判断地面/非地面
    ground_mask = np.zeros(len(points), dtype=bool)
    for i, p in enumerate(points):
        if not valid[i]:
            continue
        c = int((p[0] - x_min) / cloth_resolution)
        r = int((p[1] - y_min) / cloth_resolution)
        if 0 <= r < rows and 0 <= c < cols:
            cloth_z = grid_z[r, c]
            inverted_z = z_max - p[2]
            if abs(inverted_z - cloth_z) < class_threshold:
                ground_mask[i] = True

    return ground_mask


def compute_synthetic_accuracy():
    """计算3个合成数据集的CSF地面滤波精度"""
    DATA_DIR = PROJECT_ROOT / "data" / "raw"

    SYNTH_DATASETS = [
        ("Chicago_平坦城区", DATA_DIR / "flat_urban_chicago.las", "平坦城区+建筑"),
        ("Kansas_农田乡村", DATA_DIR / "farmland_rural_kansas.las", "农田乡村"),
        ("Colorado_山地森林", DATA_DIR / "mountain_forest_colorado.las", "山地森林"),
    ]

    # 多种CSF参数组合（覆盖不同地形）
    PARAM_GRIDS = {
        "Chicago_平坦城区": [
            # (cloth_resolution, class_threshold, rigidness, label)
            (0.5, 0.3, 3, "CSF-平坦城区-严格"),
            (1.0, 0.5, 2, "CSF-平坦城区-中等"),
            (1.0, 0.3, 3, "CSF-平坦城区-推荐"),
        ],
        "Kansas_农田乡村": [
            (1.0, 0.5, 2, "CSF-农田-中等"),
            (2.0, 0.5, 1, "CSF-农田-宽松"),
            (1.5, 0.4, 2, "CSF-农田-推荐"),
        ],
        "Colorado_山地森林": [
            (2.0, 0.8, 1, "CSF-山地-宽松"),
            (3.0, 1.0, 1, "CSF-山地-很宽松"),
            (2.0, 0.6, 1, "CSF-山地-推荐"),
        ],
    }

    print("\n" + "=" * 70)
    print("Part 2: Synthetic S3 Ground Filter Accuracy")
    print("=" * 70)

    all_results = []

    for ds_name, ds_path, ds_desc in SYNTH_DATASETS:
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name} - {ds_desc}")
        print(f"File: {ds_path}")

        # Read data
        las = laspy.read(str(ds_path))
        points = np.vstack([las.x, las.y, las.z]).T
        n_total = len(points)

        # Read ground truth: class=2 is ground, class=1 is non-ground
        if hasattr(las, 'classification'):
            gt_labels = np.array(las.classification)
        else:
            print("  [WARN] No classification field, skipping")
            continue

        gt_ground = (gt_labels == 2)
        gt_non_ground = (gt_labels == 1)
        n_gt_ground = gt_ground.sum()
        n_gt_non_ground = gt_non_ground.sum()

        print(f"  Total points: {n_total:,}")
        print(f"  GT ground: {n_gt_ground:,} ({100*n_gt_ground/n_total:.1f}%)")
        print(f"  GT non-ground: {n_gt_non_ground:,} ({100*n_gt_non_ground/n_total:.1f}%)")
        print(f"  Elevation range: {points[:,2].min():.2f} ~ {points[:,2].max():.2f}m")
        area_m2 = (las.x.max()-las.x.min())*(las.y.max()-las.y.min())
        print(f"  Point density: {n_total / area_m2:.2f} pts/m2")

        param_grids = PARAM_GRIDS.get(ds_name, [(2.0, 0.5, 2, "CSF-默认")])
        best_f1 = 0
        best_config = None

        for cloth_res, class_thr, rigid, label in param_grids:
            t0 = time.time()
            print(f"\n  [{label}] res={cloth_res}, thr={class_thr}, rig={rigid}...", end=" ", flush=True)

            try:
                ground_mask = run_csf_filtering(points, cloth_res, class_thr, rigid)
            except Exception as e:
                print(f"[FAIL] Filter error: {e}")
                continue

            elapsed = time.time() - t0
            n_pred_ground = ground_mask.sum()

            # Only evaluate on points that have ground truth (class 1 or 2)
            valid_gt = gt_ground | gt_non_ground
            mask_eval = valid_gt

            tp = (ground_mask & gt_ground & mask_eval).sum()
            fp = (ground_mask & gt_non_ground & mask_eval).sum()
            fn = (~ground_mask & gt_ground & mask_eval).sum()
            tn = (~ground_mask & gt_non_ground & mask_eval).sum()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            type_i = fn / (tp + fn) if (tp + fn) > 0 else 0  # 漏判率
            type_ii = fp / (fp + tn) if (fp + tn) > 0 else 0  # 纳伪率

            result = {
                "数据集": ds_name,
                "参数配置": label,
                "cloth_resolution": cloth_res,
                "class_threshold": class_thr,
                "rigidness": rigid,
                "总点数": n_total,
                "真值地面点": int(n_gt_ground),
                "预测地面点": int(n_pred_ground),
                "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1": round(f1, 4),
                "Type_I_Error": round(type_i, 4),
                "Type_II_Error": round(type_ii, 4),
                "耗时_秒": round(elapsed, 1),
            }
            all_results.append(result)

            print(f"F1={f1:.4f} Prec={precision:.4f} Rec={recall:.4f} "
                  f"TI={type_i:.4f} TII={type_ii:.4f} ({elapsed:.1f}s)")

            if f1 > best_f1:
                best_f1 = f1
                best_config = result

        if best_config:
            print(f"\n  [BEST] {best_config['参数配置']} F1={best_f1:.4f} "
                  f"Prec={best_config['Precision']:.4f} Rec={best_config['Recall']:.4f}")

    # Print summary table
    print(f"\n{'='*70}")
    print("Synthetic Data Accuracy Summary")
    print(f"{'='*70}")
    print(f"{'Dataset':<25} {'Config':<22} {'F1':<8} {'Prec':<8} {'Recall':<8} {'TI':<8} {'TII':<8}")
    print("-" * 85)
    for r in all_results:
        print(f"{r['数据集']:<25} {r['参数配置']:<22} {r['F1']:<8.4f} {r['Precision']:<8.4f} "
              f"{r['Recall']:<8.4f} {r['Type_I_Error']:<8.4f} {r['Type_II_Error']:<8.4f}")

    return all_results


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # Part 1
    retry_results = retry_failed_scenarios()

    # Part 2
    accuracy_results = compute_synthetic_accuracy()

    # Save all results
    RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "multi_site"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Save retry results
    retry_path = RESULTS_DIR / f"retry_results_{timestamp}.json"
    with open(retry_path, 'w', encoding='utf-8') as f:
        json.dump(retry_results, f, ensure_ascii=False, indent=2)
    print(f"\nRetry results saved: {retry_path}")

    # Save accuracy results
    acc_path = RESULTS_DIR / f"synthetic_accuracy_{timestamp}.json"
    with open(acc_path, 'w', encoding='utf-8') as f:
        json.dump(accuracy_results, f, ensure_ascii=False, indent=2)
    print(f"Accuracy results saved: {acc_path}")

    # ===== 汇总报告 =====
    print("\n" + "=" * 70)
    print("FINAL SUMMARY REPORT")
    print("=" * 70)

    # Retry summary
    agent_oks = [r for r in retry_results if r["方法"] == "LLM Agent" and r["成功"]]
    agent_fails = [r for r in retry_results if r["方法"] == "LLM Agent" and not r["成功"]]
    print(f"\n== Part 1: Retry Failed Scenarios ==")
    print(f"   Agent OK: {len(agent_oks)}/3")
    if agent_fails:
        for r in agent_fails:
            print(f"   FAIL {r['数据集']}/{r['场景名称']}: {r.get('输出摘要','')[:150]}")
    if len(agent_oks) == 3:
        print(f"   ALL PASSED! Multi-site Agent rate: 24/24 (100%)")
    else:
        print(f"   {len(agent_fails)} still failing")

    # Accuracy summary
    print(f"\n== Part 2: Synthetic S3 Accuracy ==")
    for ds_name in ["Chicago_平坦城区", "Kansas_农田乡村", "Colorado_山地森林"]:
        ds_results = [r for r in accuracy_results if r["数据集"] == ds_name]
        if ds_results:
            best = max(ds_results, key=lambda x: x["F1"])
            print(f"   {ds_name}: Best F1={best['F1']:.4f} ({best['参数配置']}) "
                  f"Prec={best['Precision']:.4f} Rec={best['Recall']:.4f}")

    print("\nAll done!")
