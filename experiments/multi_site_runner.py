# -*- coding: utf-8 -*-
"""
多站点Agent验证实验
=================
在4个数据集（Alameda真实 + 3个合成多地形）上运行全部6个场景，
记录成功率和精度指标。
"""
import sys, os, json, time
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.runner import run_agent_task, run_baseline_task

# 通用场景定义（不硬编码特定数据集特征）
SCENARIOS_GENERIC = [
    {
        "name": "场景1-格式转换",
        "agent_task": "把这份LAS点云文件用las_info读取元数据，然后转换成LAZ压缩格式，最后验证输出文件。请先分析数据特性再处理。",
        "baseline": "scenario1_convert",
    },
    {
        "name": "场景2-坐标转换",
        "agent_task": "把这份LAS点云文件转换到WGS84经纬度坐标系（EPSG:4326）。请先用las_info读取原始CRS信息。如果CRS未定义，根据坐标范围推断UTM投影带并指定source_epsg。转换后验证输出。",
        "baseline": "scenario2_transform",
    },
    {
        "name": "场景3-地面滤波",
        "agent_task": "对这份点云做地面滤波：先用las_info分析点云特性（密度、高程范围、地形特征），然后根据分析结果选择合适的CSF参数（cloth_resolution, class_threshold, rigidness）。输出地面点和非地面点两个文件，验证结果。使用地面滤波质量评估工具检查结果。",
        "baseline": "scenario3_filter",
    },
    {
        "name": "场景4-DEM生成",
        "agent_task": "从这份点云生成DEM和DSM：先用las_info了解点云密度，根据密度选择合适的分辨率（建议点间距的2-3倍）。生成两个GeoTIFF文件，验证输出。",
        "baseline": "scenario4_dem",
    },
    {
        "name": "场景5-点云抽稀",
        "agent_task": "对这份点云做抽稀：先用las_info分析当前密度，然后先用体素抽稀（voxel_size根据密度选择），再用随机抽稀达到目标密度。验证输出。",
        "baseline": "scenario5_decimate",
    },
    {
        "name": "场景6-全流程",
        "agent_task": "对这份LAS点云执行完整的测绘内业处理流程：1)用las_info了解数据 2)格式转换为LAZ 3)分析CRS并进行坐标系转换 4)地面滤波（根据las_info的地形分析自适应选择CSF参数）5)生成DEM 6)生成统计报告。每步验证输出。如果某步失败，尝试调整参数重试。",
        "baseline": "scenario6_pipeline",
    },
]

DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "multi_site"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("Alameda_真实", DATA_DIR / "alameda_urban_merged.las", "真实LiDAR, 293万点, 陡峭城区"),
    ("Chicago_平坦城区", DATA_DIR / "flat_urban_chicago.las", "合成, 24.6万点, 平坦+建筑"),
    ("Kansas_农田乡村", DATA_DIR / "farmland_rural_kansas.las", "合成, 17.3万点, 微起伏+农田"),
    ("Colorado_山地森林", DATA_DIR / "mountain_forest_colorado.las", "合成, 16.5万点, 陡坡+森林"),
]

AGENT_RUNS = 1  # 每场景Agent运行次数

results = []
t0_total = time.time()

for ds_name, ds_path, ds_desc in DATASETS:
    if not ds_path.exists():
        print(f"[SKIP] {ds_name}: file not found: {ds_path}")
        continue

    print(f"\n{'='*70}")
    print(f"数据集: {ds_name} — {ds_desc}")
    print(f"文件: {ds_path}")
    print(f"{'='*70}")

    for sc in SCENARIOS_GENERIC:
        name = sc["name"]
        print(f"\n  --- {name} ---")

        # Agent runs
        for run_id in range(1, AGENT_RUNS + 1):
            t0 = time.time()
            print(f"    [Agent] Run {run_id}...", end=" ", flush=True)
            r = run_agent_task(sc["agent_task"], str(ds_path), f"multi_{ds_name}/{name}", run_id)
            r["数据集"] = ds_name
            r["数据描述"] = ds_desc
            r["场景名称"] = name
            elapsed = time.time() - t0
            results.append(r)
            status = "OK" if r["成功"] else "FAIL"
            print(f"{status} {elapsed:.0f}s")

        # Baseline
        t0 = time.time()
        print(f"    [Baseline]...", end=" ", flush=True)
        r = run_baseline_task(sc["baseline"], str(ds_path), f"multi_{ds_name}/{name}")
        r["数据集"] = ds_name
        r["数据描述"] = ds_desc
        r["场景名称"] = name
        elapsed = time.time() - t0
        results.append(r)
        status = "OK" if r["成功"] else "FAIL"
        print(f"{status} {elapsed:.0f}s")

# Save results
total_elapsed = time.time() - t0_total
print(f"\n{'='*70}")
print(f"全部实验完成! 总耗时: {total_elapsed:.0f}s ({total_elapsed/60:.1f}min)")
print(f"总实验数: {len(results)}")
print(f"{'='*70}")

# Summary
from collections import Counter
status_counts = Counter()
for r in results:
    key = f"{r.get('数据集','')}/{r.get('场景名称','')}/{r.get('方法','')}"
    status_counts[r["成功"]] += 1

print(f"\n成功: {status_counts.get(True, 0)} | 失败: {status_counts.get(False, 0)}")

# Save
out_path = RESULTS_DIR / f"multi_site_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# Also save latest
latest_path = RESULTS_DIR / "latest_results.json"
with open(latest_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"结果已保存: {out_path}")

# Print summary table
print(f"\n{'='*70}")
print("结果汇总")
print(f"{'='*70}")
print(f"{'数据集':<25} {'场景':<15} {'方法':<12} {'成功':<6} {'耗时(s)':<10}")
print("-" * 70)
for r in results:
    print(f"{r.get('数据集',''):<25} {r.get('场景名称',''):<15} {r.get('方法',''):<12} "
          f"{'OK' if r['成功'] else 'FAIL':<6} {r.get('耗时_秒',0):<10.1f}")
