"""
双Agent (Planner+Worker) 全场景实验运行器
=========================================
与 runner.py 中的单Agent结果做对比。
"""

import json
import os
import sys
import time
import csv
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
DATA_DIR = PROJECT_ROOT / "data" / "raw"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


SCENARIOS = [
    {
        "name": "场景1-格式转换",
        "task": "把这份LAS点云文件用las_info读取元数据，然后转换成LAZ压缩格式，最后验证输出文件。请先分析数据特性再处理。",
    },
    {
        "name": "场景2-坐标转换",
        "task": "把这份LAS点云文件转换到WGS84经纬度坐标系（EPSG:4326）。请先用las_info读取原始CRS信息。注意：此数据的CRS可能未定义（投影坐标），las_info会提示坐标范围和地形类型。如果CRS未定义，根据坐标范围（X~571000m, Y~4186000m）推断源坐标系——常见为NAD83 UTM Zone 10N (EPSG:26910)或WGS84 UTM Zone 10N (EPSG:32610)——使用transform_crs的source_epsg参数指定。转换后验证输出。",
    },
    {
        "name": "场景3-地面滤波",
        "task": "对这份点云做地面滤波：先用las_info分析点云特性（密度、高程范围、地形特征），然后根据分析结果选择合适的CSF参数（cloth_resolution, class_threshold, rigidness）。输出地面点和非地面点两个文件，验证结果。",
    },
    {
        "name": "场景4-DEM生成",
        "task": "从这份点云生成DEM和DSM：先用las_info了解点云密度，根据密度选择合适的分辨率（建议点间距的2-3倍）。先生成地面滤波，再用地面点生成DEM，用全部点生成DSM。验证输出。",
    },
    {
        "name": "场景5-点云抽稀",
        "task": "对这份点云做抽稀：先用las_info分析当前密度，然后先用体素抽稀（voxel_size根据密度选择），再用随机抽稀达到最终目标密度约10 pts/m²。验证输出。",
    },
    {
        "name": "场景6-全流程",
        "task": "对这份原始LAS点云执行完整的测绘内业处理流程：1)用las_info了解数据 2)格式转换为LAZ 3)如果CRS已知，坐标系转换（注意：数据可能CRS未定义，如果无法确定源坐标系则跳过此步并说明理由）4)地面滤波（自适应参数，数据约293万点、陡峭山地+密集城区）5)生成DEM 6)生成统计报告。每步验证输出。如果某步失败，尝试调整参数重试。",
    },
]


def run_dual_agent_scenario(scenario: dict, data_file: str) -> dict:
    """运行单个场景的双Agent实验"""
    from agent.multi_agent import run_dual_agent

    name = scenario["name"]
    sc_dir = OUTPUT_DIR / name / "dual_agent"
    if sc_dir.exists():
        import shutil
        shutil.rmtree(str(sc_dir))
    sc_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    try:
        result = run_dual_agent(
            task=scenario["task"],
            data_file=data_file,
            output_dir=str(sc_dir),
        )
        elapsed = time.time() - t0
        return {
            "场景": name,
            "方法": "双Agent(Planner+Worker)",
            "运行": 1,
            "耗时_秒": round(elapsed, 2),
            "成功": result.get("success", False),
            "计划步数": result.get("steps_completed", 0),
            "Planner规划步数": result.get("planner_planning_steps", 0),
            "Worker执行步数": result.get("worker_execution_steps", 0),
            "Planner审核步数": result.get("planner_review_steps", 0),
            "总Agent步数": (
                result.get("planner_planning_steps", 0) +
                result.get("worker_execution_steps", 0) +
                result.get("planner_review_steps", 0)
            ),
            "输出摘要": result.get("summary", "")[:500] if result.get("summary") else str(result.get("worker_output", ""))[:500],
            "计划详情": json.dumps(result.get("plan", []), ensure_ascii=False),
        }
    except Exception as e:
        elapsed = time.time() - t0
        return {
            "场景": name,
            "方法": "双Agent(Planner+Worker)",
            "运行": 1,
            "耗时_秒": round(elapsed, 2),
            "成功": False,
            "计划步数": 0,
            "Planner规划步数": 0,
            "Worker执行步数": 0,
            "Planner审核步数": 0,
            "总Agent步数": 0,
            "输出摘要": str(e)[:500],
            "计划详情": "[]",
        }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="运行双Agent全场景实验")
    parser.add_argument("data_file", help="输入LAS文件路径")
    parser.add_argument("--scenario", type=str, help="只运行指定场景（可选）")
    args = parser.parse_args()

    data_file = args.data_file
    if not os.path.exists(data_file):
        print(f"错误: 数据文件不存在: {data_file}")
        sys.exit(1)

    scenarios = SCENARIOS
    if args.scenario:
        scenarios = [s for s in SCENARIOS if args.scenario in s["name"]]

    results = []
    for sc in scenarios:
        name = sc["name"]
        print(f"\n{'='*60}")
        print(f"  [双Agent] {name}")
        print(f"{'='*60}")

        r = run_dual_agent_scenario(sc, data_file)
        results.append(r)

        status = "[OK]" if r["成功"] else "[FAIL]"
        print(f"  {status} {r['耗时_秒']}秒")
        print(f"  Planner规划: {r['Planner规划步数']}步 | Worker执行: {r['Worker执行步数']}步 | Planner审核: {r['Planner审核步数']}步")
        print(f"  计划步骤: {r['计划步数']}")
        if r.get("计划详情") and r["计划详情"] != "[]":
            try:
                plan = json.loads(r["计划详情"])
                for i, s in enumerate(plan):
                    print(f"    {i+1}. {s['tool']} | {s.get('params', {})}")
            except:
                pass

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = RESULTS_DIR / f"dual_agent_results_{timestamp}.csv"
    json_path = RESULTS_DIR / "dual_agent_latest.json"

    # CSV (不含计划详情列，太长)
    csv_fields = ["场景", "方法", "运行", "耗时_秒", "成功", "计划步数",
                   "Planner规划步数", "Worker执行步数", "Planner审核步数",
                   "总Agent步数", "输出摘要"]
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"  双Agent实验结果已保存:")
    print(f"  CSV: {csv_path}")
    print(f"  JSON: {json_path}")
    print(f"{'='*60}")

    # 快速摘要
    success_count = sum(1 for r in results if r["成功"])
    avg_time = sum(r["耗时_秒"] for r in results) / len(results) if results else 0
    print(f"\n  成功: {success_count}/{len(results)}")
    print(f"  平均耗时: {avg_time:.1f}s")
    print()

    return results


if __name__ == "__main__":
    main()
