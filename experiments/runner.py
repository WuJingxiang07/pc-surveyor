"""
实验运行器
========
自动化运行 Agent 和传统脚本，记录结果到 CSV
"""

import json
import os
import subprocess
import sys
import time
import csv
from pathlib import Path
from datetime import datetime

# 确保项目根目录在 Python 搜索路径中
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
BASELINE_DIR = PROJECT_ROOT / "experiments" / "baseline"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
DATA_DIR = PROJECT_ROOT / "data" / "raw"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_agent_task(task_input: str, data_file: str, scenario_name: str, run_id: int = 1):
    """运行 Agent 任务"""
    from agent.agent_core import create_agent, strip_emoji

    executor = create_agent(verbose=False)

    sc_dir = OUTPUT_DIR / scenario_name / f"agent_run{run_id}"
    # 清理旧数据避免文件混淆
    if sc_dir.exists():
        import shutil
        shutil.rmtree(str(sc_dir))
    sc_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    success = False
    error = None
    output_text = ""
    steps = 0

    try:
        result = executor.invoke(
            {"input": f"{task_input}\n\n数据文件路径: {data_file}\n输出目录: {sc_dir}"}
        )
        output_text = strip_emoji(result.get("output", ""))
        success = True
        # 从 intermediate_steps 统计工具调用次数
        steps = len(result.get("intermediate_steps", []))
    except Exception as e:
        error = str(e)

    elapsed = time.time() - t0

    return {
        "场景": scenario_name,
        "方法": "LLM Agent",
        "运行": run_id,
        "耗时_秒": round(elapsed, 2),
        "成功": success,
        "估算步数": steps,
        "输出摘要": output_text[:500] if output_text else error,
    }


def run_baseline_task(scenario_module: str, data_file: str, scenario_name: str):
    """运行传统脚本基线"""
    sc_dir = OUTPUT_DIR / scenario_name / "baseline"
    sc_dir.mkdir(parents=True, exist_ok=True)

    script_path = BASELINE_DIR / f"{scenario_module}.py"
    cmd = f'python "{script_path}" "{data_file}" "{sc_dir}"'

    t0 = time.time()
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              encoding='gbk', errors='replace', timeout=120)
        success = result.returncode == 0
        # 优先用 stderr（错误信息），否则用 stdout（脚本自己的输出）
        if result.stderr:
            summary = result.stderr[:500]
        elif result.stdout:
            summary = result.stdout[:500]
        else:
            summary = "成功完成（无输出）"
    except subprocess.TimeoutExpired:
        success = False
        summary = "超时（>120秒）"
    except Exception as e:
        success = False
        summary = str(e)[:500]

    elapsed = time.time() - t0

    return {
        "场景": scenario_name,
        "方法": "传统脚本",
        "运行": 1,
        "耗时_秒": round(elapsed, 2),
        "成功": success,
        "估算步数": 0,  # 传统脚本无Agent步数概念
        "输出摘要": summary,
    }


# ============================================================
# 实验场景定义
# ============================================================

SCENARIOS = [
    {
        "name": "场景1-格式转换",
        "agent_task": "把这份LAS点云文件用las_info读取元数据，然后转换成LAZ压缩格式，最后验证输出文件。请先分析数据特性再处理。",
        "baseline": "scenario1_convert",
    },
    {
        "name": "场景2-坐标转换",
        "agent_task": "把这份LAS点云文件转换到WGS84经纬度坐标系（EPSG:4326）。请先用las_info读取原始CRS信息。注意：此数据的CRS可能未定义（投影坐标），las_info会提示坐标范围和地形类型。如果CRS未定义，根据坐标范围（X~571000m, Y~4186000m）推断源坐标系——常见为NAD83 UTM Zone 10N (EPSG:26910)或WGS84 UTM Zone 10N (EPSG:32610)——使用transform_crs的source_epsg参数指定。转换后验证输出。",
        "baseline": "scenario2_transform",
    },
    {
        "name": "场景3-地面滤波",
        "agent_task": "对这份点云做地面滤波：先用las_info分析点云特性（密度、高程范围、地形特征），然后根据分析结果选择合适的CSF参数（cloth_resolution, class_threshold, rigidness）。输出地面点和非地面点两个文件，验证结果。",
        "baseline": "scenario3_filter",
    },
    {
        "name": "场景4-DEM生成",
        "agent_task": "从这份点云生成DEM和DSM：先用las_info了解点云密度，根据密度选择合适的分辨率（建议点间距的2-3倍）。生成两个GeoTIFF文件，验证输出。",
        "baseline": "scenario4_dem",
    },
    {
        "name": "场景5-点云抽稀",
        "agent_task": "对这份点云做抽稀：先用las_info分析当前密度，然后先用体素抽稀（voxel_size根据密度选择），再用随机抽稀达到最终目标密度约10 pts/m²。验证输出。",
        "baseline": "scenario5_decimate",
    },
    {
        "name": "场景6-全流程",
        "agent_task": "对这份原始LAS点云执行完整的测绘内业处理流程：1)用las_info了解数据 2)格式转换为LAZ 3)如果CRS已知，坐标系转换（注意：数据可能CRS未定义，如果无法确定源坐标系则跳过此步并说明理由）4)地面滤波（自适应参数，数据约293万点、陡峭山地+密集城区）5)生成DEM 6)生成统计报告。每步验证输出。如果某步失败，尝试调整参数重试。",
        "baseline": "scenario6_pipeline",
    },
]


def run_all_experiments(data_file: str, agent_runs: int = 3):
    """运行所有实验"""
    results = []

    for sc in SCENARIOS:
        name = sc["name"]
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")

        # Agent 运行多次
        for run_id in range(1, agent_runs + 1):
            print(f"  [Agent] Run {run_id}/{agent_runs}...")
            r = run_agent_task(sc["agent_task"], data_file, name, run_id)
            results.append(r)
            status = "[OK]" if r["成功"] else "[FAIL]"
            print(f"    {status} {r['耗时_秒']}秒, {r.get('估算步数',0)}步")

        # 传统脚本运行1次
        print(f"  [Baseline] Running...")
        r = run_baseline_task(sc["baseline"], data_file, name)
        results.append(r)
        status = "[OK]" if r["成功"] else "[FAIL]"
        print(f"    {status} {r['耗时_秒']}秒")

    # 保存结果
    csv_path = RESULTS_DIR / f"experiment_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    json_path = RESULTS_DIR / "latest_results.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"  实验结果已保存:")
    print(f"  CSV: {csv_path}")
    print(f"  JSON: {json_path}")
    print(f"{'='*60}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="运行 Agent vs 传统脚本 对比实验")
    parser.add_argument("data_file", help="输入LAS文件路径")
    parser.add_argument("--runs", type=int, default=3, help="Agent每个场景的运行次数（默认3次）")
    parser.add_argument("--scenario", type=str, help="只运行指定场景（可选）")

    args = parser.parse_args()

    if args.scenario:
        SCENARIOS[:] = [s for s in SCENARIOS if args.scenario in s["name"]]

    if not os.path.exists(args.data_file):
        print(f"错误: 数据文件不存在: {args.data_file}")
        sys.exit(1)

    run_all_experiments(args.data_file, args.runs)
