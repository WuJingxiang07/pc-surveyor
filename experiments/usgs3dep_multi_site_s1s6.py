# -*- coding: utf-8 -*-
"""
USGS 3DEP Multi-Site S1-S6 Agent Generalization Experiment
===========================================================
Runs all 6 scenarios on 6 representative USGS 3DEP tiles.
Agent-only (no baseline — baselines are dataset-specific scripts).
Each scenario calls the Agent once (1 run per scenario per tile = 36 runs total).

Output: experiments/results/usgs3dep_baselines/multi_site_s1s6.json
"""
import sys, os, json, time, re
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.runner import run_agent_task
from agent.agent_core import create_agent, strip_emoji

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "usgs_3dep"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "usgs3dep_baselines"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── 6 representative tiles covering terrain diversity ──
SELECTED_TILES = [
    ("CO_Plains_2020_13S_FD_0985.laz",        "Flat farmland"),
    ("FL_Miami_2024_313630_0901.laz",          "Coastal flat"),
    ("AZ_Phoenix_Desert_2020_w0333n3690.laz",  "Desert basin"),
    ("SanFrancisco_B23_04250245.laz",          "Dense urban"),
    ("Denver_DRCOG_2020_w0440n4425.laz",       "Urban/suburban (B1 failure)"),
    ("CO_ArapahoNF_2023_40204450.laz",         "Mountain forest (B1 failure)"),
]

SCENARIOS = [
    ("S1", "场景1-格式转换",
     "把这份LAS点云文件用las_info读取元数据，然后转换成LAZ压缩格式，最后验证输出文件。请先分析数据特性再处理。"),
    ("S2", "场景2-坐标转换",
     "把这份LAS点云文件转换到WGS84经纬度坐标系（EPSG:4326）。请先用las_info读取原始CRS信息。如果CRS已定义，执行坐标转换并验证。如果CRS未定义且无法从坐标范围可靠推断源坐标系，则跳过转换并说明理由——这本身就是正确的处理方式。"),
    ("S3", "场景3-地面滤波",
     "对这份点云做地面滤波：先用las_info分析点云特性（密度、高程范围、地形特征），然后用analyze_terrain_advanced做多尺度地形分析，根据分析结果选择合适的PDAL CSF参数（通过ground_filter_pdal工具，参数包括resolution、threshold、rigidness）。滤波后用evaluate_ground_filter评估结果质量。如果地面点比例不合理则调整参数重试（最多3次）。"),
    ("S4", "场景4-DEM生成",
     "从这份点云生成DEM和DSM：先用las_info了解点云密度，根据密度选择合适的分辨率（建议点间距的2-3倍）。先用ground_filter_pdal做地面滤波（自适应CSF参数），然后用generate_dem生成DEM和DSM两个GeoTIFF文件。验证输出。"),
    ("S5", "场景5-点云抽稀",
     "对这份点云做抽稀：先用las_info分析当前密度，然后先用体素抽稀（voxel_size根据密度选择），再用随机抽稀达到最终目标密度约10 pts/m²。验证输出。"),
    ("S6", "场景6-全流程",
     "对这份LAS点云执行完整的测绘内业处理流程：1)用las_info了解数据 2)格式转换为LAZ 3)检查CRS——如果CRS已定义则进行坐标系转换，如果CRS未定义且无法可靠推断源坐标系则跳过此步并注明 4)用ground_filter_pdal做地面滤波（自适应CSF参数）5)用generate_dem生成DEM 6)用compute_stats生成统计报告。每步验证输出。如果某步失败，尝试调整参数重试（最多3次）。"),
]


def run_one_scenario(las_path, tile_name, terrain_type, sc_id, sc_name, task):
    """Run one scenario on one tile. Returns result dict."""
    run_name = f"usgs_multi/{tile_name}/{sc_id}"
    print(f"    [{sc_id}] {sc_name}...", end=" ", flush=True)
    t0 = time.time()

    from langchain_community.callbacks import get_openai_callback

    # Create fresh agent for each run
    executor = create_agent(
        verbose=False,
        enable_cross_run_memory=False,
        temperature=0,
    )

    sc_dir = OUTPUT_DIR / run_name
    if sc_dir.exists():
        import shutil
        shutil.rmtree(str(sc_dir))
    sc_dir.mkdir(parents=True, exist_ok=True)

    success = False
    error = None
    output_text = ""
    steps = 0
    chosen_params = None

    try:
        with get_openai_callback() as cb:
            result = executor.invoke({
                "input": f"{task}\n\n数据文件路径: {las_path}\n输出目录: {sc_dir}"
            })
        output_text = strip_emoji(result.get("output", ""))
        success = True
        steps = len(result.get("intermediate_steps", []))
        # Extract chosen CSF params if present
        for line in output_text.split('\n'):
            res_match = re.search(r'(?:res\w*|resolution)\s*[=:：]\s*([\d.]+)', line, re.IGNORECASE)
            if res_match:
                thr_match = re.search(r'(?:thr\w*|threshold)\s*[=:：]\s*([\d.]+)', line, re.IGNORECASE)
                rig_match = re.search(r'(?:rig\w*|rigidness)\s*[=:：]\s*(\d+)', line, re.IGNORECASE)
                chosen_params = {
                    "resolution": float(res_match.group(1)),
                    "threshold": float(thr_match.group(1)) if thr_match else 0.5,
                    "rigidness": int(rig_match.group(1)) if rig_match else 1,
                }
                break
    except Exception as e:
        error = str(e)[:500]

    elapsed = time.time() - t0
    status = "OK" if success else "FAIL"
    print(f"{status} {elapsed:.0f}s {steps}steps" + (
        f" params={chosen_params}" if chosen_params else ""))

    return {
        "tile": tile_name,
        "terrain": terrain_type,
        "scenario_id": sc_id,
        "scenario_name": sc_name,
        "success": success,
        "elapsed_s": round(elapsed, 1),
        "steps": steps,
        "chosen_params": chosen_params,
        "error": error,
        "output_preview": output_text[:500] if output_text else "",
        "timestamp": datetime.now().isoformat(),
    }


def main():
    all_tiles = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.laz')])

    # Filter to selected tiles
    selected = []
    for fname, terrain in SELECTED_TILES:
        if fname in all_tiles:
            selected.append((fname, terrain))
        else:
            print(f"SKIP: {fname} not found in data dir")

    output_path = RESULTS_DIR / "multi_site_s1s6.json"

    # Load existing results
    all_results = []
    if output_path.exists():
        with open(output_path, encoding='utf-8') as fp:
            all_results = json.load(fp)

    # Build set of completed (tile, scenario_id) pairs
    completed = {(r["tile"], r["scenario_id"]) for r in all_results if r.get("success")}

    n_total = len(selected) * len(SCENARIOS)
    n_done = sum(1 for (f, _) in selected for (s, _, _) in SCENARIOS
                 if (f.replace('.laz', ''), s) in completed)
    print(f"{'='*70}")
    print(f"USGS 3DEP Multi-Site S1-S6 Agent Generalization")
    print(f"Tiles: {len(selected)} | Scenarios: {len(SCENARIOS)} | Total: {n_total}")
    print(f"Already done: {n_done} | Remaining: {n_total - n_done}")
    print(f"{'='*70}")

    total_start = time.time()
    run_count = 0

    for fname, terrain in selected:
        tile_name = fname.replace('.laz', '')
        las_path = DATA_DIR / fname

        print(f"\n── {fname} ({terrain}) ──")

        for sc_id, sc_name, task in SCENARIOS:
            if (tile_name, sc_id) in completed:
                print(f"    [{sc_id}] {sc_name} — SKIP (already done)")
                continue

            result = run_one_scenario(str(las_path), tile_name, terrain,
                                      sc_id, sc_name, task)
            all_results.append(result)
            run_count += 1

            # Save after each run
            with open(output_path, 'w', encoding='utf-8') as fp:
                json.dump(all_results, fp, indent=2, ensure_ascii=False)

    total_elapsed = time.time() - total_start

    # ── Summary ──
    n_success = sum(1 for r in all_results if r.get("success"))
    n_fail = sum(1 for r in all_results if not r.get("success"))

    print(f"\n{'='*70}")
    print(f"MULTI-SITE S1-S6 COMPLETE")
    print(f"New runs: {run_count} | Total results: {len(all_results)}")
    print(f"Success: {n_success} | Failed: {n_fail}")
    print(f"Total elapsed: {total_elapsed:.0f}s ({total_elapsed/60:.1f}min)")
    print(f"Results: {output_path}")
    print(f"{'='*70}")

    # Per-tile summary
    print(f"\n{'Tile':45s} {'S1':>5s} {'S2':>5s} {'S3':>5s} {'S4':>5s} {'S5':>5s} {'S6':>5s} {'Rate':>7s}")
    print("-" * 90)
    for fname, terrain in selected:
        tile_name = fname.replace('.laz', '')
        cols = []
        for sc_id, _, _ in SCENARIOS:
            matches = [r for r in all_results
                       if r["tile"] == tile_name and r["scenario_id"] == sc_id]
            if not matches:
                cols.append("  -  ")
            elif matches[0]["success"]:
                cols.append(f"{matches[0]['elapsed_s']:.0f}s")
            else:
                cols.append(" FAIL")
        rate = f"{sum(1 for c in cols if c != ' FAIL' and c != '  -  ')}/{len(SCENARIOS)}"
        print(f"{fname:45s} {cols[0]:>5s} {cols[1]:>5s} {cols[2]:>5s} {cols[3]:>5s} {cols[4]:>5s} {cols[5]:>5s} {rate:>7s}")


if __name__ == "__main__":
    main()
