# -*- coding: utf-8 -*-
"""
重跑 S1-S6 场景验证实验（v4.0 重构）
=====================================
- PDAL CSF（ground_filter_pdal）统一后端
- DeepSeek V4-Flash + 无记忆模式（enable_cross_run_memory=False）
- 单Agent + 双Agent 各跑1轮
- B0基线：PDAL CSF 出厂默认（res=1.0, thr=0.5, rig=1），通过框架调用保证公平对比
- 合成数据 + Alameda 真实数据
"""
import json, os, sys, time, subprocess, shutil
from pathlib import Path
from datetime import datetime

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tools.pdal_config import find_pdal_python
PDAL_PYTHON = find_pdal_python()
if not PDAL_PYTHON:
    raise RuntimeError("PDAL Python not found. Set PDAL_PYTHON env var or: conda install -c conda-forge pdal python-pdal")
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "rerun_s1s6"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 场景定义
# ============================================================
SCENARIOS = [
    {"id": "S1", "name": "格式转换",
     "task": "把这份LAS点云文件用las_info读取元数据，然后转换成LAZ压缩格式，最后验证输出文件。请先分析数据特性再处理。"},
    {"id": "S2", "name": "坐标转换",
     "task": "把这份LAS点云文件转换到WGS84经纬度坐标系（EPSG:4326）。请先用las_info读取原始CRS信息，再使用transform_crs转换，最后验证输出。"},
    {"id": "S3", "name": "地面滤波",
     "task": "对这份点云做地面滤波：先用las_info分析点云特性，然后用ground_filter_pdal（PDAL CSF工业级实现，精度显著高于自研版）选择合适的参数（resolution, threshold, rigidness）。输出地面点和非地面点两个LAS文件，用evaluate_ground_filter评估质量，验证结果。"},
    {"id": "S4", "name": "DEM生成",
     "task": "从这份点云生成DEM和DSM：先用las_info了解点云密度，做地面滤波（ground_filter_pdal），然后用地面点生成DEM，全部点生成DSM。根据密度选择合适分辨率，验证输出。"},
    {"id": "S5", "name": "点云抽稀",
     "task": "对这份点云做抽稀：先用las_info分析当前密度，先用体素抽稀再用随机抽稀，达到目标密度约10 pts/m²。验证输出。"},
    {"id": "S6", "name": "全流程",
     "task": "对这份LAS点云执行完整的测绘内业处理流程：1)用las_info了解数据 2)格式转换为LAZ 3)坐标系转换（如CRS已知）4)地面滤波（ground_filter_pdal，自适应参数）5)生成DEM 6)生成统计报告。每步验证，失败则调整重试。"},
]


def reset_memory_state():
    """清除跨会话记忆，确保各轮独立"""
    from middleware.advisor_feedback import reset_correction_table, DEFAULT_CORRECTION_PATH
    cp = Path(DEFAULT_CORRECTION_PATH)
    if cp.exists():
        cp.unlink()
    reset_correction_table()


def run_single_agent(scenario, data_file):
    """单Agent，无记忆模式"""
    from agent.agent_core import create_agent, strip_emoji

    sc_dir = OUTPUT_DIR / scenario["id"] / "single_agent"
    if sc_dir.exists():
        shutil.rmtree(str(sc_dir))
    sc_dir.mkdir(parents=True, exist_ok=True)

    executor = create_agent(verbose=False, enable_cross_run_memory=False)

    t0 = time.time()
    success = False
    error = None
    steps = 0

    try:
        result = executor.invoke({
            "input": f"{scenario['task']}\n\n数据文件路径: {data_file}\n输出目录: {sc_dir}"
        })
        success = True
        steps = len(result.get("intermediate_steps", []))
    except Exception as e:
        error = str(e)[:500]

    elapsed = time.time() - t0
    return {"scenario": scenario["id"], "mode": "SingleAgent",
            "success": success, "time_s": round(elapsed, 1),
            "steps": steps, "error": error}


def run_dual_agent(scenario, data_file):
    """双Agent，无记忆模式"""
    from agent.multi_agent import DualAgentOrchestrator
    from agent.agent_core import reset_memory as reset_agent_memory

    sc_dir = OUTPUT_DIR / scenario["id"] / "dual_agent"
    if sc_dir.exists():
        shutil.rmtree(str(sc_dir))
    sc_dir.mkdir(parents=True, exist_ok=True)

    # 重置所有记忆状态
    reset_memory_state()
    reset_agent_memory()

    orch = DualAgentOrchestrator(output_dir=str(sc_dir))

    t0 = time.time()
    try:
        result = orch.run(
            user_task=scenario['task'],
            data_file=str(data_file),
        )
        success = result.get("success", False)
    except Exception as e:
        result = {"success": False, "error": str(e)[:500]}
        success = False

    elapsed = time.time() - t0
    return {"scenario": scenario["id"], "mode": "DualAgent",
            "success": success, "time_s": round(elapsed, 1),
            "steps_planner": result.get("planner_steps", 0),
            "steps_worker": result.get("worker_steps", 0),
            "error": result.get("error")}


def run_b0_baseline(data_file, data_name):
    """B0基线：PDAL CSF出厂默认参数（res=1.0, thr=0.5, rig=1），通过PDAL Pipeline直接调用"""
    sc_dir = OUTPUT_DIR / "B0_baseline" / data_name
    sc_dir.mkdir(parents=True, exist_ok=True)
    ground_path = sc_dir / "b0_ground.las"

    # 写 PDAL pipeline JSON 文件，避免 shell 转义问题
    pipeline = [
        {"type": "readers.las", "filename": str(data_file)},
        {"type": "filters.csf", "resolution": 1.0, "threshold": 0.5, "rigidness": 1},
        {"type": "writers.las", "filename": str(ground_path), "extra_dims": "all"},
    ]
    pipeline_path = sc_dir / "b0_pipeline.json"
    with open(pipeline_path, 'w') as f:
        json.dump(pipeline, f)

    cmd = f'"{PDAL_PYTHON}" -c "import pdal,json; p=json.load(open(\'{pipeline_path}\')); pdal.Pipeline(json.dumps(p)).execute(); print(\'OK\')"'
    t0 = time.time()
    success = False
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
        success = "OK" in (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        pass
    elapsed = time.time() - t0

    # 统计地面点数量
    ground_pts = 0
    if success and ground_path.exists():
        try:
            import laspy
            with laspy.open(ground_path) as f:
                las = f.read()
                ground_pts = int((las.classification == 2).sum())
        except Exception:
            pass

    return {"scenario": "B0", "mode": "Baseline", "success": success,
            "time_s": round(elapsed, 1), "ground_points": ground_pts}


def run_agent_b0_baseline(data_file, data_name):
    """
    B0基线（Agent版）：让Agent用PDAL CSF出厂默认参数执行地面滤波。
    与直接PDAL调用的区别：Agent框架开销（LLM API延迟），但保证对比公平——
    基线和Agent都走相同的工具调用路径。
    """
    from agent.agent_core import create_agent, strip_emoji

    sc_dir = OUTPUT_DIR / "B0_baseline_agent" / data_name
    if sc_dir.exists():
        shutil.rmtree(str(sc_dir))
    sc_dir.mkdir(parents=True, exist_ok=True)

    task = (
        "对这份点云做地面滤波。必须使用 ground_filter_pdal 工具，"
        "参数严格使用出厂默认值：resolution=1.0, threshold=0.5, rigidness=1。"
        "不要调整参数，不要分析地形，直接调用。验证输出。"
    )
    executor = create_agent(verbose=False, enable_cross_run_memory=False)

    t0 = time.time()
    success = False
    try:
        executor.invoke({
            "input": f"{task}\n\n数据文件路径: {data_file}\n输出目录: {sc_dir}"
        })
        success = True
    except Exception:
        pass
    elapsed = time.time() - t0

    return {"scenario": "B0_Agent", "mode": "Baseline_Agent",
            "success": success, "time_s": round(elapsed, 1)}


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default="both",
                        choices=["synthetic", "alameda", "both"])
    args = parser.parse_args()

    datasets = []
    if args.datasets in ("synthetic", "both"):
        datasets.append(("synthetic", DATA_DIR / "synthetic_urban.las"))
    if args.datasets in ("alameda", "both"):
        datasets.append(("alameda", DATA_DIR / "alameda_urban_merged.las"))

    all_results = []

    for data_name, data_path in datasets:
        print(f"\n{'='*60}")
        print(f"  Dataset: {data_name}  |  {data_path}")
        print(f"{'='*60}")

        # B0 baseline (direct PDAL)
        print(f"\n  [B0 Baseline] PDAL CSF factory defaults (res=1.0/thr=0.5/rig=1)...")
        b0 = run_b0_baseline(data_path, data_name)
        b0["dataset"] = data_name
        all_results.append(b0)
        print(f"    {'OK' if b0['success'] else 'FAIL'} | {b0['time_s']}s | GroundPts={b0.get('ground_points', 0)}")

        # B0 baseline (Agent wrapper — for fair comparison)
        print(f"  [B0 Agent] Agent calling PDAL CSF with factory defaults...")
        b0a = run_agent_b0_baseline(data_path, data_name)
        b0a["dataset"] = data_name
        all_results.append(b0a)
        print(f"    {'OK' if b0a['success'] else 'FAIL'} | {b0a['time_s']}s")

        for sc in SCENARIOS:
            print(f"\n  [{sc['id']}] {sc['name']}")

            # Single Agent
            print(f"    [Single Agent]...", end=" ", flush=True)
            sa = run_single_agent(sc, data_path)
            sa["dataset"] = data_name
            all_results.append(sa)
            print(f"{'OK' if sa['success'] else 'FAIL'} | {sa['time_s']}s | {sa['steps']} steps")

            # Dual Agent
            print(f"    [Dual Agent]...", end=" ", flush=True)
            da = run_dual_agent(sc, data_path)
            da["dataset"] = data_name
            all_results.append(da)
            print(f"{'OK' if da['success'] else 'FAIL'} | {da['time_s']}s | "
                  f"P{da.get('steps_planner',0)}+W{da.get('steps_worker',0)} steps")

    # Save
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    result_path = RESULTS_DIR / f"s1s6_rerun_{ts}.json"
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    latest_path = RESULTS_DIR / "s1s6_rerun_latest.json"
    with open(latest_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    # Summary
    n_total = len(all_results)
    n_ok = sum(1 for r in all_results if r.get("success"))
    print(f"\n{'='*60}")
    print(f"  Done: {n_ok}/{n_total} successful")
    print(f"  Results: {result_path}")
    print(f"{'='*60}")
