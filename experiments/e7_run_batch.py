# -*- coding: utf-8 -*-
"""
E7 分批运行脚本 — 单独跑一个条件×一个数据集
用法: python experiments/e7_run_batch.py <condition_key> [dataset_name]
  condition_key: Full | A1 | A2 | A3
  dataset_name: Alameda | Colorado (default: Alameda)
"""
import json, os, sys, time, shutil, re
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import numpy as np

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent_core import create_agent, ALL_AGENT_TOOLS, strip_emoji

# ── 配置 ──
DATASETS = {
    "Alameda": {
        "name": "Alameda",
        "path": PROJECT_ROOT / "data" / "raw" / "alameda_urban_merged.las",
        "terrain": "陡峭城区-山地混合（真实LiDAR）",
        "points": "2,928,120",
        "ref_type": "USGS Class 2",
    },
    "Colorado": {
        "name": "Colorado",
        "path": PROJECT_ROOT / "data" / "raw" / "mountain_forest_colorado.las",
        "terrain": "山地森林（合成数据，完美真值）",
        "points": "164,531",
        "ref_type": "class=2 label",
    },
}

ABLATION_CONDITIONS = {
    "Full": {
        "label": "Full Agent",
        "remove_names": [],
    },
    "A1": {
        "label": "-Error Memory",
        "remove_names": ["record_failure", "check_previous_failures", "get_memory_summary"],
    },
    "A2": {
        "label": "-参数推荐引擎",
        "remove_names": ["recommend_pipeline_params", "recommend_pipeline_params_with_feedback"],
    },
    "A3": {
        "label": "-Advisor反馈学习",
        "remove_names": ["learn_from_failures", "recommend_pipeline_params_with_feedback", "get_advisor_status"],
    },
}

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_BASE = PROJECT_ROOT / "data" / "processed" / "e7_s6_ablation"

N_REPEATS = 5
MODEL = "deepseek-chat"
MAX_ITER = 28
MAX_TIME = 600

S6_TASK = """对这份LAS点云执行完整的测绘内业处理流程：
1) 用las_info了解数据概况
2) 格式转换为LAZ压缩
3) 坐标系转换（如CRS已知则转换，如CRS缺失则跳过并说明原因）
4) 地面滤波（必须使用ground_filter_pdal，根据数据特征自适应选择参数）
5) 生成DEM（根据点云密度选择合适分辨率）
6) 用generate_quality_report生成结构化质量报告

每步完成后验证输出（validate_output）。如果某步失败，分析原因并调整参数重试（最多3次）。
重试前用check_previous_failures检查参数是否已失败过。
失败后用record_failure记录。
完成后输出中文处理总结。"""


def compute_f1(ground_las, ref_las_path, ref_type="USGS"):
    """计算地面滤波F1"""
    try:
        import laspy
        from scipy.spatial import KDTree
        g = laspy.read(ground_las)
        g_xyz = g.xyz
        if len(g_xyz) == 0:
            return {"f1": 0.0, "error": "empty ground file"}
        r = laspy.read(ref_las_path)
        r_cls = np.array(r.classification) if hasattr(r, 'classification') else None
        if r_cls is None:
            return None
        r_ground = (r_cls == 2)
        n_ref_g = int(r_ground.sum())
        if n_ref_g == 0:
            return None

        ref_tree = KDTree(r.xyz[:, :2])
        n_sample = min(len(g_xyz), 50000)
        idx = np.random.choice(len(g_xyz), n_sample, replace=False)
        gs = g_xyz[idx]
        dists, nn = ref_tree.query(gs[:, :2], k=1)
        close = dists < 0.5
        tp = int((r_ground[nn] & close).sum())
        fp = int((~r_ground[nn] & close).sum())

        g_tree = KDTree(g_xyz[:, :2])
        rg_xyz = r.xyz[r_ground]
        fn_n = min(len(rg_xyz), 50000)
        fn_idx = np.random.choice(len(rg_xyz), fn_n, replace=False)
        fn_d, _ = g_tree.query(rg_xyz[fn_idx][:, :2], k=1)
        fn = int((fn_d > 0.5).sum())

        p = tp / max(tp+fp, 1)
        r = tp / max(tp+fn, 1)
        f1 = 2*p*r / max(p+r, 1e-6)
        return {"precision": round(p,4), "recall": round(r,4), "f1": round(f1,4),
                "tp": tp, "fp": fp, "fn": fn}
    except Exception as e:
        return {"f1": 0.0, "error": str(e)[:200]}


def find_ground_file(out_dir):
    for f in Path(out_dir).glob("**/*ground*.las"):
        if 'nonground' not in f.name.lower() and 'non_ground' not in f.name.lower():
            return str(f)
    return None


def extract_metrics(result, elapsed, out_dir, ds_info):
    output_text = strip_emoji(result.get("output", ""))
    steps = result.get("intermediate_steps", [])

    completed = "generate_quality_report" in output_text or any(
        hasattr(s[0], 'tool') and s[0].tool == 'generate_quality_report'
        for s in steps if len(s) >= 2)

    gf_attempts = sum(1 for s in steps if len(s) >= 2 and
                      hasattr(s[0], 'tool') and s[0].tool == 'ground_filter_pdal')

    validate_count = sum(1 for s in steps if len(s) >= 2 and
                         hasattr(s[0], 'tool') and s[0].tool == 'validate_output')

    crs_ok = None
    txt = output_text.lower()
    if 'crs' in txt or 'epsg' in txt:
        if any(k in output_text for k in ["跳过", "skip", "缺失", "未定义", "未记录"]):
            crs_ok = True
        elif "转换" in output_text and ("4490" in output_text or "4326" in output_text):
            crs_ok = False

    tools_used = set()
    for s in steps:
        if len(s) >= 2 and hasattr(s[0], 'tool'):
            tools_used.add(s[0].tool)

    failure_records = sum(1 for s in steps if len(s) >= 2 and
                          hasattr(s[0], 'tool') and s[0].tool == 'record_failure')

    # F1
    f1_metrics = None
    gf = find_ground_file(out_dir)
    if gf and ds_info["path"].exists():
        ref_type = "synthetic" if "合成" in ds_info["terrain"] else "USGS"
        f1_metrics = compute_f1(gf, str(ds_info["path"]), ref_type)

    return {
        "completed": completed,
        "gf_attempts": gf_attempts,
        "validate_count": validate_count,
        "crs_handled_correctly": crs_ok,
        "tools_used_count": len(tools_used),
        "tools_used": sorted(tools_used),
        "failure_records": failure_records,
        "total_steps": len(steps),
        "elapsed_s": round(elapsed, 1),
        "f1_metrics": f1_metrics,
    }


def run_one(cond_name, cond_info, ds_info):
    """运行n=5次S6，返回metrics列表"""
    import agent.agent_core as core

    ds_name = ds_info["name"]
    results = []
    ablated = []
    removed = set()
    for t in ALL_AGENT_TOOLS:
        name = t.name if hasattr(t, 'name') else str(t)
        if name in cond_info["remove_names"]:
            removed.add(name)
        else:
            ablated.append(t)
    print(f"  Removed: {sorted(removed)}", flush=True)
    print(f"  Tools: {len(ALL_AGENT_TOOLS)} → {len(ablated)}", flush=True)

    for run_id in range(N_REPEATS):
        out_dir = OUTPUT_BASE / ds_name / cond_name / f"run{run_id}"
        if out_dir.exists():
            shutil.rmtree(str(out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)

        original = list(core.ALL_AGENT_TOOLS)
        core.ALL_AGENT_TOOLS = ablated

        t0 = time.time()
        success = False
        error = None
        result = None

        try:
            executor = core.create_agent(
                verbose=False,
                enable_cross_run_memory=False,
                model=MODEL,
                max_iterations=MAX_ITER,
                max_execution_time=MAX_TIME,
            )
            result = executor.invoke({
                "input": f"{S6_TASK}\n\n数据文件路径: {ds_info['path']}\n输出目录: {out_dir}"
            })
            success = True
        except Exception as e:
            error = str(e)[:500]
            result = {"output": error, "intermediate_steps": []}

        elapsed = time.time() - t0
        core.ALL_AGENT_TOOLS = original

        metrics = extract_metrics(result, elapsed, out_dir, ds_info)
        metrics["condition"] = cond_name
        metrics["run_id"] = run_id
        metrics["dataset"] = ds_name
        metrics["success"] = success
        metrics["error"] = error
        results.append(metrics)

        f1_str = ""
        if metrics.get("f1_metrics") and "f1" in metrics["f1_metrics"]:
            f1_str = f" F1={metrics['f1_metrics']['f1']:.3f}"
        status = "OK" if success else "FAIL"
        crs = {True: "正确跳过", False: "盲猜", None: "N/A"}[metrics["crs_handled_correctly"]]
        print(f"  [{cond_info['label']} R{run_id+1}/{N_REPEATS}] {status} | "
              f"{elapsed:.0f}s | {metrics['total_steps']}步 | "
              f"滤波×{metrics['gf_attempts']} | CRS:{crs} | "
              f"工具:{metrics['tools_used_count']}类{f1_str}", flush=True)

    return results


def main():
    if len(sys.argv) < 2:
        print("用法: python e7_run_batch.py <Full|A1|A2|A3> [Alameda|Colorado]")
        sys.exit(1)

    cond_key = sys.argv[1]
    ds_key = sys.argv[2] if len(sys.argv) > 2 else "Alameda"

    if cond_key not in ABLATION_CONDITIONS:
        print(f"未知条件: {cond_key}. 可选: {list(ABLATION_CONDITIONS.keys())}")
        sys.exit(1)
    if ds_key not in DATASETS:
        print(f"未知数据集: {ds_key}. 可选: {list(DATASETS.keys())}")
        sys.exit(1)

    cond_info = ABLATION_CONDITIONS[cond_key]
    ds_info = DATASETS[ds_key]

    print(f"E7 Batch: {cond_info['label']} × {ds_key} × n={N_REPEATS}", flush=True)
    print(f"Model: {MODEL}, max_iter={MAX_ITER}, max_time={MAX_TIME}s", flush=True)
    print(f"Data: {ds_info['terrain']} ({ds_info['points']}点)", flush=True)

    if not ds_info["path"].exists():
        print(f"ERROR: {ds_info['path']} 不存在")
        sys.exit(1)

    results = run_one(cond_key, cond_info, ds_info)

    # 汇总
    n_ok = sum(1 for r in results if r["success"])
    n_done = sum(1 for r in results if r["completed"])
    times = [r["elapsed_s"] for r in results]
    steps = [r["total_steps"] for r in results]
    tools_n = [r["tools_used_count"] for r in results]
    f1s = [r["f1_metrics"]["f1"] for r in results
           if r.get("f1_metrics") and "f1" in r["f1_metrics"]]

    print(f"\n汇总: {n_ok}/{N_REPEATS}成功, {n_done}/{N_REPEATS}全流程完成", flush=True)
    print(f"耗时: {np.mean(times):.0f}±{np.std(times):.0f}s", flush=True)
    print(f"步数: {np.mean(steps):.1f}±{np.std(steps):.1f}", flush=True)
    print(f"工具: {np.mean(tools_n):.1f}±{np.std(tools_n):.1f}", flush=True)
    if f1s:
        print(f"F1: {np.mean(f1s):.4f}±{np.std(f1s):.4f}", flush=True)

    # 保存
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = RESULTS_DIR / f"e7_{cond_key}_{ds_key}_{ts}.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({"cond": cond_key, "dataset": ds_key, "n": N_REPEATS,
                   "results": results}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
