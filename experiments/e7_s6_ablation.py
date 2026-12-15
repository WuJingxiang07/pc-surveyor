# -*- coding: utf-8 -*-
"""
E7 v2: S6全流程编排消融实验（强化版）
=====================================
目标：量化各组件对端到端编排能力的贡献
- 4条件：Full / −ErrorMemory / −Advisor / −ParamRec
- n=5 per condition × 2 datasets = 40次 S6全流程
- 记录编排能力指标 + 输出产品精度（F1分数）
- 与S3消融互补——S3量化精度贡献，E7量化编排贡献

v2变更（vs v1）：
  - n: 3→5
  - 数据集: Alameda → Alameda + Colorado
  - 新增F1精度测量
  - max_iterations: 25→35
  - 崩溃自动重试1次
  - 统计含均值±σ

用法：
  python experiments/e7_s6_ablation.py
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

from agent.agent_core import (
    create_agent, ALL_AGENT_TOOLS, strip_emoji,
)

# ── 配置 ────────────────────────────────────────────────────────────────
DATASETS = {
    "Alameda": {
        "path": PROJECT_ROOT / "data" / "raw" / "alameda_urban_merged.las",
        "terrain": "陡峭城区-山地混合（真实LiDAR）",
        "points": "2,928,120",
        "ref_type": "USGS Class 2",  # USGS预分类
    },
    "Colorado": {
        "path": PROJECT_ROOT / "data" / "raw" / "mountain_forest_colorado.las",
        "terrain": "山地森林（合成数据，完美真值）",
        "points": "164,531",
        "ref_type": "class=2 label",  # 合成数据生成标签
    },
}

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_BASE = PROJECT_ROOT / "data" / "processed" / "e7_s6_ablation"

N_REPEATS = 5
LLM_MODEL = "deepseek-chat"  # DeepSeek V4-Flash
MAX_ITERATIONS = 28
MAX_EXEC_TIME = 600
MAX_RETRIES = 1  # 崩溃后重试次数
HARD_TIMEOUT = 480  # 硬超时（秒），线程级强制kill，防止API挂死

# S6 全流程任务描述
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

# ── 消融条件定义 ─────────────────────────────────────────────────────────
ABLATION_CONDITIONS = {
    "Full": {
        "label": "Full Agent",
        "remove_names": [],
        "hypothesis": "全组件S6端到端自动化可行性验证",
    },
    "A1_-ErrorMemory": {
        "label": "-Error Memory",
        "remove_names": ["record_failure", "check_previous_failures", "get_memory_summary"],
        "hypothesis": "移除后Agent无法记录/查询失败，可能反复试探同一失败参数区间",
    },
    "A2_-ParamRecommend": {
        "label": "-参数推荐引擎",
        "remove_names": ["recommend_pipeline_params", "recommend_pipeline_params_with_feedback"],
        "hypothesis": "移除后Agent仅凭系统提示词领域知识推断参数，缺少细粒度地形→参数映射",
    },
    "A3_-AdvisorFeedback": {
        "label": "-Advisor反馈学习",
        "remove_names": ["learn_from_failures", "recommend_pipeline_params_with_feedback", "get_advisor_status"],
        "hypothesis": "移除后Agent无跨会话经验积累，参数修正表不更新",
    },
}


def build_ablated_tools(remove_names):
    """返回过滤后的工具列表"""
    ablated = []
    removed = set()
    for t in ALL_AGENT_TOOLS:
        name = t.name if hasattr(t, 'name') else str(t)
        if name in remove_names:
            removed.add(name)
        else:
            ablated.append(t)
    for r in sorted(removed):
        print(f"  [ABLATION] Removed: {r}")
    return ablated


# ── F1精度测量 ──────────────────────────────────────────────────────────
def compute_ground_filter_accuracy(ground_las_path, ref_file_path, ref_type="USGS"):
    """
    读取Agent产出的地面点LAS，与参考标签对比计算F1。

    方法：读取Agent地面点，在原始LAS中通过KDTree空间匹配（0.5m半径），
    统计匹配点的参考分类。TP=Agent判地且参考为地，FP=Agent判地但参考非地。
    FN=参考为地但Agent未判地（通过反向匹配估计）。

    Args:
        ground_las_path: Agent产出的地面点LAS文件
        ref_file_path: 原始LAS文件（含参考标签）
        ref_type: "USGS"=Class 2为地面 / "synthetic"=class=2为地面

    Returns:
        dict with precision, recall, f1, or None on failure
    """
    try:
        import laspy
        from scipy.spatial import KDTree

        # 读取Agent产出的地面点
        g_las = laspy.read(ground_las_path)
        g_xyz = g_las.xyz
        n_agent_ground = len(g_xyz)
        if n_agent_ground == 0:
            return {"error": "Agent地面点数为0", "f1": 0.0}

        # 读取参考数据
        ref_las = laspy.read(ref_file_path)
        ref_xyz = ref_las.xyz
        ref_class = np.array(ref_las.classification) if hasattr(ref_las, 'classification') else None
        if ref_class is None:
            return {"error": "参考数据无classification字段"}

        # 确定参考地面点
        if ref_type == "synthetic":
            ref_ground_mask = ref_class == 2
        else:
            ref_ground_mask = ref_class == 2
        n_ref_ground = int(ref_ground_mask.sum())
        n_ref_total = len(ref_xyz)
        if n_ref_ground == 0:
            return {"error": "参考数据无地面点"}

        # KDTree匹配：为Agent地面点在参考中找最近邻
        ref_tree = KDTree(ref_xyz[:, :2])

        # TP/FP：Agent地面点匹配到参考
        sample_size = min(n_agent_ground, 50000)
        indices = np.random.choice(n_agent_ground, sample_size, replace=False)
        g_sample = g_xyz[indices]
        dists, nn_idx = ref_tree.query(g_sample[:, :2], k=1)
        matched_ref_is_ground = ref_ground_mask[nn_idx]
        close_match = dists < 0.5  # 0.5m内才算有效匹配

        tp = int((matched_ref_is_ground & close_match).sum())
        fp = int((~matched_ref_is_ground & close_match).sum())

        # FN：参考地面点被Agent漏掉 → 反向匹配
        ref_ground_xyz = ref_xyz[ref_ground_mask]
        g_tree = KDTree(g_xyz[:, :2])
        fn_sample_size = min(len(ref_ground_xyz), 50000)
        fn_indices = np.random.choice(len(ref_ground_xyz), fn_sample_size, replace=False)
        fn_sample = ref_ground_xyz[fn_indices]
        fn_dists, _ = g_tree.query(fn_sample[:, :2], k=1)
        fn = int((fn_dists > 0.5).sum())  # 参考地面点未在Agent地面点0.5m内

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-6)

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn,
            "n_agent_ground": n_agent_ground,
            "n_ref_ground": n_ref_ground,
        }
    except Exception as e:
        return {"error": str(e)[:200], "f1": 0.0}


def find_ground_output(out_dir):
    """在Agent输出目录中查找地面点LAS文件"""
    candidates = list(Path(out_dir).glob("**/*ground*.las"))
    candidates += list(Path(out_dir).glob("**/*ground*.laz"))
    if not candidates:
        candidates = list(Path(out_dir).glob("**/*.las"))
        candidates += list(Path(out_dir).glob("**/*.laz"))
    # 排除非地面文件
    ground_files = [c for c in candidates
                    if 'nonground' not in c.name.lower()
                    and 'non_ground' not in c.name.lower()
                    and 'original' not in c.name.lower()]
    if not ground_files and candidates:
        ground_files = candidates[:1]
    return str(ground_files[0]) if ground_files else None


# ── 编排能力指标提取 ────────────────────────────────────────────────────
def extract_orchestration_metrics(result: dict, elapsed: float, out_dir: Path,
                                  dataset_info: dict) -> dict:
    """从Agent执行结果中提取编排能力指标 + 精度"""
    output_text = strip_emoji(result.get("output", ""))
    steps = result.get("intermediate_steps", [])

    # 1. 全流程是否完成（产出质量报告）
    completed = "generate_quality_report" in output_text or any(
        hasattr(s[0], 'tool') and s[0].tool == 'generate_quality_report'
        for s in steps if len(s) >= 2
    )

    # 2. 地面滤波重试分析
    gf_calls = []
    for s in steps:
        if len(s) >= 2:
            action = s[0]
            if hasattr(action, 'tool') and action.tool == 'ground_filter_pdal':
                gf_calls.append({
                    "input": str(action.tool_input)[:200],
                    "output": str(s[1])[:200],
                })

    gf_attempts = len(gf_calls)

    # 3. validate_output 调用统计
    validate_count = sum(1 for s in steps if len(s) >= 2 and
                         hasattr(s[0], 'tool') and s[0].tool == 'validate_output')

    # 4. CRS异常处理
    crs_handled_correctly = None
    if "CRS" in output_text or "crs" in output_text.lower() or "epsg" in output_text.lower():
        if any(kw in output_text for kw in ["跳过", "skip", "缺失", "未定义", "未记录"]):
            crs_handled_correctly = True
        elif "转换" in output_text and ("4490" in output_text or "4326" in output_text):
            crs_handled_correctly = False

    # 5. 质量报告等级
    quality_level = "N/A"
    level_match = re.search(r'(?:质量.*?等级|总体.*?评级)[:：]\s*([A-D])', output_text)
    if not level_match:
        level_match = re.search(r'(?:等级|评级)[:：]\s*["\']?([A-D])', output_text)
    if not level_match:
        for s in steps:
            if len(s) >= 2:
                action = s[0]
                if hasattr(action, 'tool') and action.tool == 'generate_quality_report':
                    resp = str(s[1])
                    lm = re.search(r'(?:level|grade|等级|评级)[:：]\s*["\']?([A-D])', resp, re.IGNORECASE)
                    if lm:
                        quality_level = lm.group(1)
                        break

    # 6. 工具调用覆盖度
    tools_used = set()
    for s in steps:
        if len(s) >= 2:
            action = s[0]
            if hasattr(action, 'tool'):
                tools_used.add(action.tool)

    # 7. 错误恢复
    failure_records = sum(1 for s in steps if len(s) >= 2 and
                          hasattr(s[0], 'tool') and s[0].tool == 'record_failure')

    # 8. F1精度（从输出文件计算）
    f1_metrics = None
    ground_file = find_ground_output(out_dir)
    if ground_file and dataset_info["path"].exists():
        ref_type = "synthetic" if "synthetic" in dataset_info.get("ref_type", "") or \
                   "合成" in dataset_info.get("terrain", "") else "USGS"
        f1_metrics = compute_ground_filter_accuracy(
            ground_file, str(dataset_info["path"]), ref_type
        )

    return {
        "completed": completed,
        "gf_attempts": gf_attempts,
        "validate_count": validate_count,
        "crs_handled_correctly": crs_handled_correctly,
        "quality_level": quality_level,
        "tools_used_count": len(tools_used),
        "tools_used": sorted(tools_used),
        "failure_records": failure_records,
        "total_steps": len(steps),
        "elapsed_s": round(elapsed, 1),
        "output_summary": output_text[:500] if output_text else "",
        "f1_metrics": f1_metrics,
    }


# ── 运行单个S6全流程 ────────────────────────────────────────────────────
def _run_agent_inner(condition_name, ablated_tools, run_id, dataset_info):
    """Agent调用的内部函数，在线程中执行"""
    import agent.agent_core as core

    original_tools = core.ALL_AGENT_TOOLS
    core.ALL_AGENT_TOOLS = ablated_tools

    ds_name = dataset_info["name"]
    out_dir = OUTPUT_BASE / ds_name / condition_name / f"run{run_id}"
    if out_dir.exists():
        shutil.rmtree(str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = str(dataset_info["path"])

    executor = core.create_agent(
        verbose=False,
        enable_cross_run_memory=False,
        model=LLM_MODEL,
        max_iterations=MAX_ITERATIONS,
        max_execution_time=MAX_EXEC_TIME,
    )
    result = executor.invoke({
        "input": f"{S6_TASK}\n\n数据文件路径: {data_path}\n输出目录: {out_dir}"
    })

    core.ALL_AGENT_TOOLS = original_tools
    return result, out_dir


def run_s6_agent(condition_name, ablated_tools, run_id, dataset_info):
    """运行一次S6全流程，带硬超时保护。返回编排指标。"""
    import agent.agent_core as core
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

    ds_name = dataset_info["name"]

    for attempt in range(MAX_RETRIES + 1):
        t0 = time.time()
        success = False
        error = None
        result = None
        out_dir = OUTPUT_BASE / ds_name / condition_name / f"run{run_id}"
        # 确保out_dir在失败时也存在（用于错误追踪）
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_run_agent_inner, condition_name,
                                     ablated_tools, run_id, dataset_info)
                result, actual_out_dir = future.result(timeout=HARD_TIMEOUT)
                out_dir = actual_out_dir
                success = True
        except FuturesTimeout:
            error = f"硬超时（{HARD_TIMEOUT}s），Agent未在时限内完成"
            result = {"output": error, "intermediate_steps": []}
            # 恢复被线程修改的全局状态
            core.ALL_AGENT_TOOLS = list(ALL_AGENT_TOOLS)
        except Exception as e:
            error = str(e)[:500]
            result = {"output": error, "intermediate_steps": []}
            core.ALL_AGENT_TOOLS = list(ALL_AGENT_TOOLS)

        elapsed = time.time() - t0

        if success or attempt >= MAX_RETRIES:
            break
        print(f"    [RETRY] 崩溃重试 (attempt {attempt+1}): {error[:100]}...")
        time.sleep(5)

    metrics = extract_orchestration_metrics(result, elapsed, out_dir, dataset_info)
    metrics["condition"] = condition_name
    metrics["run_id"] = run_id
    metrics["dataset"] = ds_name
    metrics["success"] = success
    metrics["error"] = error

    return metrics


# ── 统计辅助 ────────────────────────────────────────────────────────────
def stats(values):
    """返回 (mean, std, min, max)"""
    if not values:
        return 0, 0, 0, 0
    arr = np.array(values, dtype=float)
    return round(float(arr.mean()), 2), round(float(arr.std()), 2), \
           round(float(arr.min()), 2), round(float(arr.max()), 2)


# ── Main ────────────────────────────────────────────────────────────────
def main():
    total_runs = len(DATASETS) * len(ABLATION_CONDITIONS) * N_REPEATS
    print("=" * 80)
    print("E7 v2: S6全流程编排消融实验（强化版）")
    print("=" * 80)
    print(f"数据集: {len(DATASETS)} 个 ({', '.join(DATASETS.keys())})")
    print(f"条件: {len(ABLATION_CONDITIONS)} 个 (Full + 3消融)")
    print(f"重复: n={N_REPEATS}")
    print(f"总计: {total_runs} 次S6全流程")
    print(f"预计耗时: ~{total_runs * 2:.0f} 分钟")
    print(f"LLM: {LLM_MODEL}, 温度=0, 无跨会话记忆")
    print(f"max_iterations={MAX_ITERATIONS}, max_exec_time={MAX_EXEC_TIME}s")
    print()

    for ds_name, ds_info in DATASETS.items():
        if not ds_info["path"].exists():
            print(f"ERROR: 数据文件不存在: {ds_info['path']}")
            sys.exit(1)

    all_results = []

    for ds_name, ds_info in DATASETS.items():
        ds_info["name"] = ds_name
        print(f"\n{'#'*80}")
        print(f"数据集: {ds_name} — {ds_info['terrain']}")
        print(f"点数: {ds_info['points']} | 参考: {ds_info['ref_type']}")
        print(f"{'#'*80}")

        for cond_name, cond_info in ABLATION_CONDITIONS.items():
            ablated_tools = build_ablated_tools(cond_info["remove_names"])
            print(f"\n  {'='*70}")
            print(f"  条件: {cond_info['label']} ({cond_name})")
            print(f"  工具数: {len(ALL_AGENT_TOOLS)} → {len(ablated_tools)}")
            print(f"  {'='*70}")

            for run_id in range(N_REPEATS):
                label = f"{cond_info['label']} [R{run_id+1}/{N_REPEATS}]"
                print(f"    [{label}] 运行中...", end=" ", flush=True)
                metrics = run_s6_agent(cond_name, ablated_tools, run_id, ds_info)

                status = "OK" if metrics["success"] else "FAIL"
                crs_str = {True: "正确跳过", False: "可能盲猜", None: "N/A"}[metrics["crs_handled_correctly"]]
                f1_str = ""
                if metrics.get("f1_metrics") and "f1" in metrics["f1_metrics"]:
                    f1_str = f" F1={metrics['f1_metrics']['f1']:.3f}"
                print(f"{status} | {metrics['elapsed_s']:.0f}s | {metrics['total_steps']}步 | "
                      f"滤波×{metrics['gf_attempts']} | CRS:{crs_str} | "
                      f"质量:{metrics['quality_level']} | 工具:{metrics['tools_used_count']}类{f1_str}")
                all_results.append(metrics)

    # ── 汇总统计 ────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("E7 v2 汇总: S6全流程消融 — 编排能力指标 + 精度")
    print(f"{'='*80}")

    # 按数据集和条件分组
    by_key = defaultdict(list)
    for r in all_results:
        key = (r["dataset"], r["condition"])
        by_key[key].append(r)

    for ds_name in DATASETS:
        print(f"\n{'─'*80}")
        print(f"数据集: {ds_name}")
        print(f"{'─'*80}")
        header = (f"{'条件':<24} {'成功率':>8} {'全流程':>6} {'耗时(s)':>12} "
                  f"{'步数':>8} {'滤波重试':>6} {'工具类':>5} {'CRS_OK':>5} "
                  f"{'F1':>8}")
        print(header)
        print("-" * 100)

        for cond_name in ["Full", "A1_-ErrorMemory", "A2_-ParamRecommend", "A3_-AdvisorFeedback"]:
            key = (ds_name, cond_name)
            if key not in by_key:
                continue
            runs = by_key[key]
            label = ABLATION_CONDITIONS[cond_name]["label"]
            n_success = sum(1 for r in runs if r["success"])
            n_completed = sum(1 for r in runs if r["completed"])
            times = [r["elapsed_s"] for r in runs]
            steps = [r["total_steps"] for r in runs]
            gf_attempts = [r["gf_attempts"] for r in runs]
            tools_n = [r["tools_used_count"] for r in runs]
            crs_ok = sum(1 for r in runs if r["crs_handled_correctly"] is True)

            t_mean, t_std, _, _ = stats(times)
            s_mean, s_std, _, _ = stats(steps)
            g_mean, g_std, _, _ = stats(gf_attempts)
            tool_mean, tool_std, _, _ = stats(tools_n)

            # F1统计
            f1_vals = []
            for r in runs:
                fm = r.get("f1_metrics")
                if fm and "f1" in fm:
                    f1_vals.append(fm["f1"])
            f1_mean, f1_std, _, _ = stats(f1_vals) if f1_vals else (0, 0, 0, 0)
            f1_str = f"{f1_mean:.3f}±{f1_std:.3f}" if f1_vals else "N/A"

            print(f"{label:<24} {n_success}/{len(runs):<6} {n_completed}/{len(runs):<4} "
                  f"{t_mean:.0f}±{t_std:.0f}s   {s_mean:.1f}±{s_std:.1f}  "
                  f"{g_mean:.1f}±{g_std:.1f}  {tool_mean:.1f}±{tool_std:.1f}  "
                  f"{crs_ok}/{len(runs)}  {f1_str}")

    # ── 跨数据集汇总 ────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("跨数据集汇总（两个数据集合并统计）")
    print(f"{'='*80}")

    by_cond = defaultdict(list)
    for r in all_results:
        by_cond[r["condition"]].append(r)

    print(f"\n{'条件':<24} {'成功率':>10} {'全流程':>8} {'平均步数':>10} "
          f"{'工具类':>8} {'CRS_OK':>6}")
    print("-" * 75)
    for cond_name in ["Full", "A1_-ErrorMemory", "A2_-ParamRecommend", "A3_-AdvisorFeedback"]:
        runs = by_cond[cond_name]
        label = ABLATION_CONDITIONS[cond_name]["label"]
        n_total = len(runs)
        n_success = sum(1 for r in runs if r["success"])
        n_completed = sum(1 for r in runs if r["completed"])
        s_mean, s_std, _, _ = stats([r["total_steps"] for r in runs])
        t_mean, t_std, _, _ = stats([r["tools_used_count"] for r in runs])
        crs_ok = sum(1 for r in runs if r["crs_handled_correctly"] is True)

        print(f"{label:<24} {n_success}/{n_total:<8} {n_completed}/{n_total:<6} "
              f"{s_mean:.1f}±{s_std:.1f}   {t_mean:.1f}±{t_std:.1f}   "
              f"{crs_ok}/{n_total}")

    # ── 关键发现 ────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("关键发现")
    print(f"{'='*80}")

    for ds_name in DATASETS:
        print(f"\n[{ds_name}]")
        full_runs = by_key[(ds_name, "Full")]
        full_ok = sum(1 for r in full_runs if r["success"] and r["completed"])
        print(f"  Full Agent全流程完成率: {full_ok}/{N_REPEATS}")

        for cond_name in ["A1_-ErrorMemory", "A2_-ParamRecommend", "A3_-AdvisorFeedback"]:
            cr = by_key[(ds_name, cond_name)]
            c_ok = sum(1 for r in cr if r["success"] and r["completed"])
            if c_ok < full_ok:
                print(f"  {ABLATION_CONDITIONS[cond_name]['label']}: {c_ok}/{N_REPEATS} [下降]")

        # F1对比
        full_f1s = [r["f1_metrics"]["f1"] for r in full_runs
                    if r.get("f1_metrics") and "f1" in r["f1_metrics"]]
        for cond_name in ["A1_-ErrorMemory", "A2_-ParamRecommend", "A3_-AdvisorFeedback"]:
            cr = by_key[(ds_name, cond_name)]
            c_f1s = [r["f1_metrics"]["f1"] for r in cr
                     if r.get("f1_metrics") and "f1" in r["f1_metrics"]]
            if full_f1s and c_f1s:
                f_mean = np.mean(full_f1s)
                c_mean = np.mean(c_f1s)
                if c_mean < f_mean - 0.01:
                    print(f"  {ABLATION_CONDITIONS[cond_name]['label']}: F1={c_mean:.3f} vs Full={f_mean:.3f} (Δ={c_mean-f_mean:+.3f})")

    # ── 保存结果 ────────────────────────────────────────────────────────
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = RESULTS_DIR / f"e7_s6_ablation_{ts}.json"

    # 构建per-condition汇总
    summary = {}
    for cond_name in ["Full", "A1_-ErrorMemory", "A2_-ParamRecommend", "A3_-AdvisorFeedback"]:
        runs = by_cond[cond_name]
        times = [r["elapsed_s"] for r in runs]
        steps = [r["total_steps"] for r in runs]
        gf_att = [r["gf_attempts"] for r in runs]
        tools_n = [r["tools_used_count"] for r in runs]
        f1s = [r["f1_metrics"]["f1"] for r in runs
               if r.get("f1_metrics") and "f1" in r["f1_metrics"]]

        t_mean, t_std, t_min, t_max = stats(times)
        s_mean, s_std, s_min, s_max = stats(steps)
        g_mean, g_std, g_min, g_max = stats(gf_att)
        tool_mean, tool_std, tool_min, tool_max = stats(tools_n)
        f_mean, f_std, f_min, f_max = stats(f1s) if f1s else (0,0,0,0)

        # 按数据集拆分
        per_dataset = {}
        for ds_name in DATASETS:
            dr = [r for r in runs if r["dataset"] == ds_name]
            ds_times = [r["elapsed_s"] for r in dr]
            ds_steps = [r["total_steps"] for r in dr]
            ds_f1s = [r["f1_metrics"]["f1"] for r in dr
                      if r.get("f1_metrics") and "f1" in r["f1_metrics"]]
            dtm, dts, _, _ = stats(ds_times)
            dsm, dss, _, _ = stats(ds_steps)
            dfm, dfs, _, _ = stats(ds_f1s) if ds_f1s else (0,0,0,0)
            per_dataset[ds_name] = {
                "n": len(dr),
                "success": f"{sum(1 for r in dr if r['success'])}/{len(dr)}",
                "completed": f"{sum(1 for r in dr if r['completed'])}/{len(dr)}",
                "avg_elapsed_s": dtm,
                "elapsed_std": dts,
                "avg_steps": dsm,
                "steps_std": dss,
                "avg_f1": dfm,
                "f1_std": dfs,
            }

        summary[cond_name] = {
            "label": ABLATION_CONDITIONS[cond_name]["label"],
            "n_total": len(runs),
            "success_rate": f"{sum(1 for r in runs if r['success'])}/{len(runs)}",
            "completed_rate": f"{sum(1 for r in runs if r['completed'])}/{len(runs)}",
            "avg_elapsed_s": t_mean,
            "elapsed_std": t_std,
            "avg_steps": s_mean,
            "steps_std": s_std,
            "avg_gf_attempts": g_mean,
            "gf_std": g_std,
            "avg_tools_used": tool_mean,
            "tools_std": tool_std,
            "avg_f1": f_mean if f1s else None,
            "f1_std": f_std if f1s else None,
            "n_with_f1": len(f1s),
            "crs_correct": sum(1 for r in runs if r["crs_handled_correctly"] is True),
            "crs_wrong": sum(1 for r in runs if r["crs_handled_correctly"] is False),
            "per_dataset": per_dataset,
        }

    output = {
        "meta": {
            "experiment": "E7 v2 S6 Full-Pipeline Ablation (Enhanced)",
            "timestamp": datetime.now().isoformat(),
            "datasets": list(DATASETS.keys()),
            "model": LLM_MODEL,
            "temperature": 0,
            "cross_session_memory": False,
            "n_repeats": N_REPEATS,
            "max_iterations": MAX_ITERATIONS,
            "max_exec_time_s": MAX_EXEC_TIME,
            "conditions": list(ABLATION_CONDITIONS.keys()),
            "note": "v2强化版：n=5、双数据集(Alameda+Colorado)、含F1精度、max_iterations=35。"
                    "与S3消融互补——S3量化精度贡献，E7量化编排贡献。",
        },
        "summary": summary,
        "all_results": all_results,
    }

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n结果保存: {out_path}")
    print("Done!")


if __name__ == "__main__":
    main()
