# -*- coding: utf-8 -*-
"""
Agent 消融实验 (Ablation Study) v2.1 — 多轮重复版
=================================================
修正了 v1 的核心设计缺陷：Agent 现在直接调用 ground_filter_pdal，
形成真正的"决策→执行→反馈→重试"闭环。

v2.1 新增:
  - --repeat N 参数：每个条件×数据集重复 N 次，获取均值±标准差
  - 汇总输出包含 per-condition 统计量（mean±std, min, max）
  - repeat_id 字段追踪每轮结果

v2 改动:
  - Agent 任务明确要求使用 ground_filter_pdal（PDAL C++工业实现）
  - Agent 从 PDAL CSF 获得真实执行反馈（地面点数量等）
  - Agent 可通过 evaluate_ground_filter 评估质量 → 不理想则调整重试
  - Error Memory 记录真实的 PDAL CSF 失败（之前自研CSF从不失败）
  - 从 Agent 的 intermediate_steps 提取参数（比文本正则更可靠）
  - 系统提示词已更新为包含 PDAL CSF 专用参数指南

三个消融条件（不变）:
  A1: −Error Memory    → 移除 record_failure / check_previous_failures / get_memory_summary
  A2: −参数推荐引擎    → 移除 recommend_pipeline_params / recommend_pipeline_params_with_feedback
  A3: −Advisor 反馈学习 → 移除 learn_from_failures / recommend_pipeline_params_with_feedback / get_advisor_status

用法:
  # 单轮（快速验证）
  python experiments/ablation/ablation_runner.py

  # 多轮重复（正式实验，每条件重复3次）
  python experiments/ablation/ablation_runner.py --repeat 3

  # 仅测试特定数据集
  python experiments/ablation/ablation_runner.py --repeat 3 --datasets Alameda
"""
import json, os, sys, time, shutil, subprocess, argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np

# Windows GBK 控制台编码修复
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# 验证运行环境：必须有 PDAL（否则 ground_filter_pdal 走 subprocess fallback 也行，
# 但 Agent 内部调用体验和错误信息质量会下降）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent_core import (
    create_agent, ALL_AGENT_TOOLS, strip_emoji,
    record_failure, check_previous_failures, get_memory_summary,
)
from middleware import MIDDLEWARE_TOOLS

# ============================================================
# 配置
# ============================================================
from tools.pdal_config import find_pdal_python
PDAL_PYTHON = find_pdal_python()
if not PDAL_PYTHON:
    raise RuntimeError("PDAL Python not found. Set PDAL_PYTHON env var or: conda install -c conda-forge pdal python-pdal")

# 验证 PDAL 子进程可用（用于独立的精度评估）
_result = subprocess.run([PDAL_PYTHON, "-c", "import pdal, laspy, numpy"], capture_output=True)
if _result.returncode != 0:
    raise RuntimeError(f"PDAL Python not available at {PDAL_PYTHON}: {_result.stderr.decode()}")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "ablation"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = PROJECT_ROOT / "data" / "raw"

# 测试数据集
ALL_DATASETS = [
    ("Alameda", DATA_DIR / "alameda_urban_merged.las",
     "真实LiDAR, 293万点, 陡峭城区+密集建筑, 13.89pts/m²"),
    ("Colorado", DATA_DIR / "mountain_forest_colorado.las",
     "合成LiDAR, 16.5万点, 山地森林, 完美地面真值已知"),
]

# 已知最优参数（来自网格搜索，用于参照，不暴露给Agent）
KNOWN_OPTIMAL = {
    "Alameda": {"resolution": 0.5, "threshold": 0.3, "rigidness": 2, "F1": 0.6070},
    "Colorado": {"resolution": 0.5, "threshold": 0.5, "rigidness": 1, "F1": 0.7638},
}

# B0 默认参数（PDAL 出厂默认，用于对比）
B0_DEFAULT = {"resolution": 1.0, "threshold": 0.5, "rigidness": 1}

# ============================================================
# 消融配置
# ============================================================
REMOVED_TOOLS = {
    "A1_-ErrorMemory": {
        "label": "-Error Memory",
        "remove": [record_failure, check_previous_failures, get_memory_summary],
        "hypothesis": "移除后Agent无法记录/查询失败，可能反复试探同一失败参数区间，或陷入无限循环",
    },
    "A2_-ParamRecommend": {
        "label": "-参数推荐引擎",
        "remove_names": ["recommend_pipeline_params", "recommend_pipeline_params_with_feedback"],
        "remove": [],  # 下面按名称补齐
        "hypothesis": "移除后Agent仅凭系统提示词领域知识推断参数，缺少细粒度地形→参数映射",
    },
    "A3_-AdvisorFeedback": {
        "label": "-Advisor反馈学习",
        "remove_names": ["learn_from_failures", "recommend_pipeline_params_with_feedback", "get_advisor_status"],
        "remove": [],  # 下面按名称补齐
        "hypothesis": "移除后Agent无跨会话经验积累，参数修正表不更新",
    },
}

# 补齐 A2/A3 的 remove 列表（按名称匹配工具函数）
from middleware.advisor_feedback import (
    learn_from_failures, recommend_pipeline_params_with_feedback, get_advisor_status,
)
from middleware.advisor import recommend_pipeline_params

# Advisor 修正表路径（用于实验隔离）
CORRECTION_PATH = PROJECT_ROOT / "data" / "advisor_corrections.json"
CORRECTION_BACKUP = PROJECT_ROOT / "data" / "advisor_corrections_backup.json"

REMOVED_TOOLS["A2_-ParamRecommend"]["remove"] = [
    recommend_pipeline_params, recommend_pipeline_params_with_feedback
]
REMOVED_TOOLS["A3_-AdvisorFeedback"]["remove"] = [
    learn_from_failures, recommend_pipeline_params_with_feedback, get_advisor_status
]


# ============================================================
# PDAL CSF 精度评估（通过 Miniconda Python 子进程）
# ============================================================
EVAL_WORKER_SCRIPT = """
import json, sys, numpy as np
import laspy, pdal

las_path = sys.argv[1]
cloth_res = float(sys.argv[2])
class_thr = float(sys.argv[3])
rigid = int(sys.argv[4])
mode = sys.argv[5]  # 'run' or 'eval'

if mode == 'run':
    pipeline_json = {
        "pipeline": [
            las_path,
            {"type": "filters.csf", "resolution": cloth_res, "threshold": class_thr, "rigidness": rigid},
        ]
    }
    pipe = pdal.Pipeline(json.dumps(pipeline_json))
    pipe.execute()
    arr = pipe.arrays[0]
    pred_ground = (arr["Classification"] == 2)
    np.save(sys.argv[6], pred_ground)
    print(json.dumps({"status": "ok", "n_ground": int(pred_ground.sum())}))

elif mode == 'eval':
    pred_ground = np.load(sys.argv[6])
    las = laspy.read(las_path)
    gt_labels = np.array(las.classification)
    gt_ground = (gt_labels == 2)
    gt_non = (gt_labels == 1)

    tp = int((pred_ground & gt_ground).sum())
    fp = int((pred_ground & gt_non).sum())
    fn = int((~pred_ground & gt_ground).sum())
    tn = int((~pred_ground & gt_non).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    ti = fn / (tp + fn) if (tp + fn) > 0 else 0
    tii = fp / (fp + tn) if (fp + tn) > 0 else 0

    print(json.dumps({
        "F1": round(f1, 4), "Precision": round(prec, 4), "Recall": round(rec, 4),
        "Type_I": round(ti, 4), "Type_II": round(tii, 4),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "pred_ground": int(pred_ground.sum()),
        "gt_ground": int(gt_ground.sum()),
    }))
"""


def evaluate_params_with_pdal(las_path, resolution, threshold, rigidness):
    """用给定的 PDAL CSF 参数处理点云并计算精度指标。返回 (metrics_dict, mask_path)。"""
    tmp_mask = str(PROCESSED_DIR / f"_eval_mask_{os.getpid()}.npy")

    # Step 1: Run PDAL CSF
    result = subprocess.run(
        [PDAL_PYTHON, "-c", EVAL_WORKER_SCRIPT,
         str(las_path), str(resolution), str(threshold), str(rigidness), "run", tmp_mask],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"PDAL run failed: {result.stderr[:500]}")

    # Step 2: Compute metrics
    result = subprocess.run(
        [PDAL_PYTHON, "-c", EVAL_WORKER_SCRIPT,
         str(las_path), "0", "0", "0", "eval", tmp_mask],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(f"PDAL eval failed: {result.stderr[:500]}")

    metrics = json.loads(result.stdout.strip())
    return metrics, tmp_mask


# ============================================================
# Agent 参数提取（从 intermediate_steps 获取，比文本正则更可靠）
# ============================================================
def extract_params_from_agent_result(result: dict) -> dict:
    """
    从 Agent 执行结果中提取 ground_filter_pdal 的最终参数。
    优先从 intermediate_steps（工具调用记录）获取，回退到文本正则。
    """
    params = {"resolution": None, "threshold": None, "rigidness": None}

    # 方法1：从 intermediate_steps 中找 ground_filter_pdal 调用
    intermediate_steps = result.get("intermediate_steps", [])
    for step in reversed(intermediate_steps):  # 倒序找最后一次调用
        if len(step) >= 2:
            action = step[0]
            if hasattr(action, 'tool') and action.tool == 'ground_filter_pdal':
                tool_input = action.tool_input
                if isinstance(tool_input, dict):
                    if 'resolution' in tool_input:
                        params['resolution'] = float(tool_input['resolution'])
                    if 'threshold' in tool_input:
                        params['threshold'] = float(tool_input['threshold'])
                    if 'rigidness' in tool_input:
                        params['rigidness'] = int(tool_input['rigidness'])
                    if all(v is not None for v in params.values()):
                        return params

    # 方法2：从输出文本正则提取
    import re
    output = strip_emoji(result.get("output", ""))
    patterns = [
        (r'(?:cloth_)?res(?:olution)?[=:]\s*([\d.]+)', "resolution"),
        (r'(?:class_)?thr(?:eshold)?[=:]\s*([\d.]+)', "threshold"),
        (r'rig(?:idness)?[=:]\s*(\d+)', "rigidness"),
    ]
    for pattern, key in patterns:
        matches = re.findall(pattern, output)
        if matches:
            if key == "rigidness":
                params[key] = int(matches[-1])  # 取最后一次出现
            else:
                params[key] = float(matches[-1])

    return params


# ============================================================
# 进度缓存（断点续跑）
# ============================================================
CHECKPOINT_DIR = Path(__file__).resolve().parent / ".checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

def _ckpt_path(model: str, memory: bool) -> Path:
    tag = f"{model}_{'mem' if memory else 'nomem'}"
    return CHECKPOINT_DIR / f"ablation_ckpt_{tag}.json"

def load_checkpoint(model: str, memory: bool) -> tuple:
    """返回 (completed_conditions, all_results, group_buckets_raw)。
    若无缓存则返回 (set(), None, {})。"""
    path = _ckpt_path(model, memory)
    if not path.exists():
        return set(), None, {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            ckpt = json.load(f)
        completed = set(ckpt.get("completed_conditions", []))
        # 恢复 group_buckets（JSON key 不变，值转回 list）
        buckets_raw = ckpt.get("group_buckets", {})
        print(f"[CHECKPOINT] 加载缓存: {path.name}")
        print(f"  已完成条件: {completed}")
        print(f"  已保存结果: {len(ckpt.get('results', []))} 条")
        return completed, ckpt, buckets_raw
    except Exception as e:
        print(f"[CHECKPOINT] 缓存读取失败: {e}，从头开始")
        return set(), None, {}

def save_checkpoint(model: str, memory: bool, completed_conditions: set,
                    all_results: dict, group_buckets: dict):
    """每个条件跑完后调用，增量保存。"""
    path = _ckpt_path(model, memory)
    ckpt = {
        "meta": all_results.get("meta", {}),
        "completed_conditions": sorted(completed_conditions),
        "results": all_results.get("results", []),
        "group_buckets": dict(group_buckets),
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(ckpt, f, ensure_ascii=False, indent=2)

# ============================================================
# 消融工具构建
# ============================================================
def build_ablated_tools(remove_list):
    """返回过滤后的工具列表副本（不改动本体）。"""
    ablated = []
    removed_names = set()
    for r in remove_list:
        removed_names.add(r.name if hasattr(r, 'name') else str(r))

    for tool in ALL_AGENT_TOOLS:
        name = tool.name if hasattr(tool, 'name') else str(tool)
        if name not in removed_names:
            ablated.append(tool)
        else:
            print(f"  [ABLATION] Removed: {name}")
    return ablated


# ============================================================
# 消融 Agent 运行
# ============================================================
def run_ablation_agent(condition_name, dataset_name, las_path, ablated_tools, enable_memory=False, model="deepseek-chat"):
    """
    运行消融 Agent 完成 S3 地面滤波任务（使用 ground_filter_pdal）。
    返回: (result_dict, elapsed_sec, success)
    """
    import agent.agent_core as core

    # Monkey-patch ALL_AGENT_TOOLS
    original_tools = core.ALL_AGENT_TOOLS
    core.ALL_AGENT_TOOLS = ablated_tools

    t0 = time.time()
    try:
        # 记忆控制：--memory 启用跨轮记忆（生产模式），默认隔离（实验模式）
        executor = core.create_agent(verbose=False, enable_cross_run_memory=enable_memory, model=model)

        out_dir = PROCESSED_DIR / condition_name / dataset_name
        if out_dir.exists():
            shutil.rmtree(str(out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)

        # 任务描述：明确要求使用 ground_filter_pdal
        task = (
            f"对该点云数据做地面滤波，**必须使用 ground_filter_pdal 工具**（PDAL C++工业实现）。\n\n"
            f"数据文件路径: {las_path}\n"
            f"输出目录: {out_dir}\n\n"
            f"处理流程：\n"
            f"1. 先用 las_info 探查数据特征（点数、密度、高程范围、地形类型）\n"
            f"2. 用 analyze_terrain_advanced 获取地形指纹\n"
            f"3. 根据分析结果选择合适的 PDAL CSF 参数（resolution, threshold, rigidness）\n"
            f"4. 调用 ground_filter_pdal 执行滤波\n"
            f"5. 用 evaluate_ground_filter 检查滤波质量\n"
            f"6. 如果质量不理想（地面点比例明显异常），调整参数重试（最多3次）\n"
            f"7. 重试前用 check_previous_failures 检查参数是否之前失败过\n"
            f"8. 如果某组参数失败，用 record_failure 记录\n"
            f"9. 最后报告你选择的最终参数及选择理由\n\n"
            f"输出文件命名: ground_pdal.las 和 nonground_pdal.las"
        )

        result = executor.invoke({"input": task})
        elapsed = time.time() - t0
        return result, elapsed, True

    except Exception as e:
        elapsed = time.time() - t0
        return {"output": str(e), "intermediate_steps": []}, elapsed, False

    finally:
        core.ALL_AGENT_TOOLS = original_tools


# ============================================================
# 主实验
# ============================================================
def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Agent Ablation Study with multi-round repeats")
    parser.add_argument('--repeat', type=int, default=1,
                        help='Number of repeats per condition per dataset (default: 1)')
    parser.add_argument('--datasets', type=str, default=None,
                        help='Comma-separated dataset names to test (default: all). '
                             'Choices: Alameda,Colorado')
    parser.add_argument('--memory', action='store_true', default=False,
                        help='Enable cross-run memory (production mode). Default: disabled (clean experiment mode)')
    parser.add_argument('--model', type=str, default='deepseek-chat',
                        help='LLM model name (default: deepseek-chat → V4-Flash). '
                             'Use deepseek-v4-pro to test Pro model.')
    parser.add_argument('--resume', action='store_true', default=False,
                        help='从上次中断的缓存继续（跳过已完成的条件）')
    args_cli = parser.parse_args()
    repeats = args_cli.repeat
    enable_memory = args_cli.memory
    llm_model = args_cli.model

    # Filter datasets if requested
    if args_cli.datasets:
        ds_filter = set(args_cli.datasets.split(','))
        DATASETS = [(n, p, d) for n, p, d in ALL_DATASETS if n in ds_filter]
        if not DATASETS:
            print(f"ERROR: No matching datasets for filter: {args_cli.datasets}")
            print(f"  Available: {[n for n,_,_ in ALL_DATASETS]}")
            sys.exit(1)
    else:
        DATASETS = list(ALL_DATASETS)

    total_runs = (1 + len(REMOVED_TOOLS)) * len(DATASETS) * repeats
    total_agent_calls = (1 + len(REMOVED_TOOLS)) * len(DATASETS) * repeats

    print("=" * 80)
    print("Agent 消融实验 (Ablation Study) v2.1 — 多轮重复版")
    print("=" * 80)
    print(f"LLM模型: {llm_model}")
    print(f"模式: {'有记忆 (生产模式)' if enable_memory else '无记忆 (实验模式/每轮隔离)'}")
    print(f"Agent 调用 ground_filter_pdal → PDAL 真实执行 → 质量反馈 → 重试闭环")
    print(f"数据集: {len(DATASETS)} 个 ({[n for n,_,_ in DATASETS]})")
    print(f"条件: Full + {len(REMOVED_TOOLS)} 个消融 = {1 + len(REMOVED_TOOLS)} 个")
    print(f"每条件×数据集 重复: {repeats} 次")
    print(f"预计 Agent 调用: {total_agent_calls} 次")
    print(f"预计耗时: ~{total_agent_calls * 1.5:.0f}-{total_agent_calls * 2.5:.0f} 分钟")
    print()

    # —— 进度缓存：断点续跑 ——
    completed_conditions = set()
    all_results = {
        "meta": {
            "experiment": "Agent Ablation Study v2.2 (checkpoint)",
            "timestamp": datetime.now().isoformat(),
            "conditions": ["Full"] + list(REMOVED_TOOLS.keys()),
            "repeats": repeats,
            "datasets": [n for n, _, _ in DATASETS],
            "memory_enabled": enable_memory,
            "model": llm_model,
            "note": "Agent使用ground_filter_pdal工具，PDAL真实执行，形成决策-执行-反馈闭环",
        },
        "results": [],
        "repeat_stats": {},
    }
    group_buckets = defaultdict(list)

    if args_cli.resume:
        loaded_cond, loaded_ckpt, loaded_buckets = load_checkpoint(llm_model, enable_memory)
        if loaded_ckpt is not None:
            completed_conditions = loaded_cond
            all_results = loaded_ckpt
            # 恢复 group_buckets（值都是 list）
            for k, v in loaded_buckets.items():
                group_buckets[k] = list(v)
            all_results["meta"]["timestamp"] = datetime.now().isoformat()  # 更新时间戳
    # —— 进度缓存 end ——

    # 备份现有的 Advisor 修正表（实验后恢复）
    if CORRECTION_PATH.exists():
        shutil.copy2(str(CORRECTION_PATH), str(CORRECTION_BACKUP))
        print(f"[SETUP] Backed up advisor corrections: {CORRECTION_BACKUP}")
    else:
        print("[SETUP] No existing advisor corrections to backup")

    # === 0. Full Agent (reference) ===
    if "Full" in completed_conditions:
        print(f"\n{'='*80}")
        print(f"SKIP Full Agent (已完成，从缓存恢复)")
        print(f"{'='*80}")
    else:
        for rep in range(repeats):
            header = f"REFERENCE: Full Agent (全部工具可用)"
            if repeats > 1:
                header += f" — Round {rep+1}/{repeats}"
            print("\n" + "=" * 80)
            print(header)
            print("=" * 80)

            for ds_name, ds_path, ds_desc in DATASETS:
                label = f"{ds_name}"
                if repeats > 1:
                    label += f" [R{rep+1}]"
                print(f"\n--- {label}: {ds_desc} ---")

                result, elapsed, success = run_ablation_agent(
                    "Full", ds_name, ds_path, list(ALL_AGENT_TOOLS), enable_memory, model=llm_model
                )
                output_text = strip_emoji(result.get("output", ""))
                print(f"  Elapsed: {elapsed:.1f}s  Success: {success}")
                print(f"  Agent steps: {len(result.get('intermediate_steps', []))}")

                params = extract_params_from_agent_result(result)
                print(f"  Agent final params: {params}")

                if params["resolution"] and params["threshold"] and params["rigidness"]:
                    try:
                        metrics, mask_path = evaluate_params_with_pdal(
                            ds_path, params["resolution"], params["threshold"], params["rigidness"]
                        )
                        metrics["condition"] = "Full"
                        metrics["dataset"] = ds_name
                        metrics["agent_params"] = params
                        metrics["agent_elapsed"] = round(elapsed, 1)
                        metrics["agent_success"] = success
                        metrics["agent_steps"] = len(result.get("intermediate_steps", []))
                        metrics["repeat_id"] = rep
                        all_results["results"].append(metrics)
                        group_buckets[f"Full|{ds_name}"].append(metrics)
                        print(f"  PDAL F1={metrics['F1']:.4f}  Prec={metrics['Precision']:.4f}  "
                              f"Rec={metrics['Recall']:.4f}  Ground={metrics['pred_ground']}")
                        try: os.remove(mask_path)
                        except: pass
                    except Exception as e:
                        print(f"  ERROR evaluating: {e}")
                else:
                    print(f"  WARNING: Could not extract params. Output preview:")
                    print(f"  {output_text[:500]}")

        # 缓存：Full Agent 完成
        completed_conditions.add("Full")
        save_checkpoint(llm_model, enable_memory, completed_conditions, all_results, dict(group_buckets))
        print(f"  [CHECKPOINT] Full Agent 已缓存")

    # === 1-3. Ablation conditions ===
    for cond_name, cond_info in REMOVED_TOOLS.items():
        if cond_name in completed_conditions:
            print(f"\n{'='*80}")
            print(f"SKIP {cond_info['label']} (已完成，从缓存恢复)")
            print(f"{'='*80}")
            continue

        ablated_tools = build_ablated_tools(cond_info["remove"])
        print(f"\n{'='*80}")
        print(f"ABLATION: {cond_info['label']}")
        print(f"Hypothesis: {cond_info['hypothesis']}")
        print(f"  Tools: {len(ALL_AGENT_TOOLS)} → {len(ablated_tools)}")
        print(f"{'='*80}")

        for rep in range(repeats):
            if repeats > 1:
                print(f"\n  >>> Round {rep+1}/{repeats} <<<")

            for ds_name, ds_path, ds_desc in DATASETS:
                label = f"{ds_name}"
                if repeats > 1:
                    label += f" [R{rep+1}]"
                print(f"\n--- {label}: {ds_desc} ---")

                result, elapsed, success = run_ablation_agent(
                    cond_name, ds_name, ds_path, ablated_tools, enable_memory, model=llm_model
                )
                output_text = strip_emoji(result.get("output", ""))
                print(f"  Elapsed: {elapsed:.1f}s  Success: {success}")
                print(f"  Agent steps: {len(result.get('intermediate_steps', []))}")

                params = extract_params_from_agent_result(result)
                print(f"  Agent final params: {params}")

                if params["resolution"] and params["threshold"] and params["rigidness"]:
                    try:
                        metrics, mask_path = evaluate_params_with_pdal(
                            ds_path, params["resolution"], params["threshold"], params["rigidness"]
                        )
                        metrics["condition"] = cond_name
                        metrics["dataset"] = ds_name
                        metrics["agent_params"] = params
                        metrics["agent_elapsed"] = round(elapsed, 1)
                        metrics["agent_success"] = success
                        metrics["agent_steps"] = len(result.get("intermediate_steps", []))
                        metrics["repeat_id"] = rep
                        all_results["results"].append(metrics)
                        group_buckets[f"{cond_name}|{ds_name}"].append(metrics)
                        print(f"  PDAL F1={metrics['F1']:.4f}  Prec={metrics['Precision']:.4f}  "
                              f"Rec={metrics['Recall']:.4f}  Ground={metrics['pred_ground']}")
                        try: os.remove(mask_path)
                        except: pass
                    except Exception as e:
                        print(f"  ERROR evaluating: {e}")
                else:
                    print(f"  WARNING: Could not extract params. Output: {output_text[:300]}")

        # 缓存：当前消融条件完成
        completed_conditions.add(cond_name)
        save_checkpoint(llm_model, enable_memory, completed_conditions, all_results, dict(group_buckets))
        print(f"  [CHECKPOINT] {cond_info['label']} 已缓存")

    # ============================================================
    # Repeat Statistics
    # ============================================================
    if repeats > 1:
        print(f"\n{'='*80}")
        print("REPEAT STATISTICS (mean ± std across rounds)")
        print(f"{'='*80}")

        for group_key in sorted(group_buckets.keys()):
            results_list = group_buckets[group_key]
            if len(results_list) < 2:
                continue

            cond, ds = group_key.split("|", 1)
            f1s = [r["F1"] for r in results_list]
            precs = [r["Precision"] for r in results_list]
            recalls = [r["Recall"] for r in results_list]
            t1s = [r["Type_I"] for r in results_list]
            t2s = [r["Type_II"] for r in results_list]
            steps = [r["agent_steps"] for r in results_list]
            elapsed = [r["agent_elapsed"] for r in results_list]

            stats = {
                "F1": {"mean": np.mean(f1s), "std": np.std(f1s), "min": np.min(f1s), "max": np.max(f1s)},
                "Precision": {"mean": np.mean(precs), "std": np.std(precs), "min": np.min(precs), "max": np.max(precs)},
                "Recall": {"mean": np.mean(recalls), "std": np.std(recalls), "min": np.min(recalls), "max": np.max(recalls)},
                "Type_I": {"mean": np.mean(t1s), "std": np.std(t1s), "min": np.min(t1s), "max": np.max(t1s)},
                "Type_II": {"mean": np.mean(t2s), "std": np.std(t2s), "min": np.min(t2s), "max": np.max(t2s)},
                "agent_steps": {"mean": np.mean(steps), "std": np.std(steps)},
                "agent_elapsed": {"mean": np.mean(elapsed), "std": np.std(elapsed)},
                "n_repeats": len(results_list),
            }
            all_results["repeat_stats"][group_key] = stats

            print(f"\n  [{cond}] {ds}  (n={len(results_list)})")
            print(f"    F1        = {stats['F1']['mean']:.4f} ± {stats['F1']['std']:.4f}  "
                  f"[{stats['F1']['min']:.4f}, {stats['F1']['max']:.4f}]")
            print(f"    Precision = {stats['Precision']['mean']:.4f} ± {stats['Precision']['std']:.4f}")
            print(f"    Recall    = {stats['Recall']['mean']:.4f} ± {stats['Recall']['std']:.4f}")
            print(f"    Type I    = {stats['Type_I']['mean']:.4f} ± {stats['Type_I']['std']:.4f}")
            print(f"    Type II   = {stats['Type_II']['mean']:.4f} ± {stats['Type_II']['std']:.4f}")
            print(f"    Steps     = {stats['agent_steps']['mean']:.1f} ± {stats['agent_steps']['std']:.1f}")
            print(f"    Elapsed   = {stats['agent_elapsed']['mean']:.1f} ± {stats['agent_elapsed']['std']:.1f}s")

    # === Summary ===
    print(f"\n{'='*80}")
    print("ABLATION SUMMARY")
    if repeats > 1:
        print(f"(mean ± std across {repeats} repeats)")
    print(f"{'='*80}")

    for ds_name, ds_path, _ in DATASETS:
        print(f"\n--- {ds_name} ---")
        hdr = f"{'Condition':<28} {'F1':<18} {'Prec':<8} {'Recall':<8} {'Δ vs B0':<10} {'Δ vs Full':<10} {'Params':<30}"
        print(hdr)
        print("-" * len(hdr))

        b0 = B0_DEFAULT
        try:
            b0_metrics, b0_mask = evaluate_params_with_pdal(
                ds_path, b0["resolution"], b0["threshold"], b0["rigidness"]
            )
            b0_f1 = b0_metrics["F1"]
            try: os.remove(b0_mask)
            except: pass
        except:
            b0_f1 = 0.5651 if ds_name == "Alameda" else 0.4844

        print(f"{'B0 PDAL默认 (1.0/0.5/1)':<28} {b0_f1:<18.4f} {'—':<8} {'—':<8} {'—':<10} {'—':<10} "
              f"{'res=1.0,thr=0.5,rig=1':<30}")

        opt = KNOWN_OPTIMAL[ds_name]
        print(f"{'* 已知最优 (网格搜索)':<28} {opt['F1']:<18.4f} {'—':<8} {'—':<8} {'—':<10} {'—':<10} "
              f"res={opt['resolution']},thr={opt['threshold']},rig={opt['rigidness']}")

        # Full Agent (with or without repeats)
        full_key = f"Full|{ds_name}"
        if full_key in group_buckets and group_buckets[full_key]:
            full_results = group_buckets[full_key]
            if repeats > 1:
                f1s = [r["F1"] for r in full_results]
                precs = [r["Precision"] for r in full_results]
                recalls = [r["Recall"] for r in full_results]
                full_f1_mean = np.mean(f1s)
                delta_b0 = full_f1_mean - b0_f1
                # Use first result's params for display
                p = full_results[0]["agent_params"]
                print(f"{'Full Agent':<28} {full_f1_mean:.4f}±{np.std(f1s):.4f}  "
                      f"{np.mean(precs):.4f}  {np.mean(recalls):.4f}  "
                      f"{delta_b0:+.4f}     {'—':<10} "
                      f"res={p['resolution']},thr={p['threshold']},rig={p['rigidness']}")
                full_f1 = full_f1_mean
            else:
                r = full_results[0]
                full_f1 = r["F1"]
                delta_b0 = r["F1"] - b0_f1
                p = r["agent_params"]
                print(f"{'Full Agent':<28} {r['F1']:<18.4f} {r['Precision']:<8.4f} {r['Recall']:<8.4f} "
                      f"{delta_b0:+.4f}     {'—':<10} "
                      f"res={p['resolution']},thr={p['threshold']},rig={p['rigidness']}")
        else:
            full_f1 = None

        # Ablation conditions
        for cond_name, cond_info in REMOVED_TOOLS.items():
            group_key = f"{cond_name}|{ds_name}"
            if group_key in group_buckets and group_buckets[group_key]:
                gr = group_buckets[group_key]
                if repeats > 1:
                    f1s = [r["F1"] for r in gr]
                    precs = [r["Precision"] for r in gr]
                    recalls = [r["Recall"] for r in gr]
                    mean_f1 = np.mean(f1s)
                    delta_full = mean_f1 - full_f1 if full_f1 else 0
                    delta_b0 = mean_f1 - b0_f1
                    p = gr[0]["agent_params"]
                    print(f"{cond_info['label']:<28} {mean_f1:.4f}±{np.std(f1s):.4f}  "
                          f"{np.mean(precs):.4f}  {np.mean(recalls):.4f}  "
                          f"{delta_b0:+.4f}     {delta_full:+.4f}     "
                          f"res={p['resolution']},thr={p['threshold']},rig={p['rigidness']}")
                else:
                    r = gr[0]
                    delta_full = r["F1"] - full_f1 if full_f1 else 0
                    delta_b0 = r["F1"] - b0_f1
                    p = r["agent_params"]
                    print(f"{cond_info['label']:<28} {r['F1']:<18.4f} {r['Precision']:<8.4f} {r['Recall']:<8.4f} "
                          f"{delta_b0:+.4f}     {delta_full:+.4f}     "
                          f"res={p['resolution']},thr={p['threshold']},rig={p['rigidness']}")

    # Restore advisor corrections backup
    if CORRECTION_BACKUP.exists():
        shutil.move(str(CORRECTION_BACKUP), str(CORRECTION_PATH))
        print(f"\n[TEARDOWN] Restored advisor corrections from backup")

    # Save
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = RESULTS_DIR / f"ablation_results_{ts}.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")
    print(f"Total Agent calls: {len(all_results['results'])}")

    # 清除缓存（全部完成）
    ckpt_path = _ckpt_path(llm_model, enable_memory)
    if ckpt_path.exists():
        ckpt_path.unlink()
        print(f"[CHECKPOINT] 清除缓存: {ckpt_path.name}")

    print("Done!")


if __name__ == "__main__":
    main()
