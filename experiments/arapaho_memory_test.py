# -*- coding: utf-8 -*-
"""
CO Arapaho 真实山区LiDAR — 记忆 vs 无记忆 对比实验
===================================================
目的: 验证Advisor跨会话记忆在真实山区LiDAR上是否有效
      （合成Colorado上的+0.170效应能否在真实数据上复现）

实验设计:
  - 数据集: CO Arapaho NF 2023 瓦片 04450B (15.1M点, 1km×1km, 山地森林)
  - 条件: Full Agent only (全部组件可用)
  - n=5 无记忆 (实验模式, 每轮隔离)
  - n=5 有记忆 (生产模式, 跨轮修正表累积)
  - 合计: 10次 Agent 调用

参照:
  - B0 (PDAL默认): F1=0.9785
  - Agent单次 (20瓦片实验): F1=0.9288
  - 网格搜索最优: F1=0.9999 (res=0.5, thr=1.5, rig=1)

用法:
  python experiments/arapaho_memory_test.py
"""
import json, os, sys, time, shutil, subprocess
from pathlib import Path
from datetime import datetime

import numpy as np

# Windows GBK 修复
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent_core import ALL_AGENT_TOOLS, strip_emoji, create_agent
from experiments.ablation.ablation_runner import (
    run_ablation_agent, extract_params_from_agent_result, evaluate_params_with_pdal,
    PROCESSED_DIR as ABLATION_PROCESSED_DIR, RESULTS_DIR as ABLATION_RESULTS_DIR,
)

# ============================================================
# 配置
# ============================================================
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "usgs_3dep" / "CO_ArapahoNF_2023_40304450.laz"
MODEL = "deepseek-chat"  # V4-Flash
REPEATS = 5

# 已知参照
B0_F1 = 0.9785       # PDAL CSF 默认参数 (res=1.0/thr=0.5/rig=1)
ORACLE_F1 = 0.9999   # 网格搜索最优 (res=0.5/thr=1.5/rig=1)
ORACLE_PARAMS = {"resolution": 0.5, "threshold": 1.5, "rigidness": 1}
AGENT_SINGLE_F1 = 0.9288  # 20瓦片实验中Agent单次运行

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Advisor修正表处理
CORRECTION_PATH = PROJECT_ROOT / "data" / "advisor_corrections.json"
CORRECTION_BACKUP = PROJECT_ROOT / "data" / "advisor_corrections_backup_arapaho.json"


def reset_advisor_table():
    """清空Advisor修正表，确保无记忆模式从零开始"""
    if CORRECTION_PATH.exists():
        shutil.copy2(str(CORRECTION_PATH), str(CORRECTION_BACKUP))
    # 写入空表
    CORRECTION_PATH.write_text(json.dumps({}, ensure_ascii=False))


def restore_advisor_table():
    """恢复原始Advisor修正表"""
    if CORRECTION_BACKUP.exists():
        shutil.move(str(CORRECTION_BACKUP), str(CORRECTION_PATH))


def run_n_rounds(n, enable_memory, label):
    """运行 n 轮 Full Agent，返回结果列表。"""
    results = []
    for i in range(n):
        print(f"\n{'─'*70}")
        print(f"  [{label}] Round {i+1}/{n}")
        print(f"{'─'*70}")

        result, elapsed, success = run_ablation_agent(
            "Full_Arapaho", "Arapaho", DATA_PATH,
            list(ALL_AGENT_TOOLS),
            enable_memory=enable_memory,
            model=MODEL,
        )
        output_text = strip_emoji(result.get("output", ""))
        print(f"  Elapsed: {elapsed:.1f}s  Success: {success}")
        print(f"  Steps: {len(result.get('intermediate_steps', []))}")

        params = extract_params_from_agent_result(result)
        print(f"  Agent final params: {params}")

        if params["resolution"] and params["threshold"] and params["rigidness"]:
            try:
                metrics, mask_path = evaluate_params_with_pdal(
                    DATA_PATH,
                    params["resolution"], params["threshold"], params["rigidness"],
                )
                metrics["repeat_id"] = i
                metrics["agent_params"] = params
                metrics["agent_elapsed"] = round(elapsed, 1)
                metrics["agent_success"] = success
                metrics["agent_steps"] = len(result.get("intermediate_steps", []))
                results.append(metrics)
                print(f"  PDAL F1={metrics['F1']:.4f}  Prec={metrics['Precision']:.4f}  "
                      f"Recall={metrics['Recall']:.4f}  Ground={metrics['pred_ground']}")
                try: os.remove(mask_path)
                except: pass
            except Exception as e:
                print(f"  ERROR evaluating: {e}")
                results.append({"error": str(e), "repeat_id": i, "agent_params": params})
        else:
            print(f"  WARNING: Could not extract params. Output: {output_text[:300]}")
            results.append({"error": "param_extraction_failed", "repeat_id": i,
                           "agent_output": output_text[:500]})
    return results


def compute_stats(results_list):
    """计算均值±标准差"""
    valid = [r for r in results_list if "F1" in r]
    if not valid:
        return {"n_valid": 0}
    f1s = [r["F1"] for r in valid]
    precs = [r["Precision"] for r in valid]
    recalls = [r["Recall"] for r in valid]
    t1s = [r["Type_I"] for r in valid]
    t2s = [r["Type_II"] for r in valid]
    return {
        "n_valid": len(valid),
        "F1": {"mean": float(np.mean(f1s)), "std": float(np.std(f1s)),
               "min": float(np.min(f1s)), "max": float(np.max(f1s))},
        "Precision": {"mean": float(np.mean(precs)), "std": float(np.std(precs))},
        "Recall": {"mean": float(np.mean(recalls)), "std": float(np.std(recalls))},
        "Type_I": {"mean": float(np.mean(t1s)), "std": float(np.std(t1s))},
        "Type_II": {"mean": float(np.mean(t2s)), "std": float(np.std(t2s))},
        "raw_values": [round(f, 4) for f in f1s],
    }


def main():
    print("=" * 75)
    print("CO Arapaho 真实山区LiDAR — 记忆 vs 无记忆 对比实验")
    print("=" * 75)
    print(f"数据: {DATA_PATH.name} (15.1M pts, 1km×1km, 山地森林)")
    print(f"模型: {MODEL} (V4-Flash)")
    print(f"实验: Full Agent, n={REPEATS} × 2 模式 = {REPEATS*2} 次调用")
    print(f"参照: B0 F1={B0_F1:.4f}  网格最优 F1={ORACLE_F1:.4f}  Agent单次 F1={AGENT_SINGLE_F1:.4f}")
    print()

    # ================================================================
    # Phase 1: 无记忆模式 (每轮隔离，修正表重置)
    # ================================================================
    print("=" * 75)
    print("PHASE 1: 无记忆模式 (实验模式, 每轮从零开始)")
    print("=" * 75)
    reset_advisor_table()
    results_no_memory = run_n_rounds(REPEATS, enable_memory=False, label="NO-MEM")

    # ================================================================
    # Phase 2: 有记忆模式 (修正表跨轮累积)
    # ================================================================
    print("\n" + "=" * 75)
    print("PHASE 2: 有记忆模式 (生产模式, 修正表跨轮累积)")
    print("=" * 75)
    # 重新清空修正表（确保从零开始积累，不受之前实验影响）
    reset_advisor_table()
    results_with_memory = run_n_rounds(REPEATS, enable_memory=True, label="WITH-MEM")

    # 恢复原始Advisor修正表
    restore_advisor_table()

    # ================================================================
    # 统计与对比
    # ================================================================
    stats_no = compute_stats(results_no_memory)
    stats_yes = compute_stats(results_with_memory)

    print("\n")
    print("=" * 75)
    print("RESULTS SUMMARY")
    print("=" * 75)

    print(f"\n{'指标':<18} {'B0默认':>10} {'无记忆 (n=' + str(stats_no.get('n_valid',0)) + ')':>22} {'有记忆 (n=' + str(stats_yes.get('n_valid',0)) + ')':>22} {'记忆效应 Δ':>12}")
    print("-" * 90)

    if stats_no["n_valid"] > 0 and stats_yes["n_valid"] > 0:
        for metric in ["F1", "Precision", "Recall", "Type_I", "Type_II"]:
            no_mean = stats_no[metric]["mean"]
            no_std = stats_no[metric]["std"]
            yes_mean = stats_yes[metric]["mean"]
            yes_std = stats_yes[metric]["std"]
            delta = yes_mean - no_mean
            # B0 reference (only F1 is known for B0)
            b0_str = f"{B0_F1:.4f}" if metric == "F1" else "—"
            print(f"{metric:<18} {b0_str:>10}  {no_mean:.4f}±{no_std:.4f}    {yes_mean:.4f}±{yes_std:.4f}    {delta:+.4f}")
    else:
        print("  (部分实验失败，统计数据不完整)")

    # 逐轮对比
    print(f"\n{'逐轮F1对比':─^75}")
    print(f"{'Round':<8} {'无记忆 F1':>12} {'有记忆 F1':>12} {'Δ':>10}")
    print("-" * 48)
    f1_no = [r.get("F1", None) for r in results_no_memory]
    f1_yes = [r.get("F1", None) for r in results_with_memory]
    for i in range(REPEATS):
        no_str = f"{f1_no[i]:.4f}" if f1_no[i] is not None else "FAIL"
        yes_str = f"{f1_yes[i]:.4f}" if f1_yes[i] is not None else "FAIL"
        if f1_no[i] is not None and f1_yes[i] is not None:
            delta = f1_yes[i] - f1_no[i]
            print(f"R{i+1:<7} {no_str:>12}  {yes_str:>12}  {delta:+.4f}")
        else:
            print(f"R{i+1:<7} {no_str:>12}  {yes_str:>12}  {'—':>10}")

    # 参数轨迹
    print(f"\n{'Agent选择的参数':─^75}")
    print(f"{'Round':<8} {'无记忆 参数':>30} {'有记忆 参数':>30}")
    print("-" * 72)
    for i in range(REPEATS):
        p_no = results_no_memory[i].get("agent_params", {})
        p_yes = results_with_memory[i].get("agent_params", {})
        no_str = f"res={p_no.get('resolution','?')}, thr={p_no.get('threshold','?')}, rig={p_no.get('rigidness','?')}"
        yes_str = f"res={p_yes.get('resolution','?')}, thr={p_yes.get('threshold','?')}, rig={p_yes.get('rigidness','?')}"
        print(f"R{i+1:<7} {no_str:>30}  {yes_str:>30}")

    # ================================================================
    # 保存
    # ================================================================
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    output = {
        "experiment": "CO Arapaho Real Mountain LiDAR — Memory vs No-Memory",
        "timestamp": datetime.now().isoformat(),
        "data": str(DATA_PATH),
        "model": MODEL,
        "repeats": REPEATS,
        "references": {
            "B0_F1": B0_F1,
            "oracle_F1": ORACLE_F1,
            "oracle_params": ORACLE_PARAMS,
            "agent_single_F1 (20-tile)": AGENT_SINGLE_F1,
        },
        "no_memory": {
            "stats": stats_no,
            "results": results_no_memory,
        },
        "with_memory": {
            "stats": stats_yes,
            "results": results_with_memory,
        },
        "memory_effect": {
            "F1_delta": (
                stats_yes["F1"]["mean"] - stats_no["F1"]["mean"]
                if stats_no["n_valid"] > 0 and stats_yes["n_valid"] > 0 else None
            ),
            "note": "正值 = 记忆有帮助, 负值 = 记忆有害, 接近0 = 记忆无影响"
        },
    }

    out_path = OUTPUT_DIR / f"arapaho_memory_test_{ts}.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")

    # ================================================================
    # 结论提示
    # ================================================================
    if stats_no["n_valid"] > 0 and stats_yes["n_valid"] > 0:
        f1_delta = stats_yes["F1"]["mean"] - stats_no["F1"]["mean"]
        print(f"\n{'='*75}")
        print(f"核心数字: 记忆效应 ΔF1 = {f1_delta:+.4f}")
        if f1_delta > 0.03:
            print(f"→ 记忆在真实山区LiDAR上有明确正向效应 (+{f1_delta:.4f})")
            print(f"→ 这为论文§5.2中'结论限于合成数据'的限定提供了真实数据增援")
        elif f1_delta > 0.01:
            print(f"→ 记忆有微弱正向效应 (+{f1_delta:.4f})，接近噪声水平")
        elif f1_delta > -0.01:
            print(f"→ 记忆在真实山区LiDAR上无明显效应 (|Δ| < 0.01)")
            print(f"→ 论文可诚实报告：合成数据的+0.170在真实数据上未复现")
        else:
            print(f"→ 记忆在真实山区LiDAR上为负效应 ({f1_delta:.4f})")
            print(f"→ 可能是过拟合证据——合成数据经验在真实噪声条件下失效")
        print(f"{'='*75}")

    print("\nDone!")
    return output


if __name__ == "__main__":
    main()
