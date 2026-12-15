"""
D3: Agent 自适应 PDAL 参数选择验证
===================================
模拟 Agent 的决策流水线（地形分析 → 参数推荐 → PDAL执行 → 质量评估 → 自适应调整），
验证 Agent 的自适应参数选择能力。

测试方法：
1. 选取3个地形类型差异显著的 ISPRS 样本
2. 模拟Agent工作流: las_info + terrain_analysis → recommend → PDAL CSF → evaluate
3. 对比三组参数:
   a. Agent自适应参数 (基于地形分析+中间层推荐引擎)
   b. 固定默认参数 (PDAL标准默认: res=1.0, thr=0.5, rig=2)
   c. 已知最优参数 (来自 v2.9 分地形优化报告)
4. 模拟Agent失败重试: 如果首次参数导致地面点=0或过少, 自动调整

用法:
  cd .
  python experiments/d3_agent_adaptive_pdal.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import laspy
import pdal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ============================================================
# 配置
# ============================================================
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "isprs_benchmark"
REFERENCE_DIR = DATA_DIR / "reference"
OUT_DIR = DATA_DIR / "pdal_results"
TMP_DIR = OUT_DIR / "tmp_las"
OUT_DIR_D3 = Path(__file__).resolve().parent.parent / "data" / "processed" / "d3_agent_adaptive"
OUT_DIR_D3.mkdir(parents=True, exist_ok=True)

# 选3个地形差异最大的样本
TEST_SAMPLES = {
    "samp31": {
        "name": "城区标准",
        "terrain": "urban",
        "feature": "普通城区, 中等密度, 地形平坦",
        "n_points": 28862,
        "ground_true_pct": 0.5375,
        # 来自 v2.9 优化报告的最优参数
        "optimal_params": {"resolution": 1.5, "threshold": 0.5, "rigidness": 3},
        "optimal_f1": 0.9780,
    },
    "samp41": {
        "name": "火车站(极度稀疏地面)",
        "terrain": "urban",
        "feature": "火车站+列车, 地面点极度稀疏, 需软布料贴合复杂地形",
        "n_points": 11231,
        "ground_true_pct": 0.1341,
        "optimal_params": {"resolution": 0.8, "threshold": 0.4, "rigidness": 1},
        "optimal_f1": 0.8371,
    },
    "samp51": {
        "name": "陡坡植被(困难场景)",
        "terrain": "rural",
        "feature": "陡坡+茂密植被, 低密度, CSF最难处理的场景类型",
        "n_points": 17845,
        "ground_true_pct": 0.7818,
        "optimal_params": {"resolution": 3.0, "threshold": 1.0, "rigidness": 1},
        "optimal_f1": 0.5373,
    },
}

# 固定默认参数 (PDAL CSF 标准默认值)
FIXED_DEFAULTS = {"resolution": 1.0, "threshold": 0.5, "rigidness": 2}


def load_reference(sample_name):
    data = np.loadtxt(REFERENCE_DIR / f"{sample_name}.txt")
    return data[:, :3], data[:, 3].astype(np.int32)


def compute_metrics(pred_ground, true_ground):
    tp = int((pred_ground & true_ground).sum())
    fp = int((pred_ground & ~true_ground).sum())
    fn = int((~pred_ground & true_ground).sum())
    tn = int((~pred_ground & ~true_ground).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-10)
    return {
        "n_pred_ground": int(pred_ground.sum()),
        "Precision": round(p, 4), "Recall": round(r, 4), "F1": round(f1, 4),
        "Type_I_Error": round(fn / max(tp + fn, 1), 4),
        "Type_II_Error": round(fp / max(fp + tn, 1), 4),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def run_pdal_csf(las_path, resolution, threshold, rigidness):
    out_path = las_path.with_suffix('.d3_test.las')
    (pdal.Reader(str(las_path))
     | pdal.Filter.csf(resolution=resolution, threshold=threshold,
                       rigidness=rigidness, iterations=500)
     | pdal.Writer(str(out_path), forward='all')
    ).execute()
    c = laspy.read(str(out_path))
    return np.asarray(c.classification) == 2


# ============================================================
# Agent 参数推荐引擎 (模拟 Agent 的决策逻辑)
# ============================================================

def agent_analyze_terrain(xyz, sample_info):
    """
    模拟 Agent 调用 las_info + analyze_terrain_advanced 后的分析结果。
    这是 Agent 中间层 recommend_pipeline_params 的内部逻辑。
    """
    z = xyz[:, 2]
    z_range = z.max() - z.min()
    z_std = z.std()

    # 地形类型判断
    if z_std < 1.0:
        terrain_type = "平坦"
    elif z_std < 5.0:
        terrain_type = "缓坡"
    elif z_std < 15.0:
        terrain_type = "起伏"
    else:
        terrain_type = "陡峭"

    # 场景类型判断 (基于点密度和地面比例, Agent可以从las_info获取)
    point_density = len(xyz) / ((xyz[:, 0].max() - xyz[:, 0].min()) * (xyz[:, 1].max() - xyz[:, 1].min()))
    if point_density < 1.0:
        density_type = "极低密度"
    elif point_density < 2.0:
        density_type = "低密度"
    elif point_density < 5.0:
        density_type = "中等密度"
    else:
        density_type = "高密度"

    return {
        "terrain_type": terrain_type,
        "density_type": density_type,
        "z_range": round(z_range, 1),
        "z_std": round(z_std, 1),
        "point_density": round(point_density, 2),
    }


def agent_recommend_params(analysis):
    """
    模拟 Agent 的 recommend_pipeline_params 工具 —— 根据地形分析推荐 PDAL CSF 参数。

    参数推荐规则 (来自论文表3 + ISPRS v2.9 优化经验):
    - 平坦/城区 + 中高密度: fine params (small res, high rigidity)
    - 缓坡: medium params
    - 陡峭/植被: coarse params (large res, low rigidity)
    - 极低密度: 需要更大 resolution
    - 地面稀疏 (火车站类): 需要软布料 (rigidness=1)
    """
    t = analysis["terrain_type"]
    d = analysis["density_type"]
    z_range = analysis["z_range"]

    if t == "平坦":
        if d in ("中等密度", "高密度"):
            params = {"resolution": 0.8, "threshold": 0.3, "rigidness": 3}
            strategy = "平坦+高密度 → 精细网格 + 硬布料 (防误判建筑物为地面)"
        else:
            params = {"resolution": 1.0, "threshold": 0.4, "rigidness": 2}
            strategy = "平坦+低密度 → 适中参数"

    elif t == "缓坡":
        params = {"resolution": 1.5, "threshold": 0.5, "rigidness": 2}
        strategy = "缓坡 → 中等分辨率 + 中等刚性"

    elif t == "起伏":
        if d == "极低密度":
            params = {"resolution": 2.5, "threshold": 0.8, "rigidness": 1}
            strategy = "起伏+极低密度 → 粗网格 + 软布料 (贴合复杂地形)"
        else:
            params = {"resolution": 2.0, "threshold": 0.6, "rigidness": 1}
            strategy = "起伏 → 较粗网格 + 软布料"

    elif t == "陡峭":
        if d == "极低密度":
            params = {"resolution": 3.5, "threshold": 1.0, "rigidness": 1}
            strategy = "陡峭+极低密度 → 很粗网格 + 软布料 (避免断开陡坡地形)"
        else:
            params = {"resolution": 3.0, "threshold": 0.8, "rigidness": 1}
            strategy = "陡峭 → 粗网格 + 软布料"

    else:
        params = {"resolution": 1.5, "threshold": 0.5, "rigidness": 2}
        strategy = "未知地形 → 中庸参数"

    # 高差修正: 高差很大的场景 (如>100m), 适当增大 resolution
    if z_range > 100:
        params["resolution"] = min(params["resolution"] * 1.5, 5.0)
        strategy += " + 高差修正(×1.5 res)"

    return params, strategy


def agent_evaluate_and_adjust(metrics, current_params, analysis):
    """
    模拟 Agent 的质量闭环: 评估地面滤波结果, 必要时调整参数重试。

    Agent 的判断逻辑:
    1. 地面点=0 或 <1% → 参数过严 → 减小 resolution, 降低 rigidness, 增大 threshold
    2. 地面点>95% → 参数过松 → 增大 resolution, 提高 rigidness, 减小 threshold
    3. 地面点比例在合理范围 → 接受
    """
    n_total = metrics["TP"] + metrics["FP"] + metrics["FN"] + metrics["TN"]
    ground_pct = metrics["n_pred_ground"] / n_total * 100

    if ground_pct < 1.0 or metrics["n_pred_ground"] < 10:
        # 过严: 放宽参数
        new_params = {
            "resolution": max(0.5, current_params["resolution"] * 0.6),
            "threshold": min(2.0, current_params["threshold"] * 1.5),
            "rigidness": max(1, current_params["rigidness"] - 2),
        }
        reason = f"地面点过少 ({ground_pct:.2f}%) → 放宽: res↓, thr↑, rig↓"
        return new_params, reason, True

    elif ground_pct > 95.0:
        # 过松: 收紧参数
        new_params = {
            "resolution": min(5.0, current_params["resolution"] * 1.5),
            "threshold": max(0.1, current_params["threshold"] * 0.5),
            "rigidness": min(3, current_params["rigidness"] + 1),
        }
        reason = f"地面点过多 ({ground_pct:.2f}%) → 收紧: res↑, thr↓, rig↑"
        return new_params, reason, True

    return current_params, "地面点比例合理, 接受结果", False


# ============================================================
# 主实验
# ============================================================
print("=" * 80)
print("D3: Agent 自适应 PDAL CSF 参数选择验证")
print("=" * 80)
print(f"测试样本: {len(TEST_SAMPLES)} 个 (城区标准 + 火车站稀疏 + 陡坡植被)")
print(f"对比维度: Agent推荐参数 vs 固定默认 vs 已知最优")
print("=" * 80)

all_results = {}

for sample_id, info in TEST_SAMPLES.items():
    print(f"\n{'='*80}")
    print(f"样本: {sample_id} — {info['name']}")
    print(f"  特征: {info['feature']}")
    print(f"  点数: {info['n_points']:,} | 地面真值占比: {info['ground_true_pct']*100:.1f}%")
    print(f"{'='*80}")

    # 加载数据
    xyz, labels = load_reference(sample_id)
    true_ground = (labels == 0)
    n_total = len(xyz)

    # 确保 LAS 文件存在
    las_path = TMP_DIR / f"{sample_id}.las"
    if not las_path.exists():
        header = laspy.LasHeader(point_format=3, version="1.2")
        header.offsets = xyz.min(axis=0)
        header.scales = np.array([0.001, 0.001, 0.001])
        las = laspy.LasData(header)
        las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        las.write(las_path)

    # --- Step 1: Agent 地形分析 ---
    print(f"\n  [Agent Step 1] 地形分析 (las_info + analyze_terrain_advanced):")
    analysis = agent_analyze_terrain(xyz, info)
    print(f"    地形类型: {analysis['terrain_type']}")
    print(f"    密度类型: {analysis['density_type']}")
    print(f"    高程范围: {analysis['z_range']:.1f}m")
    print(f"    高程标准差: {analysis['z_std']:.1f}m")
    print(f"    点密度: {analysis['point_density']:.2f} pts/m²")

    # --- Step 2: Agent 参数推荐 ---
    print(f"\n  [Agent Step 2] 参数推荐 (recommend_pipeline_params):")
    agent_params, strategy = agent_recommend_params(analysis)
    print(f"    推荐参数: res={agent_params['resolution']}, thr={agent_params['threshold']}, rig={agent_params['rigidness']}")
    print(f"    推荐策略: {strategy}")

    # --- Step 3: PDAL CSF 执行 ---
    print(f"\n  [Agent Step 3] PDAL CSF 执行 (ground_filter_pdal):")
    t0 = time.time()
    agent_ground = run_pdal_csf(las_path, **agent_params)
    agent_t = time.time() - t0
    agent_m1 = compute_metrics(agent_ground, true_ground)
    print(f"    地面点: {agent_m1['n_pred_ground']:,} ({agent_m1['n_pred_ground']/n_total*100:.1f}%)")
    print(f"    F1={agent_m1['F1']:.4f}  P={agent_m1['Precision']:.4f}  R={agent_m1['Recall']:.4f}  t={agent_t:.1f}s")

    # --- Step 4: Agent 质量评估 + 可能的重试 ---
    print(f"\n  [Agent Step 4] 质量评估 (evaluate_ground_filter):")
    adjusted_params, reason, needs_retry = agent_evaluate_and_adjust(agent_m1, agent_params, analysis)
    print(f"    {reason}")

    if needs_retry:
        print(f"\n  [Agent Step 5] 自适应重试:")
        print(f"    调整后参数: res={adjusted_params['resolution']}, thr={adjusted_params['threshold']}, rig={adjusted_params['rigidness']}")
        t0 = time.time()
        agent_ground2 = run_pdal_csf(las_path, **adjusted_params)
        retry_t = time.time() - t0
        agent_m_final = compute_metrics(agent_ground2, true_ground)
        print(f"    地面点: {agent_m_final['n_pred_ground']:,} ({agent_m_final['n_pred_ground']/n_total*100:.1f}%)")
        print(f"    F1={agent_m_final['F1']:.4f}  P={agent_m_final['Precision']:.4f}  R={agent_m_final['Recall']:.4f}  t={retry_t:.1f}s")
        agent_final_params = adjusted_params
        agent_used_retry = True
    else:
        agent_m_final = agent_m1
        agent_final_params = agent_params
        agent_used_retry = False

    # --- 对比1: 固定默认参数 ---
    print(f"\n  [对比] 固定默认参数 (PDAL标准默认):")
    t0 = time.time()
    fixed_ground = run_pdal_csf(las_path, **FIXED_DEFAULTS)
    fixed_t = time.time() - t0
    fixed_m = compute_metrics(fixed_ground, true_ground)
    print(f"    参数: res={FIXED_DEFAULTS['resolution']}, thr={FIXED_DEFAULTS['threshold']}, rig={FIXED_DEFAULTS['rigidness']}")
    print(f"    F1={fixed_m['F1']:.4f}  P={fixed_m['Precision']:.4f}  R={fixed_m['Recall']:.4f}  t={fixed_t:.1f}s")

    # --- 对比2: 已知最优参数 ---
    print(f"\n  [对比] 已知最优参数 (v2.9 分地形优化):")
    opt_params = info["optimal_params"]
    t0 = time.time()
    opt_ground = run_pdal_csf(las_path, **opt_params)
    opt_t = time.time() - t0
    opt_m = compute_metrics(opt_ground, true_ground)
    delta_f1_opt = opt_m['F1'] - agent_m_final['F1']
    print(f"    参数: res={opt_params['resolution']}, thr={opt_params['threshold']}, rig={opt_params['rigidness']}")
    print(f"    F1={opt_m['F1']:.4f}  P={opt_m['Precision']:.4f}  R={opt_m['Recall']:.4f}  t={opt_t:.1f}s")
    print(f"    Agent vs 最优 F1 差距: {delta_f1_opt:+.4f}")

    # --- 汇总 ---
    delta_fixed = agent_m_final['F1'] - fixed_m['F1']
    delta_opt = opt_m['F1'] - fixed_m['F1']

    print(f"\n  {'='*60}")
    print(f"  {sample_id} 汇总对比:")
    print(f"  {'方法':<25} {'参数(res/thr/rig)':<25} {'F1':>8} {'P':>8} {'R':>8}")
    print(f"  {'-'*60}")
    agent_param_str = f"{agent_final_params['resolution']}/{agent_final_params['threshold']}/{agent_final_params['rigidness']}"
    fixed_param_str = f"{FIXED_DEFAULTS['resolution']}/{FIXED_DEFAULTS['threshold']}/{FIXED_DEFAULTS['rigidness']}"
    opt_param_str = f"{opt_params['resolution']}/{opt_params['threshold']}/{opt_params['rigidness']}"
    agent_label = "Agent自适应" + (" (含重试)" if agent_used_retry else "")
    print(f"  {'Agent自适应':<25} {agent_param_str:<25} "
          f"{agent_m_final['F1']:>8.4f} {agent_m_final['Precision']:>8.4f} {agent_m_final['Recall']:>8.4f}"
          f"{' (含重试)' if agent_used_retry else ''}")
    print(f"  {'固定默认':<25} {fixed_param_str:<25} "
          f"{fixed_m['F1']:>8.4f} {fixed_m['Precision']:>8.4f} {fixed_m['Recall']:>8.4f}")
    print(f"  {'已知最优':<25} {opt_param_str:<25} "
          f"{opt_m['F1']:>8.4f} {opt_m['Precision']:>8.4f} {opt_m['Recall']:>8.4f}")
    print(f"  {'-'*60}")
    print(f"  Agent vs 固定默认 F1 提升: {delta_fixed:+.4f} ({(delta_fixed/fixed_m['F1']*100):+.1f}%)" if fixed_m['F1'] > 0 else "")
    print(f"  Agent vs 最优 F1 差距:   {delta_opt:+.4f} ({delta_opt/opt_m['F1']*100:+.1f}%)" if opt_m['F1'] > 0 else "")
    print(f"  最优 vs 固定默认 F1 差距: {delta_opt:+.4f} ({(delta_opt/fixed_m['F1']*100):+.1f}%)" if fixed_m['F1'] > 0 else "")

    all_results[sample_id] = {
        "sample_info": info,
        "terrain_analysis": analysis,
        "agent_params_initial": agent_params,
        "agent_params_final": agent_final_params,
        "agent_strategy": strategy,
        "agent_used_retry": agent_used_retry,
        "agent_metrics": agent_m_final,
        "fixed_metrics": fixed_m,
        "optimal_metrics": opt_m,
        "delta_agent_vs_fixed": round(delta_fixed, 4),
        "delta_agent_vs_optimal": round(delta_opt, 4),
    }


# ============================================================
# 综合汇总
# ============================================================
print(f"\n\n{'='*80}")
print("D3 综合汇总: Agent 自适应 PDAL 参数选择")
print("=" * 80)

print(f"\n{'样本':<12} {'Agent F1':>10} {'固定F1':>10} {'最优F1':>10} "
      f"{'Agent vs 固定':>14} {'Agent vs 最优':>14} {'Agent参数':>28}")
print("-" * 105)

total_agent_f1 = 0
total_fixed_f1 = 0
total_opt_f1 = 0

for sid, r in all_results.items():
    af1 = r['agent_metrics']['F1']
    ff1 = r['fixed_metrics']['F1']
    of1 = r['optimal_metrics']['F1']
    total_agent_f1 += af1
    total_fixed_f1 += ff1
    total_opt_f1 += of1
    delta_f = af1 - ff1
    delta_o = of1 - af1
    ap = r['agent_params_final']
    param_str = f"res{ap['resolution']}/thr{ap['threshold']}/rig{ap['rigidness']}"
    retry_tag = " (重试)" if r['agent_used_retry'] else ""
    print(f"{sid:<12} {af1:>10.4f} {ff1:>10.4f} {of1:>10.4f} "
          f"{delta_f:>+13.4f} {delta_o:>+13.4f} {param_str:<28}{retry_tag}")

avg_agent = total_agent_f1 / len(all_results)
avg_fixed = total_fixed_f1 / len(all_results)
avg_opt = total_opt_f1 / len(all_results)
print("-" * 105)
print(f"{'平均':<12} {avg_agent:>10.4f} {avg_fixed:>10.4f} {avg_opt:>10.4f} "
      f"{avg_agent-avg_fixed:>+13.4f} {avg_opt-avg_agent:>+13.4f}")

print(f"\n关键结论:")
print(f"  Agent 自适应 vs 固定默认: F1平均提升 {avg_agent-avg_fixed:+.4f}")
print(f"  Agent 自适应 vs 已知最优: F1平均差距 {avg_opt-avg_agent:+.4f}")
print(f"  最优 vs 固定默认:        F1平均差距 {avg_opt-avg_fixed:+.4f}")
print(f"  Agent 可恢复最优F1的:    {avg_agent/avg_opt*100:.1f}%")

# 论文表
print(f"\n{'='*80}")
print(f"论文数据表: Agent 自适应 PDAL 参数选择验证")
print(f"{'='*80}")
print(f"""
| 样本 | 地形类型 | Agent推荐参数 | Agent F1 | 固定默认F1 | 最优F1 | Agent vs 固定 | Agent vs 最优 |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|
""")
for sid, r in all_results.items():
    ap = r['agent_params_final']
    retry = "*" if r['agent_used_retry'] else ""
    print(f"| {sid} ({r['sample_info']['name']}) | {r['terrain_analysis']['terrain_type']} | "
          f"res={ap['resolution']}/{ap['threshold']}/{ap['rigidness']}{retry} | "
          f"{r['agent_metrics']['F1']:.4f} | {r['fixed_metrics']['F1']:.4f} | "
          f"{r['optimal_metrics']['F1']:.4f} | "
          f"{r['delta_agent_vs_fixed']:+.4f} | {r['delta_agent_vs_optimal']:+.4f} |")

print(f"""
> * = Agent首次参数不理想, 自动调整后重试。Agent自适应参数基于地形分析+中间层推荐引擎,
> 无需人工干预。固定默认使用PDAL标准默认值(res=1.0/thr=0.5/rig=2)。
> 最优参数来自v2.9分地形差异化优化的全球最优搜索结果。
""")

# 保存报告
report = {
    "task": "D3: Agent adaptive PDAL CSF parameter selection",
    "date": time.strftime("%Y-%m-%d %H:%M"),
    "method": "Simulated Agent pipeline: terrain analysis → parameter recommendation → PDAL execution → quality evaluation → adaptive retry",
    "test_samples": len(TEST_SAMPLES),
    "fixed_defaults": FIXED_DEFAULTS,
    "results": {},
}

for sid, r in all_results.items():
    report["results"][sid] = {
        "sample_info": r['sample_info'],
        "terrain_analysis": r['terrain_analysis'],
        "agent_strategy": r['agent_strategy'],
        "agent_params_initial": r['agent_params_initial'],
        "agent_params_final": r['agent_params_final'],
        "agent_used_retry": r['agent_used_retry'],
        "agent_metrics": r['agent_metrics'],
        "fixed_metrics": r['fixed_metrics'],
        "optimal_metrics": r['optimal_metrics'],
        "delta_agent_vs_fixed": r['delta_agent_vs_fixed'],
        "delta_agent_vs_optimal": r['delta_agent_vs_optimal'],
    }

report["summary"] = {
    "avg_agent_f1": round(avg_agent, 4),
    "avg_fixed_f1": round(avg_fixed, 4),
    "avg_optimal_f1": round(avg_opt, 4),
    "agent_vs_fixed_improvement": round(avg_agent - avg_fixed, 4),
    "agent_vs_optimal_gap": round(avg_opt - avg_agent, 4),
    "agent_recovers_pct_of_optimal": round(avg_agent / avg_opt * 100, 1),
}

report_path = OUT_DIR_D3 / "d3_report.json"
with open(report_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print(f"\n报告已保存: {report_path}")
print("D3 完成。")
