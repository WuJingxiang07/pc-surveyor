# -*- coding: utf-8 -*-
"""补跑 Qwen-Plus 缺失的 2 次调用：Full|Colorado|R3 和 A2_-ParamRecommend|Alameda|R0"""
import sys, json, os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.ablation.ablation_runner import (
    run_ablation_agent, extract_params_from_agent_result,
    evaluate_params_with_pdal, PROCESSED_DIR, ALL_AGENT_TOOLS,
    REMOVED_TOOLS, build_ablated_tools,
)
import agent.agent_core as core

MODEL = "qwen-plus"
DATA_DIR = PROJECT_ROOT / "data" / "raw"

# 需要补跑的条目: (condition, dataset, repeat_id)
MISSING = [
    ("Full", "Colorado", 2, str(DATA_DIR / "mountain_forest_colorado.las")),
    ("A2_-ParamRecommend", "Alameda", 0, str(DATA_DIR / "alameda_urban_merged.las")),
]

results = []
for cond, ds, rid, las_path in MISSING:
    print(f"\n{'='*60}")
    print(f"补跑: {cond} | {ds} | R{rid} (repeat_id={rid})")
    print(f"{'='*60}")

    if cond == "Full":
        tools = list(ALL_AGENT_TOOLS)
    else:
        tools = build_ablated_tools(REMOVED_TOOLS[cond]["remove"])

    result, elapsed, success = run_ablation_agent(
        cond, ds, las_path, tools,
        enable_memory=False,
        model=MODEL,
    )

    params = extract_params_from_agent_result(result) if success else {"resolution": None, "threshold": None, "rigidness": None}
    print(f"  Elapsed: {elapsed:.1f}s  Success: {success}  Params: {params}")

    metrics = {}
    if success and params["resolution"] is not None:
        try:
            metrics, mask_path = evaluate_params_with_pdal(
                las_path, params["resolution"], params["threshold"], params["rigidness"]
            )
            print(f"  F1={metrics['F1']:.4f}  Prec={metrics['Precision']:.4f}  Rec={metrics['Recall']:.4f}")
            try: os.remove(mask_path)
            except: pass
        except Exception as e:
            print(f"  ERROR evaluating: {e}")
    else:
        print(f"  WARNING: Could not extract params")

    entry = {
        "F1": metrics.get("F1"),
        "Precision": metrics.get("Precision"),
        "Recall": metrics.get("Recall"),
        "Type_I": metrics.get("Type_I"),
        "Type_II": metrics.get("Type_II"),
        "TP": metrics.get("TP"),
        "FP": metrics.get("FP"),
        "FN": metrics.get("FN"),
        "TN": metrics.get("TN"),
        "pred_ground": metrics.get("pred_ground"),
        "gt_ground": metrics.get("gt_ground"),
        "condition": cond,
        "dataset": ds,
        "agent_params": params,
        "agent_elapsed": round(elapsed, 1),
        "agent_success": success,
        "agent_steps": len(result.get("intermediate_steps", [])) if success else 0,
        "repeat_id": rid,
    }
    results.append(entry)

# Merge with existing Qwen-Plus results
existing_path = Path(__file__).resolve().parent / "results" / "ablation_results_20260609_185255.json"
with open(existing_path, 'r', encoding='utf-8') as f:
    existing = json.load(f)

# Add new results
existing["results"].extend(results)
n_total = len(existing["results"])
print(f"\nMerged: {n_total} total results (was {n_total - len(results)}, added {len(results)})")

# Save merged file
from datetime import datetime
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
out_path = Path(__file__).resolve().parent / "results" / f"ablation_results_qwen_plus_complete_{ts}.json"
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(existing, f, ensure_ascii=False, indent=2)
print(f"Saved: {out_path}")

# Print summary
for r in results:
    print(f"  {r['condition']:30s} {r['dataset']:10s} R{r['repeat_id']}  F1={r['F1']}")
print("Done!")
