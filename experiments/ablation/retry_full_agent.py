# -*- coding: utf-8 -*-
"""补跑 Full Agent R4-R5（V4-Pro 无记忆，前一轮断网丢失4条）"""
import sys, json, os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.ablation.ablation_runner import (
    run_ablation_agent, extract_params_from_agent_result,
    evaluate_params_with_pdal, PROCESSED_DIR,
)
import agent.agent_core as core

MODEL = "deepseek-v4-pro"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATASETS = [
    ("Alameda", DATA_DIR / "alameda_urban_merged.las"),
    ("Colorado", DATA_DIR / "synthetic_colorado.las"),
]
# 需要补跑 R4 (repeat_id=3) 和 R5 (repeat_id=4)
REPEATS_PER_DS = 2

results = []
for ds_name, las_path in DATASETS:
    for r in range(REPEATS_PER_DS):
        repeat_label = r + 4  # R4, R5
        print(f"\n{'='*60}")
        print(f"Full Agent | {ds_name} | R{repeat_label}/5")
        print(f"{'='*60}")

        result, elapsed, success = run_ablation_agent(
            "Full", ds_name, str(las_path),
            ablated_tools=core.ALL_AGENT_TOOLS,
            enable_memory=False,
            model=MODEL,
        )

        params = extract_params_from_agent_result(result) if success else {"resolution": None, "threshold": None, "rigidness": None}

        # Compute F1 via PDAL subprocess
        f1 = None
        metrics = {}
        if success and params["resolution"] is not None:
            try:
                metrics, _ = evaluate_params_with_pdal(
                    str(las_path), params["resolution"], params["threshold"], params["rigidness"]
                )
                f1 = metrics.get("F1")
            except Exception as e:
                print(f"  WARNING: F1 eval failed: {e}")

        entry = {
            "F1": f1,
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
            "condition": "Full",
            "dataset": ds_name,
            "agent_params": params,
            "agent_elapsed": elapsed,
            "agent_success": success,
            "agent_steps": len(result.get("intermediate_steps", [])) if success else 0,
            "repeat_id": r + 3,  # 0-indexed: R4=3, R5=4
        }
        print(f"  Elapsed: {elapsed:.1f}s  Success: {success}  Params: {params}  F1: {f1}")
        results.append(entry)

# Save to results dir
results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(parents=True, exist_ok=True)
out_path = results_dir / f"retry_full_agent_pro_{Path(__file__).stem}.json"
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump({
        "meta": {"model": MODEL, "memory": False, "condition": "Full", "note": "补跑R4-R5，前一轮断网丢失"},
        "results": results,
    }, f, indent=2, ensure_ascii=False)
print(f"\n{'='*60}")
print(f"Saved: {out_path}")
for r in results:
    print(f"  {r['dataset']:10s} R{r['repeat_id']+1}  F1={r['F1']}  Params={r['agent_params']}")
print("Done!")
