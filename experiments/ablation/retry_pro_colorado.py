# -*- coding: utf-8 -*-
"""补跑 DS Pro Full Agent Colorado R4-R5（n=3→n=5）"""
import sys, json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.ablation.ablation_runner import (
    run_ablation_agent, extract_params_from_agent_result,
    evaluate_params_with_pdal,
)
import agent.agent_core as core

MODEL = "deepseek-v4-pro"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
LAS_PATH = DATA_DIR / "synthetic_colorado.las"
N_RUNS = 2

results = []
for r in range(N_RUNS):
    print(f"\n{'='*60}")
    print(f"DS Pro Full Agent | Colorado | Retry {r+1}/{N_RUNS}")
    print(f"{'='*60}")

    result, elapsed, success = run_ablation_agent(
        "Full", "Colorado", str(LAS_PATH),
        ablated_tools=core.ALL_AGENT_TOOLS,
        enable_memory=False,
        model=MODEL,
    )

    params = extract_params_from_agent_result(result) if success else {"resolution": None, "threshold": None, "rigidness": None}
    print(f"  Agent params: {params}")

    f1 = None
    metrics = {}
    if success and params["resolution"] is not None:
        try:
            metrics, _ = evaluate_params_with_pdal(
                str(LAS_PATH), params["resolution"], params["threshold"], params["rigidness"]
            )
            f1 = metrics.get("F1")
            print(f"  PDAL F1: {f1:.4f}" if f1 else f"  PDAL FAILED")
        except Exception as e:
            print(f"  WARNING: F1 eval failed: {e}")
    else:
        print(f"  SKIP PDAL: success={success}, params={params}")

    entry = {
        "F1": f1,
        "Precision": metrics.get("Precision"),
        "Recall": metrics.get("Recall"),
        "Type_I": metrics.get("Type_I"),
        "Type_II": metrics.get("Type_II"),
        "condition": "Full",
        "dataset": "Colorado",
        "agent_params": params,
        "agent_elapsed": elapsed,
        "agent_success": success,
    }
    results.append(entry)

# Save
out_path = Path(__file__).resolve().parent / "results" / f"retry_pro_colorado_{Path(__file__).stem}.json"
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump({
        "meta": {"model": MODEL, "memory": False, "condition": "Full", "note": "补跑Colorado R4-R5"},
        "results": results,
    }, f, indent=2, ensure_ascii=False)

print(f"\n{'='*60}")
print(f"Saved: {out_path}")
for r in results:
    print(f"  Colorado  F1={r['F1']}  Params={r['agent_params']}")
print("Done!")
