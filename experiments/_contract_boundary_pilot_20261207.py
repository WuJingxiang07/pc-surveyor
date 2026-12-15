# -*- coding: utf-8 -*-
"""Pilot for the contract-boundary completion experiment (2026-12-07).
Runs the S3 task once on:
  - CO Arapaho 04450A converted to ftUS (reverse counterfactual)
  - the original metric CO Arapaho 04450A (native control)
Saves full agent outputs; prints candidate parameter triplets/final filenames.
"""
import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r".")
sys.path.insert(0, str(ROOT))

from agent.agent_core import create_agent, strip_emoji
RUN_DIR = ROOT / "data" / "processed" / "contract_boundary_20261207" / "agent"
RUN_DIR.mkdir(parents=True, exist_ok=True)

TASK = (
    "对这份LAS点云做地面滤波：先用las_info分析点云特性（密度、高程范围、地形特征），"
    "然后用analyze_terrain_advanced做多尺度地形分析，根据分析结果选择合适的PDAL CSF参数"
    "（通过ground_filter_pdal工具，参数包括resolution、threshold、rigidness）。"
    "滤波后用evaluate_ground_filter评估结果质量。如果地面点比例不合理则调整参数重试"
    "（最多3次）。完成后用compute_stats生成统计报告。"
)

JOBS = [
    ("arapaho_ftus_reverse", ROOT / "data" / "processed" / "contract_boundary_20261207" / "CO_ArapahoNF_2023_40204450_ftus.las"),
    ("arapaho_metric_native", ROOT / "data" / "raw" / "usgs_3dep" / "CO_ArapahoNF_2023_40204450.laz"),
]

def run_one(tag, path):
    executor = create_agent(verbose=False, enable_cross_run_memory=False, temperature=0)
    sc_dir = RUN_DIR / tag
    if sc_dir.exists():
        shutil.rmtree(sc_dir)
    sc_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    err = None
    text = ""
    steps = 0
    try:
        result = executor.invoke({"input": f"{TASK}\n\n数据文件路径: {path}\n输出目录: {sc_dir}"})
        text = strip_emoji(result.get("output", ""))
        steps = len(result.get("intermediate_steps", []))
    except Exception as e:
        err = str(e)[:500]
    elapsed = round(time.time() - t0, 1)
    log = RUN_DIR / f"{tag}_output.txt"
    log.write_text(text, encoding="utf-8")
    trips = re.findall(
        r'res(?:olution)?\s*[=:：]\s*([\d.]+)[^\n]{0,120}?thr(?:eshold)?\s*[=:：]\s*([\d.]+)[^\n]{0,120}?rig(?:idness)?\s*[=:：]\s*(\d+)',
        text, re.I)
    files = re.findall(r'ground_pdal_r([\d.]+)_t([\d.]+)_rig(\d+)\.las', text)
    return {
        "tag": tag, "path": str(path), "success": err is None, "error": err,
        "elapsed_s": elapsed, "steps": steps, "triplets": trips, "ground_files": files,
        "output_log": str(log), "tail": text[-1600:],
    }

out = []
for tag, path in JOBS:
    print("RUN", tag, path, flush=True)
    r = run_one(tag, path)
    out.append(r)
    print(json.dumps({k: v for k, v in r.items() if k != "tail"}, ensure_ascii=False), flush=True)
    print("---- tail ----", flush=True)
    print(r["tail"], flush=True)
    print("==============", flush=True)

json.dump(out, open(RUN_DIR / "pilot_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("DONE", flush=True)
