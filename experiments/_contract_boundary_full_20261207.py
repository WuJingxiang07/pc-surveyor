# -*- coding: utf-8 -*-
"""Contract-boundary completion experiment (2026-12-07)
Arms:
  Arm 1 native  : 4 metric tiles, n=5, same S3 protocol
  Arm 1 reverse : the same 4 tiles converted to ftUS, n=5
  Arm 2 raw     : 4 valid ftUS tiles, raw units, n=5
  Arm 2 norm    : the same 4 tiles normalized to meters, n=5

Protocol matches the archived 20-tile run: one S3 task per run,
cross-run memory off, temperature 0, deepseek-v4-flash; chosen parameters
extracted with the same rule as usgs3dep_baseline_runner.py and re-applied
via the PDAL bridge for F1.

Note: compute_stats in tools/pointcloud_tools.py accepts file_path as an
alias for input_file (backward-compatible interface fix).  No other changes.

Output: archived results (experiments/archive/)
Logs:   pc_agent/data/processed/contract_boundary_20261207/agent/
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
from experiments.usgs3dep_baseline_runner import (
    run_pdal_csf_via_bridge, compute_gt_masks, compute_metrics,
)

ARCH = Path(r".\experiments\archive")
OUT = ARCH / "契约边界_补充实验_20261207.json"
RUN_DIR = ROOT / "data" / "processed" / "contract_boundary_20261207" / "agent"
RUN_DIR.mkdir(parents=True, exist_ok=True)

RAW = ROOT / "data" / "raw" / "usgs_3dep"
REV = ROOT / "data" / "processed" / "contract_boundary_20261207"
NORM = ROOT / "data" / "processed" / "unit_norm_20261207"

METRIC_TILES = [
    "CO_ArapahoNF_2023_40204450.laz",
    "Houston_B24_15RTP210325.laz",
    "AZ_Phoenix_Desert_2020_w0333n3690.laz",
    "Denver_DRCOG_2020_w0440n4425.laz",
]
FTUS_TILES = [
    "AK_Fairbanks_Arctic_2017_FB17_0001.laz",
    "AK_Fairbanks_Arctic_2017_FB17_0002.laz",
    "CO_CameronPeak_2021_w2945n1475.laz",
    "FL_Miami_2024_313630_0901.laz",
]

TASK = (
    "对这份LAS点云做地面滤波：先用las_info分析点云特性（密度、高程范围、地形特征），"
    "然后用analyze_terrain_advanced做多尺度地形分析，根据分析结果选择合适的PDAL CSF参数"
    "（通过ground_filter_pdal工具，参数包括resolution、threshold、rigidness）。"
    "滤波后用evaluate_ground_filter评估结果质量。如果地面点比例不合理则调整参数重试"
    "（最多3次）。完成后用compute_stats生成统计报告。"
)

REPS = 5


def extract_first(text):
    """Same extraction rule as usgs3dep_baseline_runner.run_agent_s3."""
    for line in text.split('\n'):
        if ('resolution' in line.lower() and
                ('0.' in line or '1.' in line or '2.' in line or
                 '3.' in line or '4.' in line or '5.' in line)):
            res = re.search(r'(?:res\w*|resolution)\s*[=:]\s*([\d.]+)', line, re.I)
            thr = re.search(r'(?:thr\w*|threshold)\s*[=:]\s*([\d.]+)', line, re.I)
            rig = re.search(r'(?:rig\w*|rigidness)\s*[=:]\s*(\d+)', line, re.I)
            if res:
                return {"resolution": float(res.group(1)),
                        "threshold": float(thr.group(1)) if thr else 0.5,
                        "rigidness": int(rig.group(1)) if rig else 1}
    for line in text.split('\n'):
        res = re.search(r'(?:res\w*|resolution)\s*[=:]\s*([\d.]+)', line, re.I)
        if res:
            thr = re.search(r'(?:thr\w*|threshold)\s*[=:]\s*([\d.]+)', line, re.I)
            rig = re.search(r'(?:rig\w*|rigidness)\s*[=:]\s*(\d+)', line, re.I)
            return {"resolution": float(res.group(1)),
                    "threshold": float(thr.group(1)) if thr else 0.5,
                    "rigidness": int(rig.group(1)) if rig else 1}
    return None


def run_agent(las_path: Path, tag: str):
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
        result = executor.invoke({"input": f"{TASK}\n\n数据文件路径: {las_path}\n输出目录: {sc_dir}"})
        text = strip_emoji(result.get("output", ""))
        steps = len(result.get("intermediate_steps", []))
    except Exception as e:
        err = str(e)[:500]
    elapsed = round(time.time() - t0, 1)
    log = RUN_DIR / f"{tag}_output.txt"
    log.write_text(text, encoding="utf-8")
    return {
        "success": err is None,
        "error": err,
        "elapsed_s": elapsed,
        "steps": steps,
        "chosen_params": extract_first(text),
        "output_log": str(log),
        "output_preview": text[:800],
    }


def jobs():
    J = []
    for f in METRIC_TILES:
        stem = Path(f).stem
        nat = RAW / f
        rev = REV / (stem + "_ftus.las")
        for r in range(1, REPS + 1):
            J.append({"arm": "arm1_native", "tile": f, "path": nat, "rep": r,
                      "key": f"a1n_{stem}_r{r}"})
            J.append({"arm": "arm1_reverse", "tile": f, "path": rev, "rep": r,
                      "key": f"a1r_{stem}_r{r}"})
    for f in FTUS_TILES:
        stem = Path(f).stem
        raw = RAW / f
        norm = NORM / (stem + "_m.las")
        for r in range(1, REPS + 1):
            J.append({"arm": "arm2_raw", "tile": f, "path": raw, "rep": r,
                      "key": f"a2raw_{stem}_r{r}"})
            J.append({"arm": "arm2_norm", "tile": f, "path": norm, "rep": r,
                      "key": f"a2norm_{stem}_r{r}"})
    return J


def main():
    out = {"date": "2026-12-07", "protocol": "S3 task, 1 run/attempt, 5 reps",
           "model": "deepseek-v4-flash", "temperature": 0,
           "cross_run_memory": False,
           "note": "compute_stats accepts file_path alias; no other code changes",
           "runs": {}}
    if OUT.exists():
        out = json.load(open(OUT, encoding="utf-8"))
    all_jobs = jobs()
    print("total jobs:", len(all_jobs), "done:", len(out["runs"]), flush=True)
    for j in all_jobs:
        key = j["key"]
        if key in out["runs"]:
            continue
        print("RUN", key, flush=True)
        rec = dict(j)
        rec["path"] = str(j["path"])
        try:
            ar = run_agent(Path(j["path"]), key)
            rec.update({"agent": ar})
            cp = ar["chosen_params"]
            if cp:
                pred = run_pdal_csf_via_bridge(
                    str(j["path"]), cp["resolution"], cp["threshold"],
                    cp["rigidness"], key + "_metric")
                gt_tag = "gt_" + Path(j["tile"]).stem + "_" + j["arm"]
                gt_g, gt_ng = compute_gt_masks(str(j["path"]), gt_tag)
                rec["metrics"] = compute_metrics(pred, gt_g, gt_ng)
            else:
                rec["metrics"] = None
        except Exception as e:
            rec["exception"] = str(e)[:500]
        out["runs"][key] = rec
        json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("  success:", rec.get("agent", {}).get("success"),
              "params:", rec.get("agent", {}).get("chosen_params"),
              "f1:", (rec.get("metrics") or {}).get("f1"), flush=True)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
