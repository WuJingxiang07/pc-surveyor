# -*- coding: utf-8 -*-
"""Arm 0: B0 (PDAL default) on the meter-consistent copies of the 4 valid ftUS tiles.
Deterministic; no LLM. Output: archived results (experiments/archive/)
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.usgs3dep_baseline_runner import (
    run_pdal_csf_via_bridge, compute_gt_masks, compute_metrics,
)

NORM = Path(r".\data\processed\unit_norm_20261207")
OUT = Path(r".\experiments\archive\契约边界_Arm0_米制B0_20261207.json")

TILES = [
    "AK_Fairbanks_Arctic_2017_FB17_0001_m.las",
    "AK_Fairbanks_Arctic_2017_FB17_0002_m.las",
    "CO_CameronPeak_2021_w2945n1475_m.las",
    "FL_Miami_2024_313630_0901_m.las",
]

res = {}
if OUT.exists():
    res = json.load(open(OUT, encoding="utf-8"))

for f in TILES:
    if f in res:
        print("skip", f, res[f].get("f1"), flush=True)
        continue
    p = NORM / f
    tag = "b0metric_" + Path(f).stem
    print("running B0 metric on", f, flush=True)
    pred = run_pdal_csf_via_bridge(str(p), 1.0, 0.5, 1, tag)
    gt_g, gt_ng = compute_gt_masks(str(p), tag)
    m = compute_metrics(pred, gt_g, gt_ng)
    res[f] = m
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(" ", m["f1"], flush=True)

print("DONE", OUT, flush=True)
