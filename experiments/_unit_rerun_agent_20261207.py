# -*- coding: utf-8 -*-
"""R4: Unit-normalized Agent rerun (2026-12-07)
================================================
Causal test missing after B8: re-parameterization on normalized inputs.

For the 4 ftUS tiles with valid Agent output (AK 0001/0002, Cameron Peak,
FL Miami), build a meter-consistent copy:
  - x/y/z values x 0.3048006096012192
  - false easting/northing in WKT scaled by the same factor
  - WKT units -> metre (names (ftUS) -> (m), EPSG authorities stripped)
Then run the archived S3 ground-filtering task once per tile
(cross-run memory off, temperature 0, deepseek-v4-flash), extract the
chosen parameters with the SAME rule as the archived 20-tile run, and
recompute F1 with the same PDAL bridge + GT masks.

Output: archived results (experiments/archive/)
Logs:   pc_agent/data/processed/unit_rerun_agent_20261207/<tag>_output.txt
"""
import sys
import os
import re
import json
import time
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
import laspy
import pyproj
from laspy.vlrs.known import WktCoordinateSystemVlr

PROJECT_ROOT = Path(r".")
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.usgs3dep_baseline_runner import (
    run_pdal_csf_via_bridge,
    compute_gt_masks,
    compute_metrics,
)
from agent.agent_core import create_agent, strip_emoji

ARCH = Path(r".\experiments\archive")
BASE_JSON = ARCH / "USGS-3DEP_B0-B1-Agent_基线对比_20瓦片.json"
B8_JSON = ARCH / "单位归一化反事实_20261206.json"
OUT_JSON = ARCH / "单位归一化Agent重跑_20261207.json"

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "usgs_3dep"
NORM_DIR = PROJECT_ROOT / "data" / "processed" / "unit_norm_20261207"
RUN_DIR = PROJECT_ROOT / "data" / "processed" / "unit_rerun_agent_20261207"
NORM_DIR.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)

FT = 0.3048006096012192

TILES = [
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


def wkt_to_m(wkt: str) -> str:
    w = re.sub(r',AUTHORITY\["EPSG","\d+"\]', '', wkt)
    w = re.sub(r'UNIT\["US survey foot",[0-9.]+\]', 'UNIT["metre",1]', w)
    w = re.sub(
        r'(PARAMETER\["(?:[Ff]alse_[Ee]asting|[Ff]alse_[Nn]orthing)",)([0-9.\-]+)(\])',
        lambda m: m.group(1) + repr(float(m.group(2)) * FT) + m.group(3),
        w,
    )
    return w.replace('(ftUS)', '(m)')


def normalize(fname: str) -> Path:
    out = NORM_DIR / (Path(fname).stem + '_m.las')
    if out.exists():
        return out
    las = laspy.read(str(RAW_DIR / fname))
    wkt = ''
    for v in las.header.vlrs:
        s = getattr(v, 'string', None)
        if s:
            wkt = s
    if not wkt:
        raise RuntimeError(f'no WKT in {fname}')
    crs = pyproj.CRS.from_wkt(wkt_to_m(wkt))
    las.x = np.asarray(las.x) * FT
    las.y = np.asarray(las.y) * FT
    las.z = np.asarray(las.z) * FT
    las.header.offsets = [o * FT for o in las.header.offsets]
    las.header.mins = [float(las.x.min()), float(las.y.min()), float(las.z.min())]
    las.header.maxs = [float(las.x.max()), float(las.y.max()), float(las.z.max())]
    las.header.vlrs = [v for v in las.header.vlrs if not isinstance(v, WktCoordinateSystemVlr)]
    las.header.add_crs(crs)
    las.write(str(out))
    return out


def extract_params(text: str):
    """Same rule as the archived 20-tile run, plus all triplets for the record."""
    first = None
    for line in text.split('\n'):
        if ('resolution' in line.lower() and
                ('0.' in line or '1.' in line or '2.' in line or
                 '3.' in line or '4.' in line or '5.' in line)):
            res = re.search(r'(?:res\w*|resolution)\s*[=:]\s*([\d.]+)', line, re.I)
            thr = re.search(r'(?:thr\w*|threshold)\s*[=:]\s*([\d.]+)', line, re.I)
            rig = re.search(r'(?:rig\w*|rigidness)\s*[=:]\s*(\d+)', line, re.I)
            if res:
                first = {"resolution": float(res.group(1)),
                         "threshold": float(thr.group(1)) if thr else 0.5,
                         "rigidness": int(rig.group(1)) if rig else 1}
                break
    if not first:
        for line in text.split('\n'):
            res = re.search(r'(?:res\w*|resolution)\s*[=:]\s*([\d.]+)', line, re.I)
            if res:
                thr = re.search(r'(?:thr\w*|threshold)\s*[=:]\s*([\d.]+)', line, re.I)
                rig = re.search(r'(?:rig\w*|rigidness)\s*[=:]\s*(\d+)', line, re.I)
                first = {"resolution": float(res.group(1)),
                         "threshold": float(thr.group(1)) if thr else 0.5,
                         "rigidness": int(rig.group(1)) if rig else 1}
                break

    all_sets = []
    for m in re.finditer(
            r'res(?:olution)?\s*[=:：]\s*([\d.]+)\s*[,，/ ]+\s*thr(?:eshold)?\s*[=:：]\s*([\d.]+)'
            r'\s*[,，/ ]+\s*rig(?:idness)?\s*[=:：]\s*(\d+)', text, re.I):
        t = {"resolution": float(m.group(1)), "threshold": float(m.group(2)),
             "rigidness": int(m.group(3))}
        if t not in all_sets:
            all_sets.append(t)
    return first, all_sets


def run_agent(las_path: Path, tag: str):
    executor = create_agent(verbose=False, enable_cross_run_memory=False, temperature=0)
    sc_dir = RUN_DIR / tag
    if sc_dir.exists():
        shutil.rmtree(sc_dir)
    sc_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    error = None
    text = ''
    steps = 0
    try:
        result = executor.invoke({
            "input": f"{TASK}\n\n数据文件路径: {las_path}\n输出目录: {sc_dir}"
        })
        text = strip_emoji(result.get("output", ""))
        steps = len(result.get("intermediate_steps", []))
    except Exception as e:
        error = str(e)[:500]
    elapsed = round(time.time() - t0, 1)
    log = RUN_DIR / f"{tag}_output.txt"
    log.write_text(text, encoding='utf-8')
    first, all_sets = extract_params(text)
    return {
        "success": error is None,
        "error": error,
        "elapsed_s": elapsed,
        "steps": steps,
        "params_first": first,
        "params_all": all_sets,
        "output_log": str(log),
        "output_preview": text[:600],
    }


def main():
    base = json.load(open(BASE_JSON, encoding='utf-8'))
    base_by_file = {r['file']: r for r in base}

    out = {
        "date": "2026-12-07",
        "protocol": ("4 ftUS tiles; input normalized to metres (values + CRS); "
                     "S3 ground-filtering task; 1 run per tile; cross-run memory off; "
                     "temperature 0; params extracted with the archived rule; "
                     "F1 recomputed with the same PDAL bridge and GT masks"),
        "model": "deepseek-v4-flash",
        "normalization": ("x/y/z x 0.3048006096012192; false easting/northing scaled; "
                          "WKT units metre; names (ftUS)->(m); EPSG authorities stripped"),
        "tiles": [],
    }

    for fname in TILES:
        print(f'=== {fname}', flush=True)
        rec = {"file": fname}
        raw = base_by_file.get(fname, {})
        rec["archived_raw"] = {
            "agent_f1": (raw.get('Agent', {}).get('metrics') or {}).get('f1'),
            "agent_params": raw.get('Agent', {}).get('chosen_params'),
            "short_probe_raw_f1": {
                "AK_Fairbanks_Arctic_2017_FB17_0001.laz": 0.7147,
                "AK_Fairbanks_Arctic_2017_FB17_0002.laz": 0.9264,
                "CO_CameronPeak_2021_w2945n1475.laz": 0.8152,
                "FL_Miami_2024_313630_0901.laz": 0.9947,
            }.get(fname),
        }
        try:
            norm = normalize(fname)
            rec["norm_file"] = str(norm)
            tag = norm.stem
            print('  agent...', flush=True)
            run = run_agent(norm, tag)
            rec["agent_run"] = run
            print('  params_first:', run['params_first'], ' all:', run['params_all'], flush=True)
            if not run['params_first']:
                rec["error"] = "no params extracted"
                out["tiles"].append(rec)
                json.dump(out, open(OUT_JSON, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
                continue
            params = run['params_first']
            print('  pdal metric (first params)...', flush=True)
            pred = run_pdal_csf_via_bridge(str(norm), params['resolution'],
                                           params['threshold'], params['rigidness'], tag)
            gt_g, gt_ng = compute_gt_masks(str(norm), tag)
            m = compute_metrics(pred, gt_g, gt_ng)
            rec["norm_metrics_first_params"] = m
            if len(run['params_all']) > 1 and run['params_all'][-1] != params:
                last = run['params_all'][-1]
                print('  pdal metric (last params)...', flush=True)
                pred2 = run_pdal_csf_via_bridge(str(norm), last['resolution'],
                                                last['threshold'], last['rigidness'], tag + '_last')
                m2 = compute_metrics(pred2, gt_g, gt_ng)
                rec["norm_metrics_last_params"] = {"params": last, "metrics": m2}
            base_f1 = rec["archived_raw"]["agent_f1"]
            if base_f1 is not None:
                rec["delta_f1_first"] = round(m['f1'] - base_f1, 4)
                if "norm_metrics_last_params" in rec:
                    rec["delta_f1_last"] = round(rec["norm_metrics_last_params"]["metrics"]['f1'] - base_f1, 4)
            print(f'  raw {base_f1} -> norm {m["f1"]} (delta {rec.get("delta_f1_first")})', flush=True)
        except Exception as e:
            rec["error"] = str(e)[:500]
            print('  ERROR:', e, flush=True)
        out["tiles"].append(rec)
        json.dump(out, open(OUT_JSON, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        print('  saved:', OUT_JSON, flush=True)

    print('DONE', flush=True)


if __name__ == "__main__":
    main()
