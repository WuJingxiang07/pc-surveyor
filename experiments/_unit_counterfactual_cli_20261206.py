# -*- coding: utf-8 -*-
"""B8: unit-normalization counterfactual for the 4 valid ftUS tiles.

Uses OSGeo4W pdal.exe (CLI) because this machine's Python lacks the pdal module.
Archived B1/Agent parameters are applied to raw vs normalized execution data.
No LLM is invoked. B0 is not rerun (it is ~880 s/tile at 1.0 m and its
counterfactual is already reported in the Table A1 note).

Output: archived results (experiments/archive/)
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import laspy
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

PDAL = r"pdal"
ROOT = Path(r".")
RAW = ROOT / "data" / "raw" / "usgs_3dep"
ARCH = Path(r".\experiments\archive")
BASE = ARCH / "USGS-3DEP_B0-B1-Agent_基线对比_20瓦片.json"
OUT = ARCH / "单位归一化反事实_20261206.json"

TILES = [
    "AK_Fairbanks_Arctic_2017_FB17_0001.laz",
    "AK_Fairbanks_Arctic_2017_FB17_0002.laz",
    "CO_CameronPeak_2021_w2945n1475.laz",
    "FL_Miami_2024_313630_0901.laz",
]

base = {r["file"]: r for r in json.load(open(BASE, encoding="utf-8"))}


def make_norm(file):
    raw = RAW / file
    out = Path(tempfile.mktemp(suffix=".las", prefix="norm_"))
    las = laspy.read(str(raw))
    new = laspy.LasData(las.header)
    new.x = np.asarray(las.x) * 0.3048
    new.y = np.asarray(las.y) * 0.3048
    new.z = np.asarray(las.z) * 0.3048
    new.classification = np.asarray(las.classification)
    new.write(str(out))
    return str(out)


def f1_cli(path, p, cls):
    out = tempfile.mktemp(suffix=".las", prefix="csf_")
    pj = tempfile.mktemp(suffix=".json", prefix="pipe_")
    pipe = {
        "pipeline": [
            path,
            {
                "type": "filters.csf",
                "resolution": float(p["resolution"]),
                "threshold": float(p["threshold"]),
                "rigidness": int(p["rigidness"]),
            },
            {"type": "writers.las", "filename": out},
        ]
    }
    json.dump(pipe, open(pj, "w", encoding="utf-8"))
    t0 = time.time()
    try:
        r = subprocess.run(
            [PDAL, "pipeline", pj],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if r.returncode != 0:
            raise RuntimeError("pdal failed: %s" % (r.stderr or r.stdout)[-500:])
        pred_las = laspy.read(out)
        pred = np.asarray(pred_las.classification) == 2
        ground = cls == 2
        valid = cls != 1
        nong = valid & ~ground
        tp = int((pred & ground).sum())
        fp = int((pred & nong).sum())
        fn = int((~pred & ground).sum())
        tn = int((~pred & nong).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-10)
        return dict(
            F1=round(f1, 4),
            P=round(prec, 4),
            R=round(rec, 4),
            TP=tp,
            FP=fp,
            FN=fn,
            TN=tn,
            seconds=round(time.time() - t0, 1),
        )
    finally:
        for f in (out, pj):
            if os.path.exists(f):
                os.unlink(f)


results = []
for i, file in enumerate(TILES, 1):
    raw = str(RAW / file)
    row = base[file]
    b1 = row["B1"]["params"]
    ag = row["Agent"]["chosen_params"]
    las = laspy.read(raw)
    cls = np.asarray(las.classification)
    norm = make_norm(file)
    print("\n### [%d/%d] %s" % (i, len(TILES), file), flush=True)
    print("  B1 %s | Agent %s" % (b1, ag), flush=True)
    rec = {
        "tile": file,
        "z_std": row.get("z_std"),
        "B0_archive": {"params": row["B0"]["params"], "F1": row["B0"].get("f1")},
        "B1_raw_archive_F1": row["B1"].get("f1"),
        "Agent_raw_archive_F1": row["Agent"].get("metrics", {}).get("f1"),
    }
    try:
        for name, p in (("B1", b1), ("Agent", ag)):
            mr = f1_cli(raw, p, cls)
            mn = f1_cli(norm, p, cls)
            rec[name] = {
                "params": p,
                "raw": mr,
                "norm": mn,
                "delta_norm_minus_raw": round(mn["F1"] - mr["F1"], 4),
            }
            print(
                "  %-5s raw F1=%.4f (%.1fs) | norm F1=%.4f (%.1fs)"
                % (name, mr["F1"], mr["seconds"], mn["F1"], mn["seconds"]),
                flush=True,
            )
    finally:
        if os.path.exists(norm):
            os.unlink(norm)
    results.append(rec)
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  -> saved %d/%d to %s" % (i, len(TILES), OUT.name), flush=True)

print("\nDONE:", OUT, flush=True)
