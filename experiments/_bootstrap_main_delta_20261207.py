# -*- coding: utf-8 -*-
"""Tile-level bootstrap CI for the 19-tile mean ΔF1 (2026-12-07)
Source: USGS-3DEP_B0-B1-Agent_基线对比_20瓦片.json (19 tiles with valid Agent output)
Method: resample the 19 per-tile ΔF1 values with replacement (100,000 reps),
percentile 95% CI. Also reports the t-based CI for comparison.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ARCH = Path(r".\experiments\archive")
SRC = ARCH / "USGS-3DEP_B0-B1-Agent_基线对比_20瓦片.json"
OUT = ARCH / "主均值bootstrap_20261207.json"
SEED = 20261207
B = 100000

base = json.load(open(SRC, encoding="utf-8"))
rows = []
for r in base:
    ag = (r.get("Agent") or {}).get("metrics") or {}
    b0 = (r.get("B0") or {}).get("f1")
    if ag.get("f1") is not None and b0 is not None:
        rows.append({"file": r["file"], "agent_f1": ag["f1"], "b0_f1": b0,
                     "delta": ag["f1"] - b0})

deltas = np.array([x["delta"] for x in rows])
n = len(deltas)
rng = np.random.default_rng(SEED)
boot_means = np.array([rng.choice(deltas, size=n, replace=True).mean() for _ in range(B)])
lo, hi = np.percentile(boot_means, [2.5, 97.5])
tcrit = stats.t.ppf(0.975, n - 1)
se = deltas.std(ddof=1) / np.sqrt(n)
out = {
    "date": "2026-12-07",
    "source": str(SRC),
    "method": "tile-level percentile bootstrap over the 19 per-tile ΔF1 values",
    "n_tiles": n,
    "resamples": B,
    "seed": SEED,
    "mean_delta_f1": float(deltas.mean()),
    "mean_delta_pp": float(deltas.mean() * 100),
    "sd_delta_f1": float(deltas.std(ddof=1)),
    "se_delta_f1": float(se),
    "bootstrap_ci95_pp": [float(lo * 100), float(hi * 100)],
    "t_ci95_pp": [float((deltas.mean() - tcrit * se) * 100),
                  float((deltas.mean() + tcrit * se) * 100)],
    "tiles": rows,
}
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps({k: out[k] for k in (
    "n_tiles", "resamples", "seed", "mean_delta_pp",
    "bootstrap_ci95_pp", "t_ci95_pp")}, ensure_ascii=False, indent=2))
print("written", OUT)
