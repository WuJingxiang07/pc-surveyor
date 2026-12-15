# -*- coding: utf-8 -*-
"""独立重跑合成数据 4 组参数网格（12 次 PDAL），与存档 合成数据精度_PDAL_CSF.json 对账。
只跑确定性 PDAL CSF，不涉及 LLM/Agent。
"""
import json
import numpy as np
import laspy
import pdal
from pathlib import Path

ROOT = Path(r".")
ARCH = Path(r".\experiments\archive\合成数据精度_PDAL_CSF.json")
DATASETS = {
    'Chicago_flat_urban': ROOT / 'data' / 'raw' / 'flat_urban_chicago.las',
    'Kansas_farmland': ROOT / 'data' / 'raw' / 'farmland_rural_kansas.las',
    'Colorado_mountain_forest': ROOT / 'data' / 'raw' / 'mountain_forest_colorado.las',
}
GRIDS = {
    'Chicago_flat_urban': [
        (0.5, 0.3, 1, 'CSF-res0.5-thr0.3-rig1'),
        (1.0, 0.5, 1, 'CSF-res1.0-thr0.5-rig1'),
        (1.0, 0.3, 2, 'CSF-res1.0-thr0.3-rig2'),
        (0.5, 0.2, 3, 'CSF-res0.5-thr0.2-rig3'),
    ],
    'Kansas_farmland': [
        (1.0, 0.5, 2, 'CSF-res1.0-thr0.5-rig2'),
        (2.0, 0.5, 1, 'CSF-res2.0-thr0.5-rig1'),
        (1.5, 0.4, 2, 'CSF-res1.5-thr0.4-rig2'),
        (3.0, 0.7, 1, 'CSF-res3.0-thr0.7-rig1'),
    ],
    'Colorado_mountain_forest': [
        (2.0, 0.6, 1, 'CSF-res2.0-thr0.6-rig1'),
        (3.0, 1.0, 1, 'CSF-res3.0-thr1.0-rig1'),
        (2.0, 0.8, 2, 'CSF-res2.0-thr0.8-rig2'),
        (1.5, 0.5, 1, 'CSF-res1.5-thr0.5-rig1'),
    ],
}

arch = json.load(open(ARCH, encoding='utf-8'))
ach = {(r['dataset'], r['config']): r for r in arch}

def run(ds, res, thr, rig):
    raw = DATASETS[ds]
    las = laspy.read(str(raw))
    cls = np.asarray(las.classification)
    gt_ground = cls == 2
    gt_non_ground = cls == 1
    pipe = pdal.Pipeline(json.dumps({'pipeline': [
        str(raw),
        {'type': 'filters.csf', 'resolution': res, 'threshold': thr, 'rigidness': rig},
    ]}))
    pipe.execute()
    pred = pipe.arrays[0]['Classification'] == 2
    tp = int((pred & gt_ground).sum())
    fp = int((pred & gt_non_ground).sum())
    fn = int((~pred & gt_ground).sum())
    tn = int((~pred & gt_non_ground).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-10)
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, Precision=round(p, 4), Recall=round(r, 4), F1=round(f1, 4))

ok = 0
bad = 0
for ds, combos in GRIDS.items():
    for res, thr, rig, label in combos:
        got = run(ds, res, thr, rig)
        exp = ach.get((ds, label))
        if exp is None:
            print('MISSING ARCHIVE', ds, label)
            bad += 1
            continue
        checks = [abs(got[k] - exp[k]) <= 0.0001 for k in ('Precision', 'Recall', 'F1')]
        if all(checks):
            ok += 1
            print('PASS %-28s %-24s F1 %.4f' % (ds, label, got['F1']))
        else:
            bad += 1
            print('FAIL %-28s %-24s new=%s archive=%s' % (
                ds, label,
                {k: got[k] for k in ('Precision', 'Recall', 'F1')},
                {k: exp[k] for k in ('Precision', 'Recall', 'F1')}))
print('\nRESULT: %d PASS / %d FAIL' % (ok, bad))
