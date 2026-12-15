# -*- coding: utf-8 -*-
"""单位反事实快速版：KB 2x2（AK1/Cameron）+ 5 个 ftUS 瓦片的 B0/B1/Agent 参数执行对比。
纯 PDAL/确定性，不跑 LLM。KB 原始推荐取自已确认的 Agent 实际参数（AK1 3.2/0.8/1，Cameron 2.3/0.7/1）；
KB 米制推荐按 KB 规则推算：base steep 1.5 × roughness 1.2 = 1.8，density/z_range 不再触发修正。
"""
import json, os, tempfile
from pathlib import Path
import numpy as np
import laspy
import pdal

ROOT = Path(r".")
RAW = ROOT / "data" / "raw" / "usgs_3dep"
ARCH = Path(r".\experiments\archive")
BASE = ARCH / "USGS-3DEP_B0-B1-Agent_基线对比_20瓦片.json"
base = json.load(open(BASE, encoding='utf-8'))
rowmap = {r['file']: r for r in base}

TILES = [
    'AK_Fairbanks_Arctic_2017_FB17_0001.laz',
    'AK_Fairbanks_Arctic_2017_FB17_0002.laz',
    'CO_CameronPeak_2021_w2945n1475.laz',
    'FL_Miami_2024_313630_0901.laz',
    'NV_LasVegas_Desert_2018_00103.laz',
]

def make_norm(file):
    raw = RAW / file
    out = Path(tempfile.mktemp(suffix='.las', prefix='norm_'))
    las = laspy.read(str(raw))
    new = laspy.LasData(las.header)
    new.x = np.asarray(las.x) * 0.3048
    new.y = np.asarray(las.y) * 0.3048
    new.z = np.asarray(las.z) * 0.3048
    new.classification = np.asarray(las.classification)
    new.write(str(out))
    return str(out)

def f1_for(path, p, cls):
    pipe = pdal.Pipeline(json.dumps({'pipeline': [
        path,
        {'type': 'filters.csf', 'resolution': float(p['resolution']),
         'threshold': float(p['threshold']), 'rigidness': int(p['rigidness'])},
    ]}))
    pipe.execute()
    pred = pipe.arrays[0]['Classification'] == 2
    ground = cls == 2
    valid = cls != 1
    nong = valid & ~ground
    tp = int((pred & ground).sum()); fp = int((pred & nong).sum())
    fn = int((~pred & ground).sum()); tn = int((~pred & nong).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-10)
    return dict(F1=round(f1, 4), P=round(prec, 4), R=round(rec, 4))

# KB params under raw vs meter features (confirmed / inferred from KB rules)
KB = {
    'AK_Fairbanks_Arctic_2017_FB17_0001.laz': {
        'raw':  {'resolution': 3.2, 'threshold': 0.8, 'rigidness': 1},
        'norm': {'resolution': 1.8, 'threshold': 0.5, 'rigidness': 1},
    },
    'CO_CameronPeak_2021_w2945n1475.laz': {
        'raw':  {'resolution': 2.3, 'threshold': 0.7, 'rigidness': 1},
        'norm': {'resolution': 1.8, 'threshold': 0.5, 'rigidness': 1},
    },
}

print('=== KB 2x2 (feature units x execution units) ===', flush=True)
for file in ['AK_Fairbanks_Arctic_2017_FB17_0001.laz', 'CO_CameronPeak_2021_w2945n1475.laz']:
    raw = str(RAW / file); norm = make_norm(file)
    las = laspy.read(raw); cls = np.asarray(las.classification)
    p_raw = KB[file]['raw']; p_norm = KB[file]['norm']
    print('\n###', file, flush=True)
    print('  KB raw params:', p_raw, '| KB norm params:', p_norm, flush=True)
    for label, p, path in [
        ('raw features -> raw data', p_raw, raw),
        ('raw features -> norm data', p_raw, norm),
        ('norm features -> raw data', p_norm, raw),
        ('norm features -> norm data', p_norm, norm),
    ]:
        m = f1_for(path, p, cls)
        print('  %-30s F1=%.4f P=%.4f R=%.4f' % (label, m['F1'], m['P'], m['R']), flush=True)
    row = rowmap[file]
    for name, p in [('B0 default', row['B0']['params']), ('B1 fixed', row['B1']['params']), ('Agent actual', row['Agent']['chosen_params'])]:
        mr = f1_for(raw, p, cls); mn = f1_for(norm, p, cls)
        print('  %-30s raw F1=%.4f | norm F1=%.4f' % (name, mr['F1'], mn['F1']), flush=True)
    os.unlink(norm)

print('\n=== 5 ftUS tiles: B0/B1/Agent-param execution on raw vs normalized ===', flush=True)
for file in TILES:
    raw = str(RAW / file); norm = make_norm(file)
    las = laspy.read(raw); cls = np.asarray(las.classification)
    row = rowmap[file]
    out = []
    for name, p in [('B0', row['B0']['params']), ('B1', row['B1']['params'])]:
        out.append('%s %.4f/%.4f' % (name, f1_for(raw, p, cls)['F1'], f1_for(norm, p, cls)['F1']))
    ag = row.get('Agent', {}).get('chosen_params')
    if ag:
        out.append('Agent %.4f/%.4f' % (f1_for(raw, ag, cls)['F1'], f1_for(norm, ag, cls)['F1']))
    print('  %-46s z_std=%7.1f ft (%.1f m) | %s' % (file, row['z_std'], row['z_std']*0.3048, ' | '.join(out)), flush=True)
    os.unlink(norm)
