# -*- coding: utf-8 -*-
"""单位反事实 2x2（AK1 / Cameron）+ 5 个 ftUS 瓦片的 B0/B1/Agent 执行对比。
全部纯 PDAL/确定性，不跑 LLM。
轴：特征单位（raw ft vs normalized m）× 执行数据单位（raw ft vs normalized m）。
"""
import json, os, tempfile, sys
from pathlib import Path
import numpy as np
import laspy
import pdal

ROOT = Path(r".")
RAW = ROOT / "data" / "raw" / "usgs_3dep"
ARCH = Path(r".\experiments\archive")
BASE = ARCH / "USGS-3DEP_B0-B1-Agent_基线对比_20瓦片.json"
SURV = ARCH / "USGS-3DEP_20瓦片_分类调查.json"
sys.path.insert(0, str(ROOT))
from middleware.advisor import recommend_pipeline_params

base = json.load(open(BASE, encoding='utf-8'))
surv = {r['file']: r for r in json.load(open(SURV, encoding='utf-8'))}
FT_TILES = [
    'AK_Fairbanks_Arctic_2017_FB17_0001.laz',
    'CO_CameronPeak_2021_w2945n1475.laz',
]
SCAN_TILES = [
    'AK_Fairbanks_Arctic_2017_FB17_0001.laz',
    'AK_Fairbanks_Arctic_2017_FB17_0002.laz',
    'CO_CameronPeak_2021_w2945n1475.laz',
    'FL_Miami_2024_313630_0901.laz',
    'NV_LasVegas_Desert_2018_00103.laz',
]

def is_ft(file):
    s = surv.get(file, {}).get('crs', '')
    horiz = s.split('+')[0] if s else ''
    return 'ftUS' in s and ('ftUS' in horiz or 'US survey foot' in s)

def make_norm(file):
    raw = RAW / file
    out = Path(tempfile.mktemp(suffix='.las', prefix='norm_'))
    las = laspy.read(str(raw))
    f = 0.3048
    new = laspy.LasData(las.header)
    new.x = np.asarray(las.x) * f
    new.y = np.asarray(las.y) * f
    new.z = np.asarray(las.z) * f
    new.classification = np.asarray(las.classification)
    new.write(str(out))
    return str(out)

def kb_params(path):
    if hasattr(recommend_pipeline_params, 'invoke'):
        s = recommend_pipeline_params.invoke({'file_path': path, 'task': 'ground_filtering'})
    else:
        s = recommend_pipeline_params(path, 'ground_filtering')
    d = json.loads(s) if isinstance(s, str) else s
    p = d['CSF地面滤波']['推荐值']
    return p, d

def f1_for(path, p):
    pipe = pdal.Pipeline(json.dumps({'pipeline': [
        path,
        {'type': 'filters.csf', 'resolution': float(p['cloth_resolution']),
         'threshold': float(p['class_threshold']), 'rigidness': int(p['rigidness'])},
    ]}))
    pipe.execute()
    pred = pipe.arrays[0]['Classification'] == 2
    las = laspy.read(path)
    cls = np.asarray(las.classification)
    ground = cls == 2
    valid = cls != 1
    nong = valid & ~ground
    tp = int((pred & ground).sum()); fp = int((pred & nong).sum())
    fn = int((~pred & ground).sum()); tn = int((~pred & nong).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-10)
    return dict(F1=round(f1, 4), P=round(prec, 4), R=round(rec, 4),
                TP=tp, FP=fp, FN=fn, TN=tn)

print('=== UNIT COUNTERFACTUAL 2x2 (KB recommendation) ===')
for file in FT_TILES:
    raw = str(RAW / file)
    norm = make_norm(file)
    p_raw, d_raw = kb_params(raw)
    p_norm, d_norm = kb_params(norm)
    print('\n###', file)
    print('  raw features: terrain=%s density=%s z_std=%s' % (
        d_raw.get('地形类型'), d_raw.get('点云密度_pts_m2'),
        d_raw.get('CSF地面滤波', {}).get('选择理由', '')[:100]))
    print('  norm features: terrain=%s density=%s' % (d_norm.get('地形类型'), d_norm.get('点云密度_pts_m2')))
    print('  KB raw  params:', p_raw)
    print('  KB norm params:', p_norm)
    cells = [
        ('raw features -> raw data', p_raw, raw),
        ('raw features -> norm data', p_raw, norm),
        ('norm features -> raw data', p_norm, raw),
        ('norm features -> norm data', p_norm, norm),
    ]
    for label, p, path in cells:
        m = f1_for(path, p)
        print('  %-30s F1=%.4f P=%.4f R=%.4f' % (label, m['F1'], m['P'], m['R']))
    # B0 / B1 / Agent actual params on both data units
    row = [r for r in base if r['file'] == file][0]
    b0 = row['B0']['params']; b1 = row['B1']['params']; ag = row['Agent']['chosen_params']
    for name, p in [('B0 default', b0), ('B1 fixed', b1), ('Agent actual', ag)]:
        mr = f1_for(raw, p); mn = f1_for(norm, p)
        print('  %-30s raw F1=%.4f | norm F1=%.4f' % (name, mr['F1'], mn['F1']))
    os.unlink(norm)

print('\n=== 5 ftUS TILES: execution units check ===')
for file in SCAN_TILES:
    raw = str(RAW / file)
    norm = make_norm(file)
    row = [r for r in base if r['file'] == file][0]
    b0 = row['B0']['params']; b1 = row['B1']['params']; ag = row['Agent']['chosen_params']
    print('\n###', file)
    print('  z_std raw=%s ft -> m=%.1f | B0 raw/norm %.4f/%.4f | B1 raw/norm %.4f/%.4f | Agent-params raw/norm %.4f/%.4f' % (
        row['z_std'], row['z_std'] * 0.3048,
        f1_for(raw, b0)['F1'], f1_for(norm, b0)['F1'],
        f1_for(raw, b1)['F1'], f1_for(norm, b1)['F1'],
        f1_for(raw, ag)['F1'], f1_for(norm, ag)['F1']))
    os.unlink(norm)
