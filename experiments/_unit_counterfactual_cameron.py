# -*- coding: utf-8 -*-
"""Cameron 单位反事实 2x2（纯 PDAL）+ 5 个 ftUS 瓦片单位清单。"""
import json, os, tempfile
from pathlib import Path
import numpy as np
import laspy
import pdal

ROOT = Path(r".")
RAW = ROOT / "data" / "raw" / "usgs_3dep"
ARCH = Path(r".\experiments\archive")
BASE = ARCH / "USGS-3DEP_B0-B1-Agent_基线对比_20瓦片.json"
SURV = ARCH / "USGS-3DEP_20瓦片_分类调查.json"
base = json.load(open(BASE, encoding='utf-8')); rowmap = {r['file']: r for r in base}
surv = {r['file']: r for r in json.load(open(SURV, encoding='utf-8'))}
FILES = ['AK_Fairbanks_Arctic_2017_FB17_0001.laz','AK_Fairbanks_Arctic_2017_FB17_0002.laz',
         'CO_CameronPeak_2021_w2945n1475.laz','FL_Miami_2024_313630_0901.laz','NV_LasVegas_Desert_2018_00103.laz']

def make_norm(file):
    raw = RAW / file; out = Path(tempfile.mktemp(suffix='.las', prefix='norm_'))
    las = laspy.read(str(raw)); new = laspy.LasData(las.header)
    new.x = np.asarray(las.x)*0.3048; new.y = np.asarray(las.y)*0.3048; new.z = np.asarray(las.z)*0.3048
    new.classification = np.asarray(las.classification); new.write(str(out)); return str(out)

def f1_for(path, p, cls):
    pipe = pdal.Pipeline(json.dumps({'pipeline': [path, {'type':'filters.csf','resolution':float(p['resolution']),'threshold':float(p['threshold']),'rigidness':int(p['rigidness'])}]}))
    pipe.execute(); pred = pipe.arrays[0]['Classification']==2
    ground = cls==2; valid = cls!=1; nong = valid & ~ground
    tp=int((pred&ground).sum()); fp=int((pred&nong).sum()); fn=int((~pred&ground).sum()); tn=int((~pred&nong).sum())
    prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1); f1=2*prec*rec/max(prec+rec,1e-10)
    return round(f1,4)

file='CO_CameronPeak_2021_w2945n1475.laz'
raw=str(RAW/file); norm=make_norm(file); las=laspy.read(raw); cls=np.asarray(las.classification)
p_raw={'resolution':2.3,'threshold':0.7,'rigidness':1}
p_norm={'resolution':1.8,'threshold':0.5,'rigidness':1}
print('=== Cameron KB 2x2 ===', flush=True)
print('  KB raw 2.3/0.7/1 | KB norm 1.8/0.5/1', flush=True)
for label,p,path in [('raw features -> raw data',p_raw,raw),('raw features -> norm data',p_raw,norm),
                     ('norm features -> raw data',p_norm,raw),('norm features -> norm data',p_norm,norm)]:
    print('  %-30s F1=%.4f' % (label, f1_for(path,p,cls)), flush=True)
os.unlink(norm)

print('\n=== ftUS tile unit list ===', flush=True)
for f in FILES:
    r=rowmap[f]; s=surv[f]
    print('  %-46s z_std=%7.1f ft (%.1f m) | B0 %s | B1 %s | Agent %s' % (
        f, r['z_std'], r['z_std']*0.3048, r['B0']['params'], r['B1'].get('params'), r.get('Agent',{}).get('chosen_params')), flush=True)
    print('     CRS:', s.get('crs','')[:120], flush=True)
