# -*- coding: utf-8 -*-
"""B0 物理一致化臂：B0 1.0/0.5/1 在归一化米制数据上执行，vs 原始 ft 数据。
AK1 / Cameron；纯 PDAL，不跑 LLM。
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
base = json.load(open(BASE, encoding='utf-8')); rowmap = {r['file']: r for r in base}
FILES = ['AK_Fairbanks_Arctic_2017_FB17_0001.laz','CO_CameronPeak_2021_w2945n1475.laz']

def make_norm(file):
    raw = RAW / file; out = Path(tempfile.mktemp(suffix='.las', prefix='norm_'))
    las = laspy.read(str(raw)); new = laspy.LasData(las.header)
    new.x = np.asarray(las.x)*0.3048; new.y = np.asarray(las.y)*0.3048; new.z = np.asarray(las.z)*0.3048
    new.classification = np.asarray(las.classification); new.write(str(out)); return str(out)

def f1_for(path, p, cls):
    pipe = pdal.Pipeline(json.dumps({'pipeline': [path, {'type':'filters.csf','resolution':float(p['resolution']),'threshold':float(p['threshold']),'rigidness':int(p['rigidness'])}]}))
    pipe.execute(); pred = pipe.arrays[0]['Classification']==2
    ground=cls==2; valid=cls!=1; nong=valid&~ground
    tp=int((pred&ground).sum()); fp=int((pred&nong).sum()); fn=int((~pred&ground).sum()); tn=int((~pred&nong).sum())
    prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1); f1=2*prec*rec/max(prec+rec,1e-10)
    return round(f1,4)

print('=== B0 physical-consistent arm (1.0/0.5/1 on normalized m data vs raw ft data) ===', flush=True)
for file in FILES:
    raw=str(RAW/file); norm=make_norm(file); las=laspy.read(raw); cls=np.asarray(las.classification)
    b0=rowmap[file]['B0']['params']
    fr=f1_for(raw,b0,cls); fn=f1_for(norm,b0,cls)
    print('  %-46s B0 raw=%.4f | B0 phys(norm)=%.4f | delta=%+.4f' % (file, fr, fn, fn-fr), flush=True)
    os.unlink(norm)
