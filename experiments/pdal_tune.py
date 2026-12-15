"""PDAL CSF 参数调优 + 精度对比（快速版）"""
import json, time, sys
from pathlib import Path
import numpy as np
import laspy, pdal
from scipy.spatial import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW = DATA_DIR / "raw" / "alameda_urban_merged.las"
OUT = DATA_DIR / "processed" / "pdal_comparison"
OUT.mkdir(parents=True, exist_ok=True)

# 加载标签
raw_las = laspy.read(str(RAW))
n_total = len(raw_las.xyz)
usgs_gnd = np.asarray(raw_las.classification) == 2
print(f"总点: {n_total:,}  USGS地面: {usgs_gnd.sum():,}")

def run_pdal(cr, ct, ri):
    outfile = OUT / f"pdal_r{cr}_t{ct}_r{ri}.las"
    t0 = time.time()
    (pdal.Reader(str(RAW))
     | pdal.Filter.csf(resolution=cr, threshold=ct, rigidness=ri, iterations=500)
     | pdal.Writer(str(outfile), forward='all')
     ).execute()
    t = time.time() - t0
    lg = laspy.read(str(outfile))
    pg = np.asarray(lg.classification) == 2
    tp = int((pg & usgs_gnd).sum())
    fp = int((pg & ~usgs_gnd).sum())
    fn = int((~pg & usgs_gnd).sum())
    prec = tp / max(tp+fp, 1)
    rec = tp / max(tp+fn, 1)
    f1 = 2*prec*rec/max(prec+rec, 1e-10)
    return {"n": int(pg.sum()), "P": round(prec,4), "R": round(rec,4), "F1": round(f1,4), "t": round(t,1)}

# 参数扫描
combos = [
    ("平坦城区", 0.5, 0.2, 3),
    ("平坦-中等", 0.5, 0.3, 2),
    ("准平坦", 1.0, 0.3, 3),
    ("微起伏", 1.0, 0.5, 2),
    ("缓坡丘陵", 2.0, 0.5, 2),
    ("缓坡-软", 2.0, 0.8, 1),
    ("中等地形", 3.0, 0.5, 2),
    ("山区宽松", 4.0, 1.0, 1),
    ("陡峭山地", 5.0, 1.0, 1),
]

print(f"\n{'参数组':<14} {'res':>5} {'thr':>5} {'rig':>3} {'地面点':>10} {'P':>7} {'R':>7} {'F1':>7} {'t(s)':>6}")
print("-" * 72)
best = None
for label, cr, ct, ri in combos:
    r = run_pdal(cr, ct, ri)
    if best is None or r['F1'] > best['F1']:
        best = {**r, 'label': label, 'res': cr, 'thr': ct, 'rig': ri}
    print(f"{label:<14} {cr:>5.1f} {ct:>5.1f} {ri:>3} {r['n']:>10,} {r['P']:>7.4f} {r['R']:>7.4f} {r['F1']:>7.4f} {r['t']:>5.1f}s")

# 自研CSF对比
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.pointcloud_tools import ground_filter as gf
self_gnd = OUT / "self_best.las"
self_ng = OUT / "self_ng.las"
t0 = time.time()
gf.func(str(RAW), str(self_gnd), str(self_ng), cloth_resolution=2.0, class_threshold=0.5, rigidness=2)
t_self = time.time() - t0
self_xyz = laspy.read(str(self_gnd)).xyz
tree = KDTree(raw_las.xyz[:, :2])
_, idx = tree.query(self_xyz[:, :2], k=1)
sp = np.zeros(n_total, dtype=bool); sp[idx] = True
tp_s = int((sp & usgs_gnd).sum()); fp_s = int((sp & ~usgs_gnd).sum()); fn_s = int((~sp & usgs_gnd).sum())
ps = tp_s/max(tp_s+fp_s,1); rs = tp_s/max(tp_s+fn_s,1); f1s = 2*ps*rs/max(ps+rs,1e-10)

print(f"\n{'='*50}")
print(f"最优 PDAL:  {best['label']} (res={best['res']}, thr={best['thr']}, rig={best['rig']})")
print(f"自研CSF:    res=2.0, thr=0.5, rig=2")
print(f"PDAL F1: {best['F1']:.4f}  | 自研 F1: {f1s:.4f}  |  提升: {best['F1']-f1s:+.4f} ({(best['F1']-f1s)/max(f1s,1e-10)*100:+.1f}%)")
print(f"PDAL  P: {best['P']:.4f}  | 自研  P: {ps:.4f}")
print(f"PDAL  R: {best['R']:.4f}  | 自研  R: {rs:.4f}")
print(f"PDAL  t: {best['t']:.1f}s   | 自研  t: {t_self:.1f}s")
