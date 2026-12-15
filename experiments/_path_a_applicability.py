# -*- coding: utf-8 -*-
"""Path A 第一版：20 瓦片适用域评分与安全指标（确定性分析，不跑 LLM）。
输出：六项安全指标、各风险因子的 Spearman/AUC、组合风险分的排序能力。
"""
import json, statistics, math
from pathlib import Path
import numpy as np
import laspy
from scipy.stats import spearmanr

ARCH = Path(r".\experiments\archive")
RAW = Path(r".\data\raw\usgs_3dep")
BASE = ARCH / "USGS-3DEP_B0-B1-Agent_基线对比_20瓦片.json"
SURV = ARCH / "USGS-3DEP_20瓦片_分类调查.json"

base = json.load(open(BASE, encoding='utf-8'))
surv = {r['file']: r for r in json.load(open(SURV, encoding='utf-8'))}

# terrain group mapping (Table 9)
GROUP = {
    'CO_Plains_2020_13S_FD_0985': 'Flat farmland',
    'CO_Plains_2020_13S_FD_1085': 'Flat farmland',
    'FL_Miami_2024_313630_0901': 'Coastal plain',
    'Houston_B24_15RTP210325': 'Coastal plain',
    'Houston_B24_15RTP210335': 'Coastal plain',
    'AZ_Phoenix_Desert_2020_w0333n3690': 'Desert basin',
    'AZ_Phoenix_Desert_2020_w0333n3695': 'Desert basin',
    'NV_LasVegas_Desert_2018_00103': 'Desert basin',
    'SanFrancisco_B23_04250245': 'Dense urban',
    'Denver_DRCOG_2020_w0440n4425': 'Suburban mixed',
    'Denver_DRCOG_2020_w0441n4425': 'Suburban mixed',
    'MD_4County_2024_17sod300400': 'Suburban mixed',
    'NY_Hudson_2022_w0412n4867': 'Suburban mixed',
    'NY_Hudson_2022_w0414n4870': 'Suburban mixed',
    'HI_Volcano_2019_5QKB25101405': 'Volcanic',
    'AK_Fairbanks_Arctic_2017_FB17_0001': 'Arctic tundra',
    'AK_Fairbanks_Arctic_2017_FB17_0002': 'Arctic tundra',
    'CO_ArapahoNF_2023_40204450': 'Mountain forest',
    'CO_ArapahoNF_2023_40304450': 'Mountain forest',
    'CO_CameronPeak_2021_w2945n1475': 'Mountain forest',
}
# KB explicit coverage: flat/gentle/rolling/steep/urban/default
OUT_COVERAGE = {'Volcanic', 'Arctic tundra'}

def density(file, crs_str):
    p = RAW / file
    if not p.exists():
        return None
    with laspy.open(str(p)) as f:
        h = f.header
        n = h.point_count
        mins = h.mins; maxs = h.maxs
    area = (maxs[0]-mins[0]) * (maxs[1]-mins[1])
    horizontal = crs_str.split('+')[0] if crs_str else ''
    if 'ftUS' in horizontal:
        area = area * (0.3048 ** 2)
    return n / area if area > 0 else None

rows = []
for r in base:
    ag = r.get('Agent', {}).get('metrics') or {}
    if ag.get('f1') is None:
        continue
    f = r['file']
    s = surv.get(f, {})
    b1 = r.get('B1', {})
    group = GROUP.get(f.replace('.laz',''), 'Unknown')
    z_std_raw = r['z_std']
    crs_str = s.get('crs', '')
    ftus = 1 if 'ftUS' in crs_str else 0
    dens = density(f, crs_str)
    rows.append(dict(
        file=f, group=group, out_cov=1 if group in OUT_COVERAGE else 0,
        z_std_raw=z_std_raw, z_std_m=z_std_raw * 0.3048 if ftus else z_std_raw,
        ftus=ftus, building_ratio=float(b1.get('terrain_stats', {}).get('building_ratio', 0) or 0),
        density=dens, n_non_ground=r['gt_non_ground'],
        delta_pp=(ag['f1'] - r['B0']['f1']) * 100,
        delta_b1_pp=(b1.get('f1', np.nan) - r['B0']['f1']) * 100,
    ))

# six safety metrics
d = np.array([x['delta_pp'] for x in rows])
q1, q3 = np.percentile(d, [25, 75])
print('=== SIX SAFETY METRICS (Agent vs B0, 19 valid tiles) ===')
print('mean %.2f pp | median %.2f pp | worst %.2f pp | best %.2f pp' % (d.mean(), np.median(d), d.min(), d.max()))
print('SD %.2f pp | IQR %.2f pp' % (d.std(ddof=0), q3-q1))
for th in [1,2,5,10]:
    print('  tiles with delta <= -%d pp: %d' % (th, int((d <= -th).sum())))
neg = -d[d < 0].sum()
top6 = np.sort(-d[d < 0])[::-1][:6].sum()
print('  total negative degradation %.2f pp; top-6 share %.1f%%' % (neg, 100*top6/neg))

# univariate Spearman / AUC
def auc(y, score):
    pos = [s for s,yy in zip(score,y) if yy==1]
    negs = [s for s,yy in zip(score,y) if yy==0]
    if not pos or not negs: return float('nan')
    return sum(1.0 if p>n else 0.5 if p==n else 0.0 for p in pos for n in negs)/(len(pos)*len(negs))

y5 = [1 if x['delta_pp'] <= -5 else 0 for x in rows]
y2 = [1 if x['delta_pp'] <= -2 else 0 for x in rows]
print('\n=== FEATURE ASSOCIATION WITH DEGRADATION (exploratory, n=19) ===')
for key in ['out_cov','ftus','z_std_raw','z_std_m','building_ratio','density','n_non_ground']:
    vals = [x[key] for x in rows]
    ok = [i for i,v in enumerate(vals) if v is not None and not (isinstance(v,float) and math.isnan(v))]
    rho = spearmanr([vals[i] for i in ok], [rows[i]['delta_pp'] for i in ok]).statistic
    a5 = auc([y5[i] for i in ok], [vals[i] for i in ok])
    a2 = auc([y2[i] for i in ok], [vals[i] for i in ok])
    print('  %-16s rho=%+0.3f  AUC(<=-5pp)=%.3f  AUC(<=-2pp)=%.3f' % (key, rho, a5, a2))

# a priori risk score: count of flags
def risk(x):
    return int(x['out_cov']) + int(x['ftus']) + int(x['z_std_raw'] > 50) + int(x['building_ratio'] > 50) + int(x['density'] is not None and x['density'] < 5) + int(x['n_non_ground'] < 1000)
score = [risk(x) for x in rows]
rho = spearmanr(score, d).statistic
print('\n=== A PRIORI RISK SCORE (0-6) ===')
print('rho=%+0.3f  AUC(<=-5pp)=%.3f  AUC(<=-2pp)=%.3f' % (rho, auc(y5, score), auc(y2, score)))
for x,sc in sorted(zip(rows,score), key=lambda z:-z[1]):
    print('  risk=%d  delta=%+7.2f pp  %-16s z_std_raw=%6.1f ftUS=%d b_ratio=%5.1f dens=%5.2f n_ng=%8d  %s' % (
        sc, x['delta_pp'], x['group'], x['z_std_raw'], x['ftus'], x['building_ratio'],
        x['density'] if x['density'] is not None else -1, x['n_non_ground'], x['file'][:42]))
