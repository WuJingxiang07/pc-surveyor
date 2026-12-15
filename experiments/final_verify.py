# -*- coding: utf-8 -*-
"""Final verification: all remaining data files vs paper."""
import json, numpy as np
from pathlib import Path
from collections import defaultdict

R = Path('./experiments/results')
A = Path('./experiments/ablation/results')
errs = []
ok = 0

def ck(label, paper, data, tol=0.005):
    global ok
    if data is None:
        errs.append(f'{label}: paper={paper} data=NONE')
        return
    if abs(paper - data) > tol:
        errs.append(f'{label}: paper={paper:.4f} data={data:.4f}')
    else:
        ok += 1

# =====================================================
# 1. 20-Tile Baseline (Table 19b)
# =====================================================
print('1. 20-Tile Baseline')
with open(R/'usgs3dep_baselines'/'usgs3dep_results.json', encoding='utf-8') as f:
    bl = json.load(f)
b0s, b1s, ags = [], [], []
for r in bl:
    if 'B0' in r and r['B0'].get('f1'): b0s.append(r['B0']['f1'])
    if 'B1' in r and r['B1'].get('f1'): b1s.append(r['B1']['f1'])
    if 'Agent' in r and r['Agent'].get('metrics',{}).get('f1'): ags.append(r['Agent']['metrics']['f1'])
ck('20t B0 mean', 0.9684, np.mean(b0s))
ck('20t B1 mean', 0.9302, np.mean(b1s))
ck('20t Agent mean', 0.9388, np.mean(ags))
print(f'  B0={np.mean(b0s):.4f} B1={np.mean(b1s):.4f} Agent={np.mean(ags):.4f} tiles={len(bl)}')

# 8 tiles used in XGBoost
t8 = {'CO_Plains_2020_13S_FD_0985': 0.9998, 'Houston_B24_15RTP210325': 0.9994,
      'FL_Miami_2024_313630_0901': 0.9876, 'AZ_Phoenix_Desert_2020_w0333n3690': 0.9868,
      'SanFrancisco_B23_04250245': 0.9812, 'Denver_DRCOG_2020_w0441n4425': 0.8294,
      'CO_ArapahoNF_2023_40304450': 0.7322, 'CO_CameronPeak_2021_w2945n1475': 0.9127}
for r in bl:
    fn = r.get('file','')
    for key, exp in t8.items():
        if key in fn:
            b1 = r.get('B1',{}).get('f1',0)
            ck(f'B1 {key[:30]}', exp, b1)

# =====================================================
# 2. XGBoost Phase 1 (Table 19e B0, Oracle)
# =====================================================
print('2. XGBoost Phase 1')
with open(R/'xgboost_baseline'/'xgboost_grid_search_data.json', encoding='utf-8') as f:
    xg = json.load(f)
tiles = defaultdict(list)
for d in xg['data']:
    tiles[d['tile']].append(d['f1'])
ck('XGB P1 runs', 158, xg['total_runs'], 3)

oracle_paper = {'CO_Plains_0985': 1.0000, 'Houston_0325': 0.9999, 'FL_Miami': 0.9998,
               'AZ_Phoenix_3690': 0.9886, 'San_Francisco': 0.9862, 'Denver_w0441': 0.9788,
               'CO_Arapaho_04450B': 0.9999, 'CO_CameronPeak': 0.9883}
for t, exp in oracle_paper.items():
    ck(f'Oracle {t}', exp, max(tiles[t]), 0.002)

# =====================================================
# 3. XGBoost Phase 2 (Table 19e XGB-Select)
# =====================================================
print('3. XGBoost Phase 2')
with open(R/'xgboost_baseline'/'xgboost_cv_results.json', encoding='utf-8') as f:
    cv = json.load(f)
xsel = {'CO_Plains_0985': 0.9999, 'Houston_0325': 0.9843, 'FL_Miami': 0.9997,
        'AZ_Phoenix_3690': 0.9886, 'San_Francisco': 0.9838, 'Denver_w0441': 0.9739,
        'CO_Arapaho_04450B': 0.9998, 'CO_CameronPeak': 0.9883}
for t, exp in xsel.items():
    ck(f'XGB-Sel {t}', exp, cv['per_tile'][t]['xgb_actual_f1'], 0.001)
ck('XGB-Sel mean', 0.9898, cv['summary']['mean_xgb'], 0.001)

# =====================================================
# 4. XGBoost Phase 3 (Table 19e XGB-Direct)
# =====================================================
print('4. XGBoost Phase 3')
with open(R/'xgboost_baseline'/'xgboost_direct_param_cv.json', encoding='utf-8') as f:
    dcv = json.load(f)
xdir = {'CO_Plains_0985': 1.0000, 'Houston_0325': 0.9874, 'FL_Miami': 0.9995,
        'AZ_Phoenix_3690': 0.9833, 'San_Francisco': 0.9862, 'Denver_w0441': 0.9850,
        'CO_Arapaho_04450B': 0.9998, 'CO_CameronPeak': None}
for t, exp in xdir.items():
    r = dcv['per_tile'][t]
    if exp is None:
        if r.get('actual_f1', 1) == 0:
            ok += 1  # Timeout confirmed
        else:
            errs.append(f'XGB-Dir {t}: expected Timeout, got {r.get("actual_f1")}')
    else:
        ck(f'XGB-Dir {t}', exp, r['actual_f1'], 0.001)
# Mean of 7 successful
xd_vals = [dcv['per_tile'][t]['actual_f1'] for t in xdir if xdir[t] is not None]
ck('XGB-Dir mean', 0.9916, np.mean(xd_vals), 0.001)

# =====================================================
# 5. B1 Sensitivity (Table 19d)
# =====================================================
print('5. B1 Sensitivity')
with open(R/'b1_sensitivity'/'b1_sensitivity_results.json', encoding='utf-8') as f:
    b1s = json.load(f)
sens = {
    'CO_Arapaho_04450B': [('B1-original',0.7322),('B1-fine',0.9869),('B1-coarse',0.2336)],
    'Denver_w0441':      [('B1-original',0.8294),('B1-fine',0.9315),('B1-coarse',0.6005)],
    'MD_4County':        [('B1-original',0.9348),('B1-fine',0.9919),('B1-coarse',0.8418)],
    'CO_Arapaho_04450A': [('B1-original',0.8071),('B1-fine',0.9230),('B1-coarse',0.6700)],
    'CO_Plains_0985':    [('B1-original',0.9998),('B1-fine',0.9999),('B1-coarse',0.9991)],
}
for tile, checks in sens.items():
    for var, exp in checks:
        ck(f'B1sens {tile}/{var}', exp, b1s[tile][var]['f1'], 0.002)

# =====================================================
# 6. DS Flash Ablation (Tables 20, 21)
# =====================================================
print('6. DS Flash Ablation')
# No memory = 022301
with open(A/'ablation_results_20260608_022301.json', encoding='utf-8') as f:
    ds_flash_nomem = json.load(f)
# With memory = 033148
with open(A/'ablation_results_20260608_033148.json', encoding='utf-8') as f:
    ds_flash_mem = json.load(f)

def get_f1_stats(data, cond, ds):
    vals = [r['F1'] for r in data['results'] if r.get('condition')==cond and r.get('dataset')==ds]
    return np.mean(vals), np.std(vals) if vals else (0,0)

# Table 21: no memory
t21 = {
    'Full/Alameda': (0.5035,0.046), 'Full/Colorado': (0.5997,0.103),
    '-Error/Alameda': (0.5670,0.049), '-Error/Colorado': (0.5814,0.121),
    '-Param/Alameda': (0.5951,0.034), '-Param/Colorado': (0.5151,0.063),
    '-Adv/Alameda': (0.5344,0.025), '-Adv/Colorado': (0.4540,0.061),
}
cond_map = {'Full': 'Full', '-Error': 'A1_-ErrorMemory', '-Param': 'A2_-ParamRecommend', '-Adv': 'A3_-AdvisorFeedback'}
for key, (exp_m, exp_s) in t21.items():
    cond, ds = key.split('/')
    m, s = get_f1_stats(ds_flash_nomem, cond_map[cond], ds)
    ck(f'DS-Flash-nomem {key}', exp_m, m)
    ck(f'DS-Flash-nomem {key} std', exp_s, s, 0.01)

# Table 20: with memory
t20 = {
    'Full/Alameda': (0.5995,0.014), 'Full/Colorado': (0.6420,0.130),
    '-Error/Alameda': (0.5695,0.019), '-Error/Colorado': (0.5362,0.137),
    '-Param/Alameda': (0.5643,0.050), '-Param/Colorado': (0.5527,0.137),
    '-Adv/Alameda': (0.5157,0.101), '-Adv/Colorado': (0.6236,0.096),
}
for key, (exp_m, exp_s) in t20.items():
    cond, ds = key.split('/')
    m, s = get_f1_stats(ds_flash_mem, cond_map[cond], ds)
    ck(f'DS-Flash-mem {key}', exp_m, m)
    ck(f'DS-Flash-mem {key} std', exp_s, s, 0.01)

# =====================================================
# 7. Qwen Ablation (Tables 22d, 22e)
# =====================================================
print('7. Qwen Ablation')
with open(A/'ablation_results_qwen_plus_complete_20260609_230504.json', encoding='utf-8') as f:
    qp = json.load(f)
with open(A/'ablation_results_20260609_230019.json', encoding='utf-8') as f:
    qm = json.load(f)

t22d = {
    'Full/Alameda': (0.4674,0.080), 'Full/Colorado': (0.4583,0.108),
    '-Adv/Alameda': (0.2802,0.220), '-Adv/Colorado': (0.5156,0.077),
}
for key, (exp_m, exp_s) in t22d.items():
    cond, ds = key.split('/')
    m, s = get_f1_stats(qp, cond_map.get(cond, cond), ds)
    ck(f'Qwen-Plus {key}', exp_m, m)
    ck(f'Qwen-Plus {key} std', exp_s, s, 0.015)

t22e = {
    'Full/Alameda': (0.4963,0.108), 'Full/Colorado': (0.3315,0.052),
    '-Adv/Alameda': (0.4602,0.092), '-Adv/Colorado': (0.3291,0.089),
}
for key, (exp_m, exp_s) in t22e.items():
    cond, ds = key.split('/')
    m, s = get_f1_stats(qm, cond_map.get(cond, cond), ds)
    ck(f'Qwen-Max {key}', exp_m, m)
    ck(f'Qwen-Max {key} std', exp_s, s, 0.015)

# =====================================================
# 8. Alameda B0 (Table 9)
# =====================================================
print('8. Alameda B0')
with open(R/'stronger_baselines'/'baseline_comparison_20260610_092519.json', encoding='utf-8') as f:
    sb = json.load(f)
b0_alameda = sb['B0_default'][0]['F1']
ck('Alameda B0 F1', 0.5651, b0_alameda, 0.001)

# =====================================================
# 9. Cross-vendor matrix (Table 22f)
# =====================================================
print('9. Cross-vendor')
# DS Flash: already verified in #6
# DS Pro: Full Alameda = 0.5476
with open(A/'ablation_results_20260608_233203.json', encoding='utf-8') as f:
    pro = json.load(f)
with open(A/'retry_full_agent_pro_retry_full_agent.json', encoding='utf-8') as f:
    pro_retry = json.load(f)

pro_full_al = [r['F1'] for r in pro['results'] if r.get('condition')=='Full' and r.get('dataset')=='Alameda']
pro_full_al += [r['F1'] for r in pro_retry['results'] if r.get('condition')=='Full' and r.get('dataset')=='Alameda']
al_mean = np.mean([v for v in pro_full_al if v > 0])
ck('DS-Pro Full Alameda', 0.5476, al_mean)

pro_full_co = [r['F1'] for r in pro['results'] if r.get('condition')=='Full' and r.get('dataset')=='Colorado']
pro_full_co += [r['F1'] for r in pro_retry['results'] if r.get('condition')=='Full' and r.get('dataset')=='Colorado']
co_valid = [v for v in pro_full_co if v > 0]
print(f'  DS-Pro Full Colorado: n={len(co_valid)} valid + {len(pro_full_co)-len(co_valid)} failed, mean(valid)={np.mean(co_valid):.4f}')

# =====================================================
# SUMMARY
# =====================================================
print(f'\n{"="*50}')
print(f'RESULTS: {ok} checks passed, {len(errs)} errors')
if errs:
    for e in errs:
        print(f'  *** {e}')
else:
    print('ALL CHECKS PASSED')
