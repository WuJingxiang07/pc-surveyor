# -*- coding: utf-8 -*-
"""Identify final complete data files, verify values, flag obsolete files."""
import json, os, numpy as np
from pathlib import Path
from collections import defaultdict
from datetime import datetime

RESULTS = Path('./experiments/results')
ABL_RESULTS = Path('./experiments/ablation/results')

KEEP = set()    # files to keep
DELETE = []     # files to delete
SUMMARY = {}    # per-experiment summary

# ============================================================
# 1. USGS 3DEP 20-tile baseline
# ============================================================
print('=' * 60)
print('1. USGS 3DEP 20-TILE BASELINE')
print('=' * 60)
base_dir = RESULTS / 'usgs3dep_baselines'
files = sorted(base_dir.glob('*.json'), key=lambda x: x.stat().st_mtime)
for f in files:
    sz = f.stat().st_size
    mt = datetime.fromtimestamp(f.stat().st_mtime).strftime('%m-%d %H:%M')
    print(f'  {f.name} ({sz}B, {mt})')

# Keep: the one with B0/B1/Agent data for all 20 tiles
final = None
for f in reversed(files):
    with open(f, encoding='utf-8') as fp:
        data = json.load(fp)
    if isinstance(data, list) and len(data) >= 20:
        final = f
        break

if final:
    KEEP.add(str(final))
    print(f'  >>> KEEP: {final.name}')
    with open(final, encoding='utf-8') as fp:
        data = json.load(fp)
    b0s = [r['B0']['f1'] for r in data if 'B0' in r and r['B0'].get('f1')]
    b1s = [r['B1']['f1'] for r in data if 'B1' in r and r['B1'].get('f1')]
    ags = [r['Agent']['metrics']['f1'] for r in data if 'Agent' in r and r['Agent'].get('metrics',{}).get('f1')]
    SUMMARY['20-tile'] = {
        'file': final.name, 'n_tiles': len(data),
        'B0_mean': round(np.mean(b0s), 4), 'B1_mean': round(np.mean(b1s), 4),
        'Agent_mean': round(np.mean(ags), 4),
    }
    print(f'    B0={SUMMARY["20-tile"]["B0_mean"]}, B1={SUMMARY["20-tile"]["B1_mean"]}, Agent={SUMMARY["20-tile"]["Agent_mean"]}')
for f in files:
    if str(f) not in KEEP:
        DELETE.append(str(f))

# ============================================================
# 2. XGBoost baseline
# ============================================================
print()
print('=' * 60)
print('2. XGBOOST BASELINE')
print('=' * 60)
xgb_dir = RESULTS / 'xgboost_baseline'
files = sorted(xgb_dir.glob('*.json'), key=lambda x: x.stat().st_mtime)
for f in files:
    sz = f.stat().st_size
    mt = datetime.fromtimestamp(f.stat().st_mtime).strftime('%m-%d %H:%M')
    print(f'  {f.name} ({sz}B, {mt})')
    KEEP.add(str(f))  # all 4 files are final

with open(xgb_dir / 'xgboost_grid_search_data.json', encoding='utf-8') as f:
    data = json.load(f)
SUMMARY['xgb_phase1'] = {'file': 'xgboost_grid_search_data.json', 'n_runs': data['total_runs']}

with open(xgb_dir / 'xgboost_cv_results.json', encoding='utf-8') as f:
    data = json.load(f)
SUMMARY['xgb_phase2'] = {'file': 'xgboost_cv_results.json',
    'xgb_select_mean': round(data['summary']['mean_xgb'], 4)}

with open(xgb_dir / 'xgboost_direct_param_cv.json', encoding='utf-8') as f:
    data = json.load(f)
SUMMARY['xgb_phase3'] = {'file': 'xgboost_direct_param_cv.json'}

# ============================================================
# 3. B1 Sensitivity
# ============================================================
print()
print('=' * 60)
print('3. B1 SENSITIVITY')
print('=' * 60)
b1s_dir = RESULTS / 'b1_sensitivity'
files = sorted(b1s_dir.glob('*.json'), key=lambda x: x.stat().st_mtime)
for f in files:
    sz = f.stat().st_size
    mt = datetime.fromtimestamp(f.stat().st_mtime).strftime('%m-%d %H:%M')
    print(f'  {f.name} ({sz}B, {mt})')
    KEEP.add(str(f))  # only 1 file

# ============================================================
# 4. Stronger baselines (Alameda B0/B1)
# ============================================================
print()
print('=' * 60)
print('4. STRONGER BASELINES (Alameda)')
print('=' * 60)
sb_dir = RESULTS / 'stronger_baselines'
files = sorted(sb_dir.glob('*.json'), key=lambda x: x.stat().st_mtime)
for f in files:
    sz = f.stat().st_size
    mt = datetime.fromtimestamp(f.stat().st_mtime).strftime('%m-%d %H:%M')
    with open(f, encoding='utf-8') as fp:
        data = json.load(fp)
    n = len(data) if isinstance(data, (list, dict)) else '?'
    print(f'  {f.name} ({sz}B, {mt}) entries={n}')

# Keep the latest one
if files:
    latest = max(files, key=lambda x: x.stat().st_mtime)
    KEEP.add(str(latest))
    print(f'  >>> KEEP: {latest.name}')
    for f in files:
        if str(f) not in KEEP:
            DELETE.append(str(f))

# ============================================================
# 5. Multi-site
# ============================================================
print()
print('=' * 60)
print('5. MULTI-SITE')
print('=' * 60)
ms_dir = RESULTS / 'multi_site'
files = sorted(ms_dir.glob('*.json'), key=lambda x: x.stat().st_mtime)
for f in files:
    sz = f.stat().st_size
    mt = datetime.fromtimestamp(f.stat().st_mtime).strftime('%m-%d %H:%M')
    print(f'  {f.name} ({sz}B, {mt})')

# Keep largest + latest
valid = [(f, f.stat().st_size) for f in files]
valid.sort(key=lambda x: -x[1])
if valid:
    KEEP.add(str(valid[0][0]))
    print(f'  >>> KEEP: {valid[0][0].name}')
    for f in files:
        if str(f) not in KEEP:
            DELETE.append(str(f))

# ============================================================
# 6. Ablation results — find final complete files
# ============================================================
print()
print('=' * 60)
print('6. ABLATION RESULTS')
print('=' * 60)

# Group by model + memory from meta
groups = defaultdict(list)
for f in sorted(ABL_RESULTS.glob('*.json')):
    try:
        with open(f, encoding='utf-8') as fp:
            data = json.load(fp)
    except:
        continue
    meta = data.get('meta', {})
    results = data.get('results', [])
    n = len(results)
    model = meta.get('model', 'unknown')
    mem = meta.get('memory_mode', '?')
    mt = datetime.fromtimestamp(f.stat().st_mtime).strftime('%m-%d %H:%M')
    sz = f.stat().st_size

    # Count Full Agent runs per dataset
    full_al = sum(1 for r in results if isinstance(r, dict) and r.get('condition','')=='Full' and 'alameda' in str(r.get('dataset','')).lower())
    full_co = sum(1 for r in results if isinstance(r, dict) and r.get('condition','')=='Full' and 'colorado' in str(r.get('dataset','')).lower())

    label = f'{model}|mem={mem}'
    groups[label].append((f, n, full_al, full_co, mt, sz))

# For each group, keep the most complete file
for label, entries in sorted(groups.items()):
    # Sort by total n (most complete)
    entries.sort(key=lambda x: -x[1])
    best = entries[0]
    print(f'\n  [{label}]')
    for e in entries:
        flag = ' <<< KEEP' if e == best else ''
        print(f'    {e[0].name}: n={e[1]}, Full(AL={e[2]},CO={e[3]}), {e[4]} ({e[5]}B){flag}')
    KEEP.add(str(best[0]))
    for e in entries[1:]:
        if str(e[0]) not in KEEP:
            DELETE.append(str(e[0]))

# ============================================================
# 7. Top-level result files
# ============================================================
print()
print('=' * 60)
print('7. TOP-LEVEL RESULT FILES')
print('=' * 60)
for f in sorted(RESULTS.glob('*.json')):
    sz = f.stat().st_size
    mt = datetime.fromtimestamp(f.stat().st_mtime).strftime('%m-%d %H:%M')
    print(f'  {f.name} ({sz}B, {mt})')
    KEEP.add(str(f))  # keep all top-level files

# ============================================================
# 8. S1-S6 rerun files
# ============================================================
print()
print('=' * 60)
print('8. S1-S6 RERUN')
print('=' * 60)
for f in sorted(RESULTS.glob('s1s6*.json')):
    sz = f.stat().st_size
    mt = datetime.fromtimestamp(f.stat().st_mtime).strftime('%m-%d %H:%M')
    print(f'  {f.name} ({sz}B, {mt})')
    # Keep the latest one
    KEEP.add(str(f))

# Keep only the latest
s1s6_files = sorted(RESULTS.glob('s1s6*.json'), key=lambda x: x.stat().st_mtime)
if len(s1s6_files) > 1:
    for f in s1s6_files[:-1]:
        KEEP.discard(str(f))
        if str(f) not in [str(x) for x in s1s6_files[-1:]]:
            DELETE.append(str(f))

# ============================================================
# 9. Other result files
# ============================================================
print()
print('=' * 60)
print('9. MISC RESULT FILES')
print('=' * 60)
for f in sorted(RESULTS.glob('*.csv')):
    print(f'  {f.name}')
    KEEP.add(str(f))

# ============================================================
# SUMMARY
# ============================================================
print()
print('=' * 60)
print('CLEANUP SUMMARY')
print('=' * 60)
print(f'\nKEEP ({len(KEEP)} files):')
for f in sorted(KEEP):
    print(f'  [KEEP] {f}')

print(f'\nDELETE ({len(DELETE)} files):')
for f in sorted(DELETE):
    print(f'  [DEL]  {f}')

print(f'\nFinal experiment summary:')
for k, v in SUMMARY.items():
    print(f'  {k}: {v}')
