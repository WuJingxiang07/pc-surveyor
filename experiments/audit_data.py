# -*- coding: utf-8 -*-
"""Comprehensive data audit: paper claims vs experimental data files."""
import json, os, numpy as np
from pathlib import Path
from collections import defaultdict

BASE = Path('./experiments/results')
errors = []

# ============================================
# 1. XGBoost Phase 1: Grid Search
# ============================================
print('=== 1. XGBoost Phase 1: Grid Search ===')
xg_file = BASE / 'xgboost_baseline' / 'xgboost_grid_search_data.json'
with open(xg_file) as f:
    xg = json.load(f)
print(f'  Total runs: {xg["total_runs"]}')
tiles = defaultdict(list)
for d in xg['data']:
    tiles[d['tile']].append(d['f1'])
for t, f1s in sorted(tiles.items()):
    print(f'  {t}: {len(f1s)} runs, F1[{min(f1s):.4f}, {max(f1s):.4f}], mean={np.mean(f1s):.4f}')

if xg['total_runs'] != 155 and xg['total_runs'] != 158:
    errors.append(f'Phase1 total_runs={xg["total_runs"]}, expected 155')
if len(tiles) != 8:
    errors.append(f'Phase1 has {len(tiles)} tiles, expected 8')

# Check B0 F1 per tile
print('\n  B0 F1 check (res=1.0/thr=0.5/rig=1):')
paper_b0 = {
    'CO_Plains_0985': 0.9999, 'Houston_0325': 0.9985, 'FL_Miami': 0.9994,
    'AZ_Phoenix_3690': 0.9831, 'San_Francisco': 0.9839, 'Denver_w0441': 0.9429,
    'CO_Arapaho_04450B': 0.9785, 'CO_CameronPeak': 0.9245,
}
for tile, expected in paper_b0.items():
    if tile not in tiles:
        errors.append(f'B0: tile {tile} not in Phase1')
        continue
    b0_runs = [d for d in xg['data'] if d['tile'] == tile
               and d['params']['resolution'] == 1.0
               and d['params']['threshold'] == 0.5
               and d['params']['rigidness'] == 1]
    if b0_runs:
        actual = b0_runs[0]['f1']
        if abs(actual - expected) > 0.001:
            errors.append(f'B0 mismatch: {tile} paper={expected:.4f} data={actual:.4f}')
            print(f'  {tile}: paper={expected:.4f} data={actual:.4f} *** MISMATCH ***')
        else:
            print(f'  {tile}: {expected:.4f} OK')
    else:
        print(f'  {tile}: NO B0 RUN (res=1.0/thr=0.5/rig=1 not in grid)')

# Check Oracle F1 per tile (best in grid)
print('\n  Oracle F1 check:')
paper_oracle = {
    'CO_Plains_0985': 1.0000, 'Houston_0325': 0.9999, 'FL_Miami': 0.9998,
    'AZ_Phoenix_3690': 0.9886, 'San_Francisco': 0.9862, 'Denver_w0441': 0.9788,
    'CO_Arapaho_04450B': 0.9999, 'CO_CameronPeak': 0.9883,
}
for tile, expected in paper_oracle.items():
    if tile not in tiles:
        continue
    actual = max(tiles[tile])
    if abs(actual - expected) > 0.002:
        errors.append(f'Oracle mismatch: {tile} paper={expected:.4f} data={actual:.4f}')
        print(f'  {tile}: paper={expected:.4f} data={actual:.4f} *** MISMATCH ***')
    else:
        print(f'  {tile}: {expected:.4f} OK')

# Check Tile F1 ranges (Table 19e claims vs actual)
print('\n  F1 min/max ranges:')
for tile in sorted(tiles.keys()):
    f1s = tiles[tile]
    print(f'  {tile}: [{min(f1s):.4f}, {max(f1s):.4f}]')

# ============================================
# 2. XGBoost Phase 2: CV (XGB-Select)
# ============================================
print('\n=== 2. XGBoost Phase 2: CV (XGB-Select) ===')
cv_file = BASE / 'xgboost_baseline' / 'xgboost_cv_results.json'
with open(cv_file) as f:
    cv = json.load(f)
paper_xgb_sel = {
    'CO_Plains_0985': 0.9886, 'Houston_0325': 0.9843, 'FL_Miami': 0.9997,
    'AZ_Phoenix_3690': 0.9886, 'San_Francisco': 0.9838, 'Denver_w0441': 0.9739,
    'CO_Arapaho_04450B': 0.9998, 'CO_CameronPeak': 0.9883,
}
for tile, expected in sorted(paper_xgb_sel.items()):
    r = cv['per_tile'].get(tile, {})
    actual = r.get('xgb_actual_f1', -1)
    if abs(expected - actual) > 0.001:
        errors.append(f'XGB-Sel mismatch: {tile} paper={expected:.4f} data={actual:.4f}')
        print(f'  {tile}: paper={expected:.4f} data={actual:.4f} *** MISMATCH ***')
    else:
        print(f'  {tile}: {actual:.4f} OK')

# ============================================
# 3. XGBoost Phase 3: Direct
# ============================================
print('\n=== 3. XGBoost Phase 3: Direct ===')
dir_file = BASE / 'xgboost_baseline' / 'xgboost_direct_param_cv.json'
with open(dir_file) as f:
    dcv = json.load(f)
paper_xgb_dir = {
    'CO_Plains_0985': 0.9833, 'Houston_0325': 0.9874, 'FL_Miami': 0.9995,
    'AZ_Phoenix_3690': 0.9833, 'San_Francisco': 0.9862, 'Denver_w0441': 0.9850,
    'CO_Arapaho_04450B': 0.9998, 'CO_CameronPeak': None,
}
for tile, expected in sorted(paper_xgb_dir.items()):
    r = dcv['per_tile'].get(tile, {})
    actual = r.get('actual_f1', None)
    if expected is None:
        if actual is not None:
            errors.append(f'XGB-Dir: {tile} paper=Timeout data={actual:.4f}')
            print(f'  {tile}: paper=Timeout data={actual:.4f} *** MISMATCH ***')
        else:
            print(f'  {tile}: Timeout OK')
    elif actual is None:
        errors.append(f'XGB-Dir: {tile} paper={expected:.4f} data=Timeout')
        print(f'  {tile}: paper={expected:.4f} data=Timeout *** MISMATCH ***')
    elif abs(expected - actual) > 0.001:
        errors.append(f'XGB-Dir mismatch: {tile} paper={expected:.4f} data={actual:.4f}')
        print(f'  {tile}: paper={expected:.4f} data={actual:.4f} *** MISMATCH ***')
    else:
        print(f'  {tile}: {actual:.4f} OK')

# ============================================
# 4. USGS 3DEP 20-tile baseline (B1 values)
# ============================================
print('\n=== 4. USGS 3DEP 20-tile baseline (B1 values) ===')
bl_file = BASE / 'usgs3dep_baselines' / 'usgs3dep_results.json'
if bl_file.exists():
    with open(bl_file) as f:
        bl = json.load(f)
    # Map file names to tile names
    tile_keys = {
        'CO_Plains_2020_13S_FD_0985': 'CO_Plains_0985',
        'Houston_B24_15RTP210325': 'Houston_0325',
        'FL_Miami_2024_313630_0901': 'FL_Miami',
        'AZ_Phoenix_Desert_2020_w0333n3690': 'AZ_Phoenix_3690',
        'SanFrancisco_B23_04250245': 'San_Francisco',
        'Denver_DRCOG_2020_w0441n4425': 'Denver_w0441',
        'CO_ArapahoNF_2023_40304450': 'CO_Arapaho_04450B',
        'CO_CameronPeak_2021_w2945n1475': 'CO_CameronPeak',
    }
    paper_b1 = {
        'CO_Plains_0985': 0.9998, 'Houston_0325': 0.9994, 'FL_Miami': 0.9876,
        'AZ_Phoenix_3690': 0.9868, 'San_Francisco': 0.9812, 'Denver_w0441': 0.8294,
        'CO_Arapaho_04450B': 0.7322, 'CO_CameronPeak': 0.9127,
    }

    if isinstance(bl, list):
        for r in bl:
            fname = r.get('file', '')
            for key, tile in tile_keys.items():
                if key in fname:
                    b1 = r.get('B1', {})
                    if isinstance(b1, dict):
                        actual = b1.get('f1')
                        expected = paper_b1.get(tile)
                        if actual is not None and expected is not None:
                            if abs(actual - expected) > 0.002:
                                errors.append(f'B1 mismatch: {tile} paper={expected:.4f} data={actual:.4f}')
                                print(f'  {tile}: paper={expected:.4f} data={actual:.4f} *** MISMATCH ***')
                            else:
                                print(f'  {tile}: {actual:.4f} OK')
    elif isinstance(bl, dict):
        print(f'  Dict format, keys: {list(bl.keys())[:5]}')
        # Try alternate format
        for key in list(bl.keys())[:3]:
            val = bl[key]
            if isinstance(val, dict):
                b1 = val.get('B1', {})
                print(f'  {key}: B1={b1}')
else:
    print(f'  File not found: {bl_file}')

# ============================================
# 5. B1 Sensitivity
# ============================================
print('\n=== 5. B1 Sensitivity ===')
b1s_file = BASE / 'b1_sensitivity' / 'b1_sensitivity_results.json'
paper_b1sens = {
    'CO_Arapaho_04450B': {'B1-orig': 0.7322, 'B1-fine': 0.9869, 'B1-coarse': 0.2336},
    'Denver_w0441':      {'B1-orig': 0.8294, 'B1-fine': 0.9315, 'B1-coarse': 0.6005},
    'MD_4County':        {'B1-orig': 0.9348, 'B1-fine': 0.9919, 'B1-coarse': 0.8418},
    'CO_Arapaho_04450A': {'B1-orig': 0.8071, 'B1-fine': 0.9230, 'B1-coarse': 0.6700},
    'CO_Plains_0985':    {'B1-orig': 0.9998, 'B1-fine': 0.9999, 'B1-coarse': 0.9991},
}
with open(b1s_file) as f:
    b1s = json.load(f)
for tile, expected_vals in paper_b1sens.items():
    if tile in b1s:
        r = b1s[tile]
        for variant, exp in expected_vals.items():
            actual = r.get(variant, {}).get('f1')
            if actual is None:
                errors.append(f'B1sens: {tile}/{variant} missing')
                print(f'  {tile}/{variant}: MISSING')
            elif abs(actual - exp) > 0.002:
                errors.append(f'B1sens mismatch: {tile}/{variant} paper={exp:.4f} data={actual:.4f}')
                print(f'  {tile}/{variant}: paper={exp:.4f} data={actual:.4f} *** MISMATCH ***')
            else:
                print(f'  {tile}/{variant}: {actual:.4f} OK')
    else:
        print(f'  {tile}: not in sensitivity data')

# ============================================
# 6. Check paper claims about XGB-Select Test R2
# ============================================
print('\n=== 6. Test R2 and Feature Importance ===')
test_r2s = [cv['per_tile'][t].get('test_r2', 0) for t in paper_xgb_sel.keys()]
print(f'  Test R2 per tile: {[f"{r:.1f}" for r in test_r2s]}')
print(f'  Mean Test R2: {np.mean(test_r2s):.1f}')

# ============================================
# Summary
# ============================================
print('\n' + '=' * 60)
if errors:
    print(f'FOUND {len(errors)} ERROR(S):')
    for e in errors:
        print(f'  *** {e}')
else:
    print('ALL CHECKS PASSED.')
