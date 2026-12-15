"""Re-evaluate Arapaho experiment with correct USGS ground truth protocol."""
import json, sys, os, subprocess
import numpy as np

# Load correct ground truth masks
gt_ground = np.load('data/processed/usgs3dep_temp/CO_ArapahoNF_2023_40304450_gt_ground.npy')
gt_non_ground = np.load('data/processed/usgs3dep_temp/CO_ArapahoNF_2023_40304450_gt_non_ground.npy')
valid = gt_ground | gt_non_ground
print(f'Correct protocol: gt_ground={gt_ground.sum()}, gt_non_ground={gt_non_ground.sum()}')

# Load experiment results
with open('experiments/results/arapaho_memory_test_20260614_043521.json', encoding='utf-8') as f:
    data = json.load(f)

# Unique param combos needed
all_params = {}
for mode in ['no_memory', 'with_memory']:
    for r in data[mode]['results']:
        if 'agent_params' in r:
            p = r['agent_params']
            key = (p['resolution'], p['threshold'], p['rigidness'])
            if key not in all_params:
                all_params[key] = None

print(f'\nUnique params to evaluate: {len(all_params)}')
for res, thr, rig in sorted(all_params.keys()):
    print(f'  res={res}, thr={thr}, rig={rig}')

# Run PDAL and evaluate each
las_path = 'data/raw/usgs_3dep/CO_ArapahoNF_2023_40304450.laz'
tmp_dir = 'data/processed/ablation'

PDAL_SCRIPT = """
import json, sys, numpy as np, laspy, pdal
las_path = sys.argv[1]
cloth_res = float(sys.argv[2])
class_thr = float(sys.argv[3])
rigid = int(sys.argv[4])
mask_path = sys.argv[5]

pipeline_json = {"pipeline": [las_path, {"type": "filters.csf", "resolution": cloth_res, "threshold": class_thr, "rigidness": rigid}]}
pipe = pdal.Pipeline(json.dumps(pipeline_json))
pipe.execute()
arr = pipe.arrays[0]
pred = (arr["Classification"] == 2)
np.save(mask_path, pred)
print(json.dumps({"n_ground": int(pred.sum())}))
"""

print('\nRunning PDAL...')
for (res, thr, rig) in sorted(all_params.keys()):
    mask_path = f'{tmp_dir}/_arapaho_reeval_{res}_{thr}_{rig}.npy'

    if os.path.exists(mask_path):
        pred = np.load(mask_path)
        n_ground = int(pred.sum())
        print(f'  res={res}, thr={thr}, rig={rig}: CACHED {n_ground} ground pts')
    else:
        import sys as _sys
        from pathlib import Path as _Path
        _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
        from tools.pdal_config import find_pdal_python
        _PDAL_PY = find_pdal_python() or "python"
        proc = subprocess.run(
            [_PDAL_PY, '-c', PDAL_SCRIPT,
             las_path, str(res), str(thr), str(rig), mask_path],
            capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            print(f'  res={res}, thr={thr}, rig={rig}: FAILED {proc.stderr[:200]}')
            all_params[(res, thr, rig)] = None
            continue
        pred = np.load(mask_path)
        n_ground = json.loads(proc.stdout.strip())['n_ground']
        print(f'  res={res}, thr={thr}, rig={rig}: {n_ground} ground pts')

    # Evaluate
    tp = int((pred & gt_ground & valid).sum())
    fp = int((pred & gt_non_ground & valid).sum())
    fn = int((~pred & gt_ground & valid).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    all_params[(res, thr, rig)] = {
        'F1': round(f1, 4), 'Precision': round(prec, 4), 'Recall': round(rec, 4),
        'TP': tp, 'FP': fp, 'FN': fn,
    }
    print(f'    → F1={f1:.4f}, Precision={prec:.4f}, Recall={rec:.4f}')

# Update results with corrected metrics
for mode in ['no_memory', 'with_memory']:
    for r in data[mode]['results']:
        if 'agent_params' in r:
            p = r['agent_params']
            key = (p['resolution'], p['threshold'], p['rigidness'])
            if key in all_params and all_params[key] is not None:
                r['F1_corrected'] = all_params[key]['F1']
                r['Precision_corrected'] = all_params[key]['Precision']
                r['Recall_corrected'] = all_params[key]['Recall']

# Recompute stats
for mode in ['no_memory', 'with_memory']:
    valid = [r for r in data[mode]['results'] if 'F1_corrected' in r]
    if valid:
        f1s = [r['F1_corrected'] for r in valid]
        precs = [r['Precision_corrected'] for r in valid]
        recalls = [r['Recall_corrected'] for r in valid]
        data[mode]['stats_corrected'] = {
            'n': len(valid),
            'F1': {'mean': float(np.mean(f1s)), 'std': float(np.std(f1s)),
                   'min': float(np.min(f1s)), 'max': float(np.max(f1s))},
            'Precision': {'mean': float(np.mean(precs)), 'std': float(np.std(precs))},
            'Recall': {'mean': float(np.mean(recalls)), 'std': float(np.std(recalls))},
        }

# Print corrected summary
print(f'\n{"="*75}')
print('CORRECTED RESULTS (USGS protocol: Class 1 excluded)')
print(f'{"="*75}')
print(f'B0 (res=1.0/thr=0.5/rig=1): F1=0.9785 (from paper Table 19b)')
print(f'Grid oracle (res=0.5/thr=1.5/rig=1): F1=0.9999')
print()

for mode, label in [('no_memory', 'NO MEMORY'), ('with_memory', 'WITH MEMORY')]:
    s = data[mode]['stats_corrected']
    print(f'{label} (n={s["n"]}): F1={s["F1"]["mean"]:.4f} ± {s["F1"]["std"]:.4f}  [{s["F1"]["min"]:.4f}, {s["F1"]["max"]:.4f}]')
    print(f'  Precision={s["Precision"]["mean"]:.4f} ± {s["Precision"]["std"]:.4f}')
    print(f'  Recall={s["Recall"]["mean"]:.4f} ± {s["Recall"]["std"]:.4f}')

if 'stats_corrected' in data['no_memory'] and 'stats_corrected' in data['with_memory']:
    delta = data['with_memory']['stats_corrected']['F1']['mean'] - data['no_memory']['stats_corrected']['F1']['mean']
    print(f'\nMemory effect ΔF1 = {delta:+.4f}')

    # Variance comparison
    no_std = data['no_memory']['stats_corrected']['F1']['std']
    yes_std = data['with_memory']['stats_corrected']['F1']['std']
    print(f'Variance: no-mem σ={no_std:.4f} → with-mem σ={yes_std:.4f} ({-(1-yes_std/no_std)*100:.0f}% reduction)')

# Save corrected results
out_path = 'experiments/results/arapaho_memory_test_20260614_043521_corrected.json'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
print(f'\nSaved corrected results: {out_path}')
