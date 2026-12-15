# -*- coding: utf-8 -*-
"""Survey USGS 3DEP tile classifications."""
import laspy, os, json, numpy as np
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(SCRIPT_DIR, '..', 'data', 'raw', 'usgs_3dep')
results_dir = os.path.join(SCRIPT_DIR, 'results')
os.makedirs(results_dir, exist_ok=True)

results = []

for f in sorted(os.listdir(data_dir)):
    if not f.endswith('.laz'):
        continue
    path = os.path.join(data_dir, f)
    try:
        las = laspy.open(path).read()
        n = len(las.points)
        has_class = hasattr(las, 'classification')
        if has_class:
            cls_arr = np.array(las.classification)
            cls_counts = Counter(cls_arr.tolist())
            ground = int(cls_counts.get(2, 0))
            unclass = cls_counts.get(1, 0)
            noise_low = cls_counts.get(7, 0)
            total_classified = n - unclass
        else:
            cls_counts = {}
            ground = 0
            unclass = n
            noise_low = 0
            total_classified = 0

        # Get CRS if available
        crs = None
        try:
            crs = las.header.parse_crs()
            crs_name = str(crs) if crs else 'None'
        except Exception:
            crs_name = 'parse_fail'

        # Basic stats
        z_arr = np.array(las.z)
        z_min = float(z_arr.min())
        z_max = float(z_arr.max())
        z_std = float(z_arr.std())

        ground_pct = ground / n * 100 if n > 0 else 0

        # Check if we have points labeled as non-ground
        non_ground = total_classified - ground if has_class else 0

        other_classes = {}
        if has_class:
            other_classes = {int(k): int(v) for k, v in sorted(cls_counts.items())
                             if k not in [1, 2, 7, 18]}

        results.append({
            'file': f,
            'points': int(n),
            'ground': int(ground),
            'ground_pct': round(ground_pct, 1),
            'unclass': int(unclass),
            'non_ground_labeled': int(non_ground),
            'z_min': round(z_min, 1),
            'z_max': round(z_max, 1),
            'z_range': round(z_max - z_min, 1),
            'z_std': round(z_std, 1),
            'crs': crs_name[:80] if crs_name else 'None',
            'other_classes': other_classes,
        })
    except Exception as e:
        print(f"ERROR reading {f}: {e}")

# Print summary
header = "{:42s} {:>10s} {:>10s} {:>7s} {:>10s} {:>8s} {:>7s} {}".format(
    'File', 'Points', 'Ground', 'Gnd%', 'Unclass', 'Z_range', 'Z_std', 'Other')
print(header)
print('-' * 120)
for r in results:
    other_str = str(r['other_classes']) if r['other_classes'] else ''
    print("{:42s} {:>10,} {:>10,} {:>6.1f}% {:>10,} {:>7.1f}m {:>6.1f}m {}".format(
        r['file'], r['points'], r['ground'], r['ground_pct'],
        r['unclass'], r['z_range'], r['z_std'], other_str))

# Save for later use
out_path = os.path.join(results_dir, 'usgs3dep_survey.json')
with open(out_path, 'w') as fp:
    json.dump(results, fp, indent=2, ensure_ascii=False)

print(f"\nSaved survey to experiments/results/usgs3dep_survey.json")
print(f"Total: {len(results)} tiles, {sum(r['points'] for r in results):,} points")

# Count tiles with usable ground truth (>1% ground)
usable = [r for r in results if r['ground_pct'] > 1]
print(f"Tiles with >1% ground classification: {len(usable)}/{len(results)}")

# Tiles with non-ground labels (for proper F1 calculation)
has_both = [r for r in results if r['ground'] > 0 and r['non_ground_labeled'] > 0]
print(f"Tiles with both ground AND non-ground labels: {len(has_both)}/{len(results)}")
for r in has_both:
    print(f"  {r['file']}: ground={r['ground']:,}, non_ground={r['non_ground_labeled']:,}")

# Tiles with zero classification
no_class = [r for r in results if r['ground'] == 0 and r['unclass'] == r['points']]
print(f"Tiles with ALL points unclassified: {len(no_class)}/{len(results)}")
for r in no_class:
    print(f"  {r['file']}: {r['points']:,} pts, {r['z_range']:.0f}m range")
