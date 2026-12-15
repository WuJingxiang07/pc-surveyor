# -*- coding: utf-8 -*-
"""25 数据集垂直/水平单位扫描：只读元数据，不跑滤波。"""
import json
from pathlib import Path
import laspy

ROOT = Path(r".")
ARCH = Path(r".\experiments\archive")
USGS = json.load(open(ARCH / "USGS-3DEP_20瓦片_分类调查.json", encoding='utf-8'))
OTHERS = [
    ('Alameda', ROOT/'data'/'raw'/'alameda_urban_merged.las'),
    ('Chicago', ROOT/'data'/'raw'/'flat_urban_chicago.las'),
    ('Kansas', ROOT/'data'/'raw'/'farmland_rural_kansas.las'),
    ('Colorado', ROOT/'data'/'raw'/'mountain_forest_colorado.las'),
    ('synthetic_urban', ROOT/'data'/'raw'/'synthetic_urban.las'),
]
print('=== 20 USGS ===')
ft = []
for r in USGS:
    s = r.get('crs','')
    unit = 'ftUS' if 'ftUS' in s else ('metre' if ('metre' in s or 'meter' in s or 'm)"' in s or 'NAVD88 height' in s) else 'UNKNOWN')
    if 'ftUS' in s: ft.append(r['file'])
    print('  %-46s %-8s %s' % (r['file'], unit, s[:80]))
print('ftUS count:', len(ft), ft)
print('\n=== 5 other datasets ===')
for name, p in OTHERS:
    if not p.exists():
        print('  %-18s MISSING %s' % (name, p)); continue
    h = laspy.open(str(p)).header
    vlr_types = [type(v).__name__ for v in h.vlrs]
    wkt = ''
    for v in h.vlrs:
        if 'Wkt' in type(v).__name__:
            wkt = getattr(v, 'string', '') or ''
    declared = 'declared' if wkt else ('GeoKey/VLR only' if vlr_types else 'undefined')
    zr = (h.maxs[2]-h.mins[2])
    print('  %-18s %-18s z_range=%.2f  vlrs=%s  wkt=%s' % (name, declared, zr, vlr_types[:3], wkt[:80]))
