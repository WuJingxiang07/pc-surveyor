"""
DEM quality-rule check
======================
用合成 GeoTIFF 覆盖 knowledge/quality_rules.yaml 的阈值分支。

运行：
    python -m knowledge._quality_check
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from middleware.quality import check_dem_quality


def _make(path: Path, hole_frac=0.0, z_low=100.0, z_high=110.0) -> Path:
    h, w = 60, 60
    data = np.linspace(z_low, z_high, h * w, dtype=np.float32).reshape(h, w)
    n = int(hole_frac * h * w)
    if n:
        idx = np.random.RandomState(0).choice(h * w, n, replace=False)
        data.reshape(-1)[idx] = -9999.0
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=1,
        dtype="float32", crs="EPSG:32610",
        transform=from_origin(500000, 4000000, 1, 1), nodata=-9999.0,
    ) as ds:
        ds.write(data, 1)
    return path


def _run(path: Path) -> dict:
    return json.loads(check_dem_quality.invoke({"raster_file": str(path)}))


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="pcsv_quality_") as td:
        root = Path(td)
        cases = [
            ("clean.tif", dict(), "优秀", "无"),
            ("warn.tif", dict(hole_frac=0.10), "良好", "存在少量空洞(10.0%)"),
            ("error.tif", dict(hole_frac=0.30), "良好", "空洞率过高(30.0%)"),
            ("small.tif", dict(z_low=100.0, z_high=100.005), "良好", "高程范围极小"),
            ("large.tif", dict(z_low=0.0, z_high=6000.0), "良好", "高程范围极大"),
            ("two.tif", dict(hole_frac=0.10, z_low=0.0, z_high=6000.0), "需处理", ""),
        ]
        for name, kwargs, expected_grade, expected_msg in cases:
            out = _run(_make(root / name, **kwargs))
            grade = (out.get("质量评估") or {}).get("等级")
            issues = (out.get("质量评估") or {}).get("问题") or []
            assert grade == expected_grade, f"{name}: grade {grade} != {expected_grade}"
            if expected_msg:
                assert any(expected_msg in str(x) for x in issues), f"{name}: {issues}"
        print(f"PASS  DEM quality {len(cases)} cases")


if __name__ == "__main__":
    main()
