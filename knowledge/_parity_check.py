"""
KB v0.1 parity check
====================
把重构前 middleware/advisor.py 内的 CSF / DEM 逻辑原样复制到这里，
在网格上逐位对比 KnowledgeBase 的输出。

运行：
    python -m knowledge._parity_check
"""

from knowledge.base import KnowledgeBase


def legacy_csf(terrain_type, density, roughness, z_range):
    base = {
        "平坦": {"cloth_resolution": 0.5, "class_threshold": 0.2, "rigidness": 3},
        "缓坡/丘陵": {"cloth_resolution": 1.0, "class_threshold": 0.3, "rigidness": 2},
        "起伏山区": {"cloth_resolution": 1.0, "class_threshold": 0.5, "rigidness": 1},
        "陡峭山地": {"cloth_resolution": 1.5, "class_threshold": 0.5, "rigidness": 1},
        "城区（含建筑）": {"cloth_resolution": 0.5, "class_threshold": 0.2, "rigidness": 3},
    }.get(terrain_type, {"cloth_resolution": 1.0, "class_threshold": 0.5, "rigidness": 2})

    if density < 0.5:
        base["cloth_resolution"] *= 1.8
        base["class_threshold"] *= 1.3
        base["rigidness"] = max(1, base["rigidness"] - 1)
    elif density < 1.0:
        base["cloth_resolution"] *= 1.3
        base["class_threshold"] *= 1.1
    elif density > 10:
        base["cloth_resolution"] *= 0.8

    if roughness > 2.0:
        base["cloth_resolution"] *= 1.2
        base["rigidness"] = max(1, base["rigidness"] - 1)

    if z_range > 200:
        base["class_threshold"] *= 1.3

    base["cloth_resolution"] = round(max(0.3, min(5.0, base["cloth_resolution"])), 1)
    base["class_threshold"] = round(max(0.1, min(2.0, base["class_threshold"])), 1)
    return base


def legacy_dem(spacing, terrain_type):
    base_res = round(spacing * 2.5, 1)
    base_res = max(0.3, min(10.0, base_res))

    if terrain_type == "平坦":
        res_range = f"{max(0.3, round(base_res * 0.6, 1))} ~ {round(base_res * 1.2, 1)}"
    elif terrain_type in ("缓坡/丘陵", "城区（含建筑）"):
        res_range = f"{max(0.5, round(base_res * 0.8, 1))} ~ {round(base_res * 1.5, 1)}"
    else:
        res_range = f"{max(1.0, round(base_res, 1))} ~ {round(base_res * 2, 1)}"

    return {
        "推荐分辨率_m": base_res,
        "推荐范围_m": res_range,
        "DEM类型建议": "DEM（地面点）" if terrain_type == "城区（含建筑）" else "DEM（全点或地面点）",
        "理由": f"点间距{spacing:.2f}m，取2.5倍，考虑{terrain_type}地形特征",
    }


def main():
    kb = KnowledgeBase()
    terrain_types = ["平坦", "缓坡/丘陵", "起伏山区", "陡峭山地", "城区（含建筑）", "未知"]
    densities = [0.1, 0.49, 0.5, 0.51, 0.99, 1.0, 1.01, 2.0, 9.99, 10.0, 10.01, 50.0]
    roughnesses = [0.0, 0.1, 1.99, 2.0, 2.01, 5.0]
    z_ranges = [0.0, 10.0, 199.99, 200.0, 200.01, 500.0]

    csf_n = 0
    for terrain in terrain_types:
        for density in densities:
            for roughness in roughnesses:
                for z_range in z_ranges:
                    expected = legacy_csf(terrain, density, roughness, z_range)
                    actual = kb.recommend_csf(terrain, density, roughness, z_range, log=False)["params"]
                    if expected != actual:
                        raise AssertionError(
                            f"CSF mismatch terrain={terrain} density={density} "
                            f"roughness={roughness} z_range={z_range}\n"
                            f"expected={expected}\nactual={actual}"
                        )
                    csf_n += 1

    dem_n = 0
    for terrain in terrain_types:
        for spacing in [0.1, 0.3, 0.63, 1.0, 2.5, 10.0, 100.0]:
            expected = legacy_dem(spacing, terrain)
            actual = kb.recommend_dem(spacing, terrain, log=False)["params"]
            if expected != actual:
                raise AssertionError(
                    f"DEM mismatch terrain={terrain} spacing={spacing}\n"
                    f"expected={expected}\nactual={actual}"
                )
            dem_n += 1

    sample = kb.recommend_csf("起伏山区", 2.5, 0.1, 27.0, log=False)
    print(f"PASS  CSF {csf_n} combos / DEM {dem_n} combos")
    print("sample:", sample["params"])
    print("rules :", sample["rule_ids"])
    print("kb    :", sample["kb_version"])


if __name__ == "__main__":
    main()
