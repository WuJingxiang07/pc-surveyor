"""
生成合成测试点云数据
=======================
模拟真实城区场景：起伏地形 + 建筑物 + 植被
输出标准LAS 1.4格式，可用于测试全部6个实验场景

场景设计：
- 200×100m区域
- 海拔约300m（模拟高海拔城区）
- 包含：平坦区域、坡地、2栋模拟建筑、散落植被点
"""

import numpy as np
import laspy
import os

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "raw", "synthetic_urban.las")

def generate():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    np.random.seed(42)
    n_points = 50000  # 5万点，适合快速测试

    # === 1. 基础地形 ===
    # 200m × 100m 区域，略有起伏
    x = np.random.uniform(0, 200, n_points)
    y = np.random.uniform(0, 100, n_points)

    # 地形高程：南低北高，加入自然起伏
    base_z = 300.0 + (y / 100.0) * 15.0  # 300→315m
    terrain_wave = 2.0 * np.sin(x / 30.0) * np.cos(y / 25.0)
    terrain_noise = np.random.normal(0, 0.3, n_points)
    z = base_z + terrain_wave + terrain_noise

    # === 2. 建筑物（模拟2栋楼） ===
    # 建筑1：位于(50-75, 30-50)
    b1_mask = (x > 50) & (x < 75) & (y > 30) & (y < 50)
    b1_ground = base_z[b1_mask]
    z[b1_mask] = b1_ground + np.random.uniform(8, 15, b1_ground.shape)  # 8-15m高

    # 建筑2：位于(130-160, 55-80)
    b2_mask = (x > 130) & (x < 160) & (y > 55) & (y < 80)
    b2_ground = base_z[b2_mask]
    z[b2_mask] = b2_ground + np.random.uniform(5, 10, b2_ground.shape)

    building_mask = b1_mask | b2_mask

    # === 3. 植被（散落的高点） ===
    n_veg = n_points // 10
    veg_mask = np.zeros(n_points, dtype=bool)
    veg_indices = np.random.choice(n_points, n_veg, replace=False)
    veg_mask[veg_indices] = True
    # 避免植被在建筑顶上
    veg_mask = veg_mask & ~building_mask

    # 植被高度 1-8m
    z[veg_mask] = z[veg_mask] + np.random.uniform(1, 8, veg_mask.sum())

    # === 4. 分类赋值（ASPRS标准） ===
    classification = np.full(n_points, 1, dtype=np.uint8)  # 默认未分类

    # 地面点（地形+小起伏，排除建筑）
    ground_candidates = ~building_mask & (np.abs(z - base_z - terrain_wave) < 1.5)
    classification[ground_candidates] = 2  # 地面

    # 建筑点
    classification[building_mask] = 6  # 建筑物

    # 植被点
    classification[veg_mask] = 3  # 低植被
    high_veg = veg_mask & (np.abs(z - base_z - terrain_wave) > 4)
    classification[high_veg] = 5  # 高植被

    # === 5. 回波信息 ===
    return_number = np.ones(n_points, dtype=np.uint8)
    number_of_returns = np.ones(n_points, dtype=np.uint8)
    # 部分点为首次回波（模拟多次回波）
    first_return = np.random.choice(n_points, n_points // 3, replace=False)
    return_number[first_return] = 1
    number_of_returns[first_return] = np.random.choice([2, 3], len(first_return))

    # === 6. 强度 ===
    intensity = np.random.randint(100, 30000, n_points, dtype=np.uint16)
    # 建筑反射更强
    intensity[building_mask] = np.random.randint(15000, 30000, building_mask.sum(), dtype=np.uint16)

    # === 7. 写入LAS文件 ===
    header = laspy.LasHeader(point_format=3, version="1.4")
    header.offsets = [0, 0, 0]
    header.scales = [0.001, 0.001, 0.001]

    las = laspy.LasData(header)

    las.x = x
    las.y = y
    las.z = z
    las.intensity = intensity
    las.return_number = return_number
    las.number_of_returns = number_of_returns
    las.classification = classification

    las.write(OUTPUT_FILE)

    # 统计
    print(f"=== 测试数据已生成 ===")
    print(f"文件: {OUTPUT_FILE}")
    print(f"点数: {n_points}")
    print(f"区域: 200m × 100m")
    print(f"高程范围: {z.min():.1f} – {z.max():.1f}m")
    print(f"分类分布:")
    for cls, name in {1:"未分类", 2:"地面", 3:"低植被", 5:"高植被", 6:"建筑物"}.items():
        count = (classification == cls).sum()
        print(f"  类别{cls}({name}): {count} ({100*count/n_points:.1f}%)")
    print(f"预估点云密度: {n_points / 20000:.1f} pts/m²")

    return OUTPUT_FILE


if __name__ == "__main__":
    generate()
