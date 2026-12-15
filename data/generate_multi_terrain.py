# -*- coding: utf-8 -*-
"""
多地形合成点云生成器
==================
生成3种地形类型的模拟LiDAR点云，用于多站点Agent验证：
1. 平坦城区 (flat_urban) — 模拟Chicago类地形
2. 农田乡村 (farmland_rural) — 模拟Kansas/Iowa类地形
3. 山地森林 (mountain_forest) — 模拟Colorado类地形

每种地形包含：
- 地面点（已知真值 → class=2）
- 非地面点（建筑物/植被 → class=1）
- LAS 1.2格式，CRS定义（UTM投影）
- ~150,000-200,000点，覆盖200m×200m区域
"""

import numpy as np
import laspy
from pathlib import Path
from scipy.ndimage import gaussian_filter
import struct

OUT_DIR = Path(__file__).resolve().parent / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_las(xyz, class_labels, filename, crs_epsg=32616):
    """写入LAS 1.2文件，class=2为地面，class=1为非地面"""
    las = laspy.create(file_version="1.2", point_format=3)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    las.classification = class_labels.astype(np.uint8)

    # 设置CRS (UTM)
    try:
        from pyproj import CRS
        crs = CRS.from_epsg(crs_epsg)
        las.header.add_crs(crs)
    except Exception:
        pass  # 无pyproj时跳过CRS

    las.write(str(filename))
    return las


def generate_flat_urban():
    """
    平坦城区 — 模拟Chicago/平坦城市
    - 地面：近乎平坦（高程范围5m内缓坡）
    - 建筑：10-20栋矩形建筑，高度15-80m
    - 道路：建筑间平坦区域
    - 噪声：极少量车辆/街道设施
    """
    print("生成平坦城区 (flat_urban)...")
    np.random.seed(42)

    # 区域: 200m × 200m, UTM坐标
    x_range = (500000, 500200)
    y_range = (4200000, 4200200)
    z_base = 180.0  # 基准高程 (m)

    points = []
    labels = []

    # 1. 地面点 — 轻微倾斜 (整体坡度 ~1%)
    n_ground = 120000
    ground_x = np.random.uniform(*x_range, n_ground)
    ground_y = np.random.uniform(*y_range, n_ground)
    # 地面从NW到SE缓坡下降5m
    slope_x = (ground_x - x_range[0]) / (x_range[1] - x_range[0])  # 0→1
    slope_y = (ground_y - y_range[0]) / (y_range[1] - y_range[0])  # 0→1
    ground_z = z_base - slope_x * 2.0 - slope_y * 3.0
    # 添加微地形噪声
    ground_z += np.random.normal(0, 0.08, n_ground)

    points.append(np.column_stack([ground_x, ground_y, ground_z]))
    labels.append(np.full(n_ground, 2, dtype=np.uint8))  # class=2 地面

    # 2. 建筑 — 矩形体块
    buildings = [
        (500020, 4200050, 30, 20, 55),   # (x0, y0, w, h, height)
        (500070, 4200050, 25, 18, 42),
        (500120, 4200050, 35, 22, 68),
        (500020, 4200100, 28, 20, 50),
        (500080, 4200090, 22, 25, 35),
        (500130, 4200100, 40, 20, 75),
        (500040, 4200150, 32, 18, 48),
        (500100, 4200140, 26, 24, 60),
        (500150, 4200150, 30, 20, 52),
        (500060, 4200060, 15, 15, 20),   # 矮建筑
        (500110, 4200070, 20, 15, 28),
        (500050, 4200120, 18, 20, 32),
        (500140, 4200120, 28, 18, 45),
        (500030, 4200180, 35, 20, 80),   # 高层
        (500090, 4200180, 25, 22, 65),
    ]

    for bx, by, bw, bh, bhgt in buildings:
        if by >= y_range[1]:  # 部分建筑可能超出范围
            bh = min(bh, y_range[1] - by - 1)
            if bh <= 0:
                continue

        n_pts = int(bw * bh * 15)  # 15 pts/m² 立面密度
        # 立面 + 屋顶
        bx_pts = np.random.uniform(bx, bx + bw, n_pts)
        by_pts = np.random.uniform(by, by + bh, n_pts)
        # 建筑物在地面高程上
        b_slope_x = (bx_pts - x_range[0]) / (x_range[1] - x_range[0])
        b_slope_y = (by_pts - y_range[1] + (y_range[1] - by_pts)) / (y_range[1] - y_range[0])
        # 简化：用中心点近似地面高程
        cx, cy = bx + bw/2, by + bh/2
        c_sx = (cx - x_range[0]) / (x_range[1] - x_range[0])
        c_sy = (cy - y_range[0]) / (y_range[1] - y_range[0])
        b_ground_z = z_base - c_sx * 2.0 - c_sy * 3.0
        # 建筑点：部分立面上（从地面到顶部），部分屋顶上
        # 70%屋顶面 + 30%立面
        bz = np.zeros(n_pts)
        roof_mask = np.random.random(n_pts) < 0.7
        bz[roof_mask] = b_ground_z + bhgt + np.random.normal(0, 0.1, roof_mask.sum())
        bz[~roof_mask] = b_ground_z + np.random.uniform(0, bhgt, (~roof_mask).sum())

        points.append(np.column_stack([bx_pts, by_pts, bz]))
        labels.append(np.full(n_pts, 1, dtype=np.uint8))  # class=1 非地面

    # 3. 少量植被 (街道树)
    n_trees = 40
    tree_centers_x = np.random.uniform(x_range[0] + 2, x_range[1] - 2, n_trees)
    tree_centers_y = np.random.uniform(y_range[0] + 2, y_range[1] - 2, n_trees)
    for tx, ty in zip(tree_centers_x, tree_centers_y):
        # 避免放到建筑内
        inside = False
        for bx, by, bw, bh, _ in buildings:
            if bx <= tx <= bx + bw and by <= ty <= by + bh:
                inside = True
                break
        if inside:
            continue

        n_tree_pts = np.random.randint(50, 200)
        # 球形树冠
        radius = np.random.uniform(1.5, 3.5)
        height = np.random.uniform(5, 12)
        c_sx = (tx - x_range[0]) / (x_range[1] - x_range[0])
        c_sy = (ty - y_range[0]) / (y_range[1] - y_range[0])
        ground_z = z_base - c_sx * 2.0 - c_sy * 3.0

        # 树冠内随机点
        angles = np.random.uniform(0, 2*np.pi, n_tree_pts)
        radii = np.random.uniform(0, radius, n_tree_pts)
        heights_in_crown = np.random.uniform(0, height, n_tree_pts)
        tx_pts = tx + radii * np.cos(angles)
        ty_pts = ty + radii * np.sin(angles)
        tz_pts = ground_z + height * 0.3 + heights_in_crown * 0.7

        points.append(np.column_stack([tx_pts, ty_pts, tz_pts]))
        labels.append(np.full(n_tree_pts, 1, dtype=np.uint8))

    xyz = np.vstack(points)
    cls = np.concatenate(labels)

    # 确保在范围内
    mask = (xyz[:, 0] >= x_range[0]) & (xyz[:, 0] <= x_range[1]) & \
           (xyz[:, 1] >= y_range[0]) & (xyz[:, 1] <= y_range[1])
    xyz, cls = xyz[mask], cls[mask]

    filepath = OUT_DIR / "flat_urban_chicago.las"
    make_las(xyz, cls, filepath, crs_epsg=32616)  # UTM 16N
    n_g = int((cls == 2).sum())
    print(f"  输出: {filepath} | {len(xyz):,}点 | 地面={n_g:,} ({n_g/len(xyz)*100:.1f}%)")
    return filepath


def generate_farmland_rural():
    """
    农田乡村 — 模拟Kansas/Iowa农业区
    - 地面：平缓起伏（高程范围10m内）
    - 植被：分散的树丛/灌木
    - 建筑：2-3个农舍/谷仓
    - 特征：极少人造结构，以裸地+低矮植被为主
    """
    print("生成农田乡村 (farmland_rural)...")
    np.random.seed(123)

    x_range = (600000, 600250)
    y_range = (4300000, 4300250)
    z_base = 350.0  # 基准高程，较高平原

    points = []
    labels = []

    # 1. 地面 — 微起伏，模拟农田微地形
    n_ground = 160000
    ground_x = np.random.uniform(*x_range, n_ground)
    ground_y = np.random.uniform(*y_range, n_ground)

    # 使用Perlin-like噪声模拟自然地形
    ground_z = np.full(n_ground, float(z_base))

    # 大尺度起伏 (波长~80m)
    ground_z += 3.0 * np.sin(ground_x / 80.0 * 2*np.pi) * np.cos(ground_y / 100.0 * 2*np.pi)
    # 中尺度起伏 (波长~30m)
    ground_z += 1.5 * np.sin(ground_x / 30.0 * 2*np.pi + 0.5) * np.cos(ground_y / 35.0 * 2*np.pi)
    # 小尺度噪声
    ground_z += np.random.normal(0, 0.05, n_ground)

    points.append(np.column_stack([ground_x, ground_y, ground_z]))
    labels.append(np.full(n_ground, 2, dtype=np.uint8))

    # 2. 农舍/谷仓 (3个)
    farms = [
        (600050, 4300050, 18, 12, 8),   # 农舍
        (600150, 4300150, 25, 15, 5),   # 谷仓
        (600180, 4300080, 14, 10, 6),   # 小房
    ]

    for fx, fy, fw, fh, fhgt in farms:
        n_pts = int(fw * fh * 8)
        fx_pts = np.random.uniform(fx, fx + fw, n_pts)
        fy_pts = np.random.uniform(fy, fy + fh, n_pts)
        # 近似地面高程
        f_ground_z = z_base + 3.0 * np.sin(fx_pts / 80.0 * 2*np.pi) * np.cos(fy_pts / 100.0 * 2*np.pi) + \
                     1.5 * np.sin(fx_pts / 30.0 * 2*np.pi + 0.5) * np.cos(fy_pts / 35.0 * 2*np.pi)
        # 屋顶+立面
        roof = np.random.random(n_pts) < 0.6
        fz = np.zeros(n_pts)
        fz[roof] = f_ground_z[roof] + fhgt + np.random.normal(0, 0.1, roof.sum())
        fz[~roof] = f_ground_z[~roof] + np.random.uniform(0, fhgt, (~roof).sum())

        points.append(np.column_stack([fx_pts, fy_pts, fz]))
        labels.append(np.full(n_pts, 1, dtype=np.uint8))

    # 3. 分散的树丛/灌木 (模拟防护林/田间树木)
    n_clumps = 15
    for _ in range(n_clumps):
        cx = np.random.uniform(x_range[0] + 10, x_range[1] - 10)
        cy = np.random.uniform(y_range[0] + 10, y_range[1] - 10)

        # 避开建筑
        skip = False
        for fx, fy, fw, fh, _ in farms:
            if fx - 5 <= cx <= fx + fw + 5 and fy - 5 <= cy <= fy + fh + 5:
                skip = True
                break
        if skip:
            continue

        n_veg = np.random.randint(80, 300)
        radius = np.random.uniform(2, 6)
        height = np.random.uniform(3, 15)
        c_ground_z = z_base + 3.0 * np.sin(cx / 80.0 * 2*np.pi) * np.cos(cy / 100.0 * 2*np.pi)

        angles = np.random.uniform(0, 2*np.pi, n_veg)
        radii = np.random.uniform(0, radius, n_veg)
        vx = cx + radii * np.cos(angles)
        vy = cy + radii * np.sin(angles)
        # 大部分在树冠
        vz = c_ground_z + np.random.uniform(height * 0.2, height, n_veg)

        points.append(np.column_stack([vx, vy, vz]))
        labels.append(np.full(n_veg, 1, dtype=np.uint8))

    # 4. 少量低矮作物行（模拟玉米/小麦）
    n_crop_rows = 8
    for row in range(n_crop_rows):
        row_y = y_range[0] + 20 + row * 25
        if row_y > y_range[1] - 20:
            break
        row_x_start = x_range[0] + 15
        row_x_end = x_range[1] - 15

        n_crop_pts = 500
        cx_pts = np.random.uniform(row_x_start, row_x_end, n_crop_pts)
        cy_pts = row_y + np.random.normal(0, 1.5, n_crop_pts)
        c_ground_z = z_base + 3.0 * np.sin(cx_pts / 80.0 * 2*np.pi) * np.cos(cy_pts / 100.0 * 2*np.pi) + \
                     1.5 * np.sin(cx_pts / 30.0 * 2*np.pi + 0.5) * np.cos(cy_pts / 35.0 * 2*np.pi)
        cz_pts = c_ground_z + np.random.uniform(0.5, 2.5, n_crop_pts)  # 低矮作物

        points.append(np.column_stack([cx_pts, cy_pts, cz_pts]))
        labels.append(np.full(n_crop_pts, 1, dtype=np.uint8))

    xyz = np.vstack(points)
    cls = np.concatenate(labels)

    mask = (xyz[:, 0] >= x_range[0]) & (xyz[:, 0] <= x_range[1]) & \
           (xyz[:, 1] >= y_range[0]) & (xyz[:, 1] <= y_range[1])
    xyz, cls = xyz[mask], cls[mask]

    filepath = OUT_DIR / "farmland_rural_kansas.las"
    make_las(xyz, cls, filepath, crs_epsg=32614)  # UTM 14N
    n_g = int((cls == 2).sum())
    print(f"  输出: {filepath} | {len(xyz):,}点 | 地面={n_g:,} ({n_g/len(xyz)*100:.1f}%)")
    return filepath


def generate_mountain_forest():
    """
    山地森林 — 模拟Colorado/Rockies山地
    - 地面：陡峭坡面（高差60-80m）
    - 植被：密集针叶林模拟
    - 地形：山脊+山谷
    - 特征：高程变化剧烈，植被覆盖率高
    """
    print("生成山地森林 (mountain_forest)...")
    np.random.seed(456)

    x_range = (450000, 450200)
    y_range = (4400000, 4400200)
    z_base = 2200.0  # 高海拔基准

    points = []
    labels = []

    # 1. 复杂山地地形
    n_ground = 100000
    ground_x = np.random.uniform(*x_range, n_ground)
    ground_y = np.random.uniform(*y_range, n_ground)

    # 主山脊：沿Y方向的脊线
    x_norm = (ground_x - x_range[0]) / (x_range[1] - x_range[0])
    y_norm = (ground_y - y_range[0]) / (y_range[1] - y_range[0])

    # 组合地形: 山脊 + 沟谷 + 随机起伏
    ground_z = z_base
    # 主坡面 (从NW到SE)
    ground_z += 40 * (1 - x_norm) * (1 - y_norm)
    # 山脊特征 (沿对角线)
    ridge_dist = np.abs(x_norm + y_norm - 1.0) / np.sqrt(2)
    ground_z += 35 * np.exp(-ridge_dist / 0.15)
    # 次级沟谷
    ground_z -= 15 * np.sin(x_norm * 4 * np.pi) * np.exp(-y_norm * 2)
    # 细尺度粗糙度 (岩石露头)
    ground_z += np.random.normal(0, 0.3, n_ground)

    points.append(np.column_stack([ground_x, ground_y, ground_z]))
    labels.append(np.full(n_ground, 2, dtype=np.uint8))

    # 2. 密集针叶林 (锥形树冠)
    n_trees = 200
    for _ in range(n_trees):
        tx = np.random.uniform(x_range[0] + 2, x_range[1] - 2)
        ty = np.random.uniform(y_range[0] + 2, y_range[1] - 2)

        # 计算该点地面高程
        x_n = (tx - x_range[0]) / (x_range[1] - x_range[0])
        y_n = (ty - y_range[0]) / (y_range[1] - y_range[0])
        rd = np.abs(x_n + y_n - 1.0) / np.sqrt(2)
        gz = z_base + 40 * (1 - x_n) * (1 - y_n) + 35 * np.exp(-rd / 0.15) - \
             15 * np.sin(x_n * 4 * np.pi) * np.exp(-y_n * 2)

        # 树参数：锥形，高度5-25m
        tree_h = np.random.uniform(5, 25)
        crown_r = tree_h * np.random.uniform(0.15, 0.3)  # 冠幅

        n_tree_pts = np.random.randint(100, 500)
        # 锥形分布：底部多，顶部尖
        h_fraction = np.random.beta(1.5, 3, n_tree_pts)  # 偏向底部
        h_in_tree = h_fraction * tree_h
        # 半径随高度线性减小
        radius_at_h = crown_r * (1 - h_fraction) * 0.9 + crown_r * 0.1

        angles = np.random.uniform(0, 2*np.pi, n_tree_pts)
        radii = np.random.uniform(0, 1, n_tree_pts) * radius_at_h

        vx = tx + radii * np.cos(angles)
        vy = ty + radii * np.sin(angles)
        vz = gz + h_in_tree

        points.append(np.column_stack([vx, vy, vz]))
        labels.append(np.full(n_tree_pts, 1, dtype=np.uint8))

    # 3. 地面灌木/矮植被
    n_shrubs = 80
    for _ in range(n_shrubs):
        sx = np.random.uniform(x_range[0] + 5, x_range[1] - 5)
        sy = np.random.uniform(y_range[0] + 5, y_range[1] - 5)

        x_n = (sx - x_range[0]) / (x_range[1] - x_range[0])
        y_n = (sy - y_range[0]) / (y_range[1] - y_range[0])
        rd = np.abs(x_n + y_n - 1.0) / np.sqrt(2)
        gz = z_base + 40 * (1 - x_n) * (1 - y_n) + 35 * np.exp(-rd / 0.15) - \
             15 * np.sin(x_n * 4 * np.pi) * np.exp(-y_n * 2)

        n_shrub_pts = np.random.randint(20, 80)
        s_radius = np.random.uniform(0.5, 2)
        s_height = np.random.uniform(0.5, 3)

        ang = np.random.uniform(0, 2*np.pi, n_shrub_pts)
        rad = np.random.uniform(0, s_radius, n_shrub_pts)
        sx_p = sx + rad * np.cos(ang)
        sy_p = sy + rad * np.sin(ang)
        sz_p = gz + np.random.uniform(0, s_height, n_shrub_pts)

        points.append(np.column_stack([sx_p, sy_p, sz_p]))
        labels.append(np.full(n_shrub_pts, 1, dtype=np.uint8))

    xyz = np.vstack(points)
    cls = np.concatenate(labels)

    mask = (xyz[:, 0] >= x_range[0]) & (xyz[:, 0] <= x_range[1]) & \
           (xyz[:, 1] >= y_range[0]) & (xyz[:, 1] <= y_range[1])
    xyz, cls = xyz[mask], cls[mask]

    filepath = OUT_DIR / "mountain_forest_colorado.las"
    make_las(xyz, cls, filepath, crs_epsg=32613)  # UTM 13N
    n_g = int((cls == 2).sum())
    print(f"  输出: {filepath} | {len(xyz):,}点 | 地面={n_g:,} ({n_g/len(xyz)*100:.1f}%)")
    return filepath


if __name__ == "__main__":
    print("=" * 60)
    print("多地形合成点云生成器")
    print("=" * 60)

    files = {}
    files['flat_urban'] = generate_flat_urban()
    files['farmland'] = generate_farmland_rural()
    files['mountain'] = generate_mountain_forest()

    print(f"\n生成完成:")
    for name, path in files.items():
        import os
        size_mb = os.path.getsize(str(path)) / 1024 / 1024
        print(f"  {name}: {path} ({size_mb:.1f} MB)")

    print("\n地面真值: class=2 | 非地面: class=1")
    print("可用于Agent 6场景验证 + 地面滤波精度评估")
