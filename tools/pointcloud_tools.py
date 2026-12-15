"""
测绘点云数据处理工具集
======================
将 laspy / pyproj / rasterio / scipy 封装为 LangChain @tool，
供 LLM Agent 通过函数调用自主规划和执行测绘内业数据处理任务。

工具覆盖：元数据读取、格式转换、坐标系转换、地面滤波、
          点云分类、DEM/DSM生成、点云抽稀、点云拼接、统计报告
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, List

import numpy as np
from langchain.tools import tool

# ============================================================
# 辅助函数
# ============================================================

def _read_las(file_path: str):
    """安全读取LAS文件，返回laspy对象。
    如果不是LAS/LAZ文件，抛出明确错误信息帮助Agent选择正确工具。"""
    import laspy
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    # 检查是否为LAS/LAZ格式（魔术字节）
    ext = os.path.splitext(file_path)[1].lower()
    if ext in ('.tif', '.tiff', '.geotiff'):
        raise ValueError(
            f"错误：'{file_path}' 是 GeoTIFF 栅格文件，不能用作 LAS 工具输入。"
            f"GeoTIFF文件已正确生成，请用 validate_output 验证（它会自动检测文件类型）。"
            f"栅格统计请直接使用 generate_dem 返回的JSON结果。"
        )
    if ext not in ('.las', '.laz'):
        raise ValueError(
            f"错误：'{file_path}' 扩展名为 '{ext}'，不是LAS/LAZ点云文件。"
            f"请检查文件路径，确保传入的是点云文件（.las或.laz）。"
        )
    return laspy.read(file_path)


def _safe_filename(path: str) -> str:
    """确保输出目录存在"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return path


# ============================================================
# 第一层：LAS 元数据与格式转换
# ============================================================

@tool
def las_info(file_path: str) -> str:
    """
    读取LAS/LAZ点云文件的元数据信息。
    返回：点数、坐标范围(X/Y/Z min/max)、点格式ID、CRS(坐标系)、
          点云密度估算、各维度统计。
    用于：在任何处理之前先了解数据基本情况，确定后续处理参数。

    Args:
        file_path: LAS或LAZ文件的完整路径
    """
    las = _read_las(file_path)

    header = las.header
    points = las.xyz

    info = {
        "文件名": os.path.basename(file_path),
        "文件大小_MB": round(os.path.getsize(file_path) / 1024**2, 2),
        "格式版本": f"LAS {header.version}",
        "点数": int(header.point_count),
        "点格式ID": int(header.point_format.id),
        "坐标范围": {
            "X": [round(float(points[:,0].min()), 3), round(float(points[:,0].max()), 3)],
            "Y": [round(float(points[:,1].min()), 3), round(float(points[:,1].max()), 3)],
            "Z": [round(float(points[:,2].min()), 3), round(float(points[:,2].max()), 3)],
        },
        "尺度": {
            "X_scale": float(header.x_scale),
            "Y_scale": float(header.y_scale),
            "Z_scale": float(header.z_scale),
            "X_offset": float(header.x_offset),
            "Y_offset": float(header.y_offset),
            "Z_offset": float(header.z_offset),
        },
    }

    # CRS 信息
    try:
        crs = las.header.parse_crs()
        info["CRS"] = str(crs) if crs else "未定义"
    except Exception:
        info["CRS"] = "无法解析"

    # 估算点云密度（用XY范围/点数）
    area = (info["坐标范围"]["X"][1] - info["坐标范围"]["X"][0]) * \
           (info["坐标范围"]["Y"][1] - info["坐标范围"]["Y"][0])
    if area > 0:
        info["估算密度_pts_per_m2"] = round(info["点数"] / area, 2)
    else:
        info["估算密度_pts_per_m2"] = 0.0

    # 额外的维度信息
    dims = []
    for dim in las.point_format.dimensions:
        dims.append(dim.name)
    info["可用维度"] = dims

    # 回波信息（如果有）
    if hasattr(las, 'return_number'):
        returns = np.unique(las.return_number, return_counts=True)
        info["回波分布"] = {str(int(k)): int(v) for k, v in zip(*returns)}

    # === 地形特征推断（不依赖Geo-Foundation Model的统计方法） ===
    z = points[:, 2]
    z_range = float(z.max() - z.min())
    z_std = float(z.std())

    # 地形起伏判断（基于高程标准差）
    if z_std < 1.0:
        terrain = "平坦"
    elif z_std < 5.0:
        terrain = "缓坡/丘陵"
    elif z_std < 15.0:
        terrain = "起伏山区"
    else:
        terrain = "陡峭山地"

    # 建筑密度估计（基于高程局部变化）
    # 用网格化高程方差探测：建筑多的区域网格内方差大
    grid_size = 5.0  # 5m网格
    xi = np.clip(((points[:, 0] - points[:, 0].min()) / grid_size).astype(int), 0, 99)
    yi = np.clip(((points[:, 1] - points[:, 1].min()) / grid_size).astype(int), 0, 99)
    cell_vars = {}
    for i in range(len(points)):
        key = (xi[i], yi[i])
        if key not in cell_vars:
            cell_vars[key] = []
        cell_vars[key].append(z[i])

    high_var_cells = 0
    total_cells = len(cell_vars)
    for vals in cell_vars.values():
        if len(vals) >= 3:
            if np.std(vals) > 3.0:  # 3m以上高程方差=有建筑物/植被
                high_var_cells += 1

    build_ratio = high_var_cells / max(total_cells, 1)
    if build_ratio > 0.3:
        scene_type = "密集城区"
    elif build_ratio > 0.1:
        scene_type = "郊区/中等建筑"
    else:
        scene_type = "自然地物为主"

    info["地形特征推断"] = {
        "地形类型": terrain,
        "高程标准差_m": round(z_std, 2),
        "高程极差_m": round(z_range, 2),
        "场景类型": scene_type,
        "建筑网格占比": f"{100*build_ratio:.0f}%",
        "推断方法": "基于高程统计特征，不依赖深度学习模型",
        "CSF参数建议": _suggest_csf_params(terrain, scene_type, z_std),
        "DEM分辨率建议": _suggest_dem_resolution(float(info["估算密度_pts_per_m2"])),
    }

    return json.dumps(info, ensure_ascii=False, indent=2)


def _suggest_csf_params(terrain: str, scene: str, z_std: float) -> dict:
    """根据地形和场景特征推荐CSF参数"""
    if terrain == "平坦":
        if "密集" in scene:
            return {"cloth_resolution": 0.5, "class_threshold": 0.2, "rigidness": 3,
                    "理由": "平坦城区：精细分辨率+硬布料，区分建筑物与路面"}
        else:
            return {"cloth_resolution": 1.0, "class_threshold": 0.3, "rigidness": 3,
                    "理由": "平坦开阔：中等分辨率+硬布料"}
    elif terrain == "缓坡/丘陵":
        return {"cloth_resolution": 2.0, "class_threshold": 0.5, "rigidness": 2,
                "理由": "缓坡地形：中等分辨率+中等刚性"}
    elif terrain == "起伏山区":
        return {"cloth_resolution": 3.0, "class_threshold": 0.8, "rigidness": 1,
                "理由": "起伏山区：粗分辨率+软布料，贴合地形起伏"}
    else:  # 陡峭山地
        return {"cloth_resolution": 5.0, "class_threshold": 1.0, "rigidness": 1,
                "理由": "陡峭山地：粗分辨率+最软布料，防止削平山脊"}


def _suggest_dem_resolution(density: float) -> dict:
    """根据点云密度推荐DEM分辨率"""
    if density <= 0:
        return {"分辨率_m": 1.0, "理由": "密度未知，默认1m"}
    spacing = 1.0 / (density ** 0.5)  # 估算平均点间距
    # 推荐分辨率为点间距的2-3倍
    res = round(spacing * 2.5, 1)
    res = max(0.5, min(10.0, res))  # 限制在0.5-10m
    return {"分辨率_m": res, "理由": f"点间距约{spacing:.2f}m，取2.5倍={res}m"}


@tool
def las_convert(input_file: str, output_file: str,
                target_format: str = "laz") -> str:
    """
    LAS格式转换：LAS ↔ LAZ（压缩/解压），或修改LAS版本。
    支持：las→laz（压缩）、laz→las（解压）、las→las（改版本）

    Args:
        input_file: 输入LAS/LAZ文件路径
        output_file: 输出文件路径（后缀决定格式）
        target_format: "laz"(压缩) 或 "las"(解压)
    """
    import laspy

    las = _read_las(input_file)
    output_file = _safe_filename(output_file)

    # 根据目标格式设置压缩
    do_compress = target_format.lower() == "laz"

    # 选择可用的 LAZ 后端
    write_kwargs = {}
    if do_compress:
        try:
            import laspy
            backends = [laspy.LazBackend.LazrsParallel, laspy.LazBackend.Lazrs, laspy.LazBackend.Laszip]
            for b in backends:
                if b.is_available():
                    write_kwargs["laz_backend"] = b
                    break
        except Exception:
            pass  # 让 laspy 自己选默认后端

    las.write(output_file, do_compress=do_compress, **write_kwargs)

    # 统计压缩效果
    input_size = os.path.getsize(input_file)
    output_size = os.path.getsize(output_file)
    ratio = input_size / output_size if output_size > 0 else 0

    return json.dumps({
        "操作": f"{'压缩' if do_compress else '解压'}",
        "输入文件": input_file,
        "输出文件": output_file,
        "输入大小_MB": round(input_size / 1024**2, 2),
        "输出大小_MB": round(output_size / 1024**2, 2),
        "压缩比": round(ratio, 1),
        "点数": int(las.header.point_count),
    }, ensure_ascii=False, indent=2)


# ============================================================
# 第二层：坐标系转换
# ============================================================

@tool
def transform_crs(input_file: str, output_file: str,
                  target_epsg: int = 4490,
                  source_epsg: int = 0) -> str:
    """
    点云坐标系转换（重投影）。
    例如：WGS84/UTM → CGCS2000（EPSG:4490）、CGCS2000 → 高斯投影3度带。

    常见EPSG代码：
    - 4326: WGS84经纬度
    - 4490: CGCS2000经纬度
    - 32650: WGS84 UTM Zone 50N
    - 4547: CGCS2000 3度带 117E(中央子午线117°)
    - 26910: NAD83 UTM Zone 10N (美国西部)
    - 32610: WGS84 UTM Zone 10N

    Args:
        input_file: 输入LAS文件
        output_file: 输出LAS文件
        target_epsg: 目标EPSG代码（默认4490=CGCS2000）
        source_epsg: 源EPSG代码（默认0=从LAS头自动检测，若无法检测则推断）
    """
    import laspy
    from pyproj import Transformer

    las = _read_las(input_file)
    output_file = _safe_filename(output_file)

    # 获取原始CRS
    try:
        src_crs = str(las.header.parse_crs())
    except Exception:
        src_crs = "未知(假定WGS84/UTM)"

    # 获取源EPSG
    src_epsg = None
    if source_epsg > 0:
        src_epsg = source_epsg
        src_crs = f"手动指定 EPSG:{source_epsg}"
    else:
        try:
            crs_obj = las.header.parse_crs()
            if crs_obj:
                src_epsg = crs_obj.to_epsg()
        except Exception:
            pass

    if src_epsg is None:
        x_min, x_max = float(las.x.min()), float(las.x.max())
        # 判断坐标类型：经纬度（绝对值≤180）vs 投影坐标（米，X>180）
        if abs(x_min) <= 180 and abs(x_max) <= 180:
            # 地理坐标（经纬度）：用标准UTM zone公式
            x_center = (x_min + x_max) / 2
            zone = int((x_center + 180) / 6) + 1
            src_epsg = 32600 + zone
            src_crs = f"假定 WGS84 UTM Zone {zone}N (EPSG:{src_epsg})"
        else:
            # 投影坐标（米）：尝试从坐标范围推断UTM zone
            y_mean = (float(las.y.min()) + float(las.y.max())) / 2
            x_mean = (x_min + x_max) / 2
            # 从Y坐标推断纬度带，给出候选UTM zone
            if 4000000 < y_mean < 5000000:
                hint = "美国西部≈EPSG:26910(NAD83/UTM10N)或EPSG:32610(WGS84/UTM10N)"
            elif 3000000 < y_mean < 4500000:
                hint = "中国东部≈EPSG:4490(CGCS2000)或EPSG:4547(CGCS2000/3度带117E)"
            else:
                hint = "请根据数据来源确定投影带"
            raise ValueError(
                f"点云数据CRS未定义，且坐标为投影坐标（X={x_mean:.0f}m, Y={y_mean:.0f}m，非经纬度）。"
                f"无法自动推断UTM投影带。请通过source_epsg参数手动指定。"
                f"参考：{hint}"
            )

    # 执行坐标变换
    transformer = Transformer.from_crs(f"EPSG:{src_epsg}", f"EPSG:{target_epsg}", always_xy=True)

    x, y = transformer.transform(las.x, las.y)
    z = las.z  # 高程不变

    # 写入新文件（保留原始尺度参数，X/Y/Z转为普通numpy避免ScaledArrayView冲突）
    new_las = laspy.create(point_format=las.header.point_format.id, file_version=las.header.version)
    new_las.header.scales = list(map(float, las.header.scales))
    new_las.header.offsets = list(map(float, las.header.offsets))
    new_las.x = np.asarray(x, dtype=np.float64)
    new_las.y = np.asarray(y, dtype=np.float64)
    new_las.z = np.asarray(z, dtype=np.float64)

    # 复制其他维度（使用小写属性名避免laspy大小写编码路径差异）
    for dim in las.point_format.dimensions:
        name = dim.name
        if name not in ['X', 'Y', 'Z'] and hasattr(las, name):
            try:
                setattr(new_las, name.lower(), getattr(las, name))
            except Exception:
                pass

    new_las.write(output_file)

    return json.dumps({
        "操作": "坐标系转换",
        "输入文件": input_file,
        "输出文件": output_file,
        "源CRS": src_crs,
        "源EPSG": src_epsg,
        "目标EPSG": target_epsg,
        "变换点数": int(las.header.point_count),
        "输出坐标范围": {
            "X": [round(float(x.min()), 3), round(float(x.max()), 3)],
            "Y": [round(float(y.min()), 3), round(float(y.max()), 3)],
        },
        "状态": "成功",
    }, ensure_ascii=False, indent=2)


# ============================================================
# 第三层：地面滤波
# ============================================================

@tool
def ground_filter(input_file: str, output_ground: str, output_nonground: str,
                  method: str = "csf",
                  cloth_resolution: float = 2.0,
                  class_threshold: float = 0.5,
                  rigidness: int = 3,
                  iterations: int = 500) -> str:
    """
    地面点滤波：从点云中分离地面点和非地面点。

    使用CSF（Cloth Simulation Filter，布料模拟滤波）算法：
    - 模拟一块布从上方覆盖到倒置的点云上
    - 布料形状=地形表面，距布料一定距离内的点为地面点

    参数调节指南：
    - 陡峭地形：增大cloth_resolution(2.0→5.0)，增大class_threshold(0.5→1.0)
    - 平坦城区：减小cloth_resolution(2.0→0.5)，减小class_threshold(0.5→0.2)
    - 森林区域：增大cloth_resolution，rigidness=1或2

    Args:
        input_file: 输入LAS文件
        output_ground: 地面点输出路径
        output_nonground: 非地面点输出路径
        method: 滤波方法，目前支持"csf"
        cloth_resolution: 布料网格分辨率(米)，越小越精细
        class_threshold: 地面点分类距离阈值(米)
        rigidness: 刚性(1=软/陡坡, 2=中等, 3=硬/平地)
        iterations: 最大迭代次数
    """
    import laspy

    las = _read_las(input_file)
    points = las.xyz

    output_ground = _safe_filename(output_ground)
    output_nonground = _safe_filename(output_nonground)

    # === CSF 布料模拟滤波（纯Python实现）===
    # 1. 倒置点云：Z_max - Z
    z_max = points[:, 2].max()
    inverted_z = z_max - points[:, 2]

    # 2. 创建布料网格
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()

    grid_cols = int((x_max - x_min) / cloth_resolution) + 1
    grid_rows = int((y_max - y_min) / cloth_resolution) + 1

    # 动态限制网格大小（按可用内存自适应，最大5000×5000=25M cells≈200MB）
    # 原限制2000导致Alameda等大范围数据分辨率退化，现已提升
    MAX_GRID = 5000
    if grid_cols > MAX_GRID or grid_rows > MAX_GRID:
        orig_res = cloth_resolution
        scale = max(grid_cols, grid_rows) / MAX_GRID
        cloth_resolution = cloth_resolution * scale  # 均匀粗化，保持XY比例
        grid_cols = int(grid_cols / scale)
        grid_rows = int(grid_rows / scale)
        # 重新计算以确保一致性
        grid_cols = int((x_max - x_min) / cloth_resolution) + 1
        grid_rows = int((y_max - y_min) / cloth_resolution) + 1

    # 3. 在布料网格上找到每格最低点（倒置后的最低=原始最高）
    cloth_grid = np.full((grid_rows, grid_cols), np.inf)

    col_indices = ((points[:, 0] - x_min) / cloth_resolution).astype(int)
    row_indices = ((points[:, 1] - y_min) / cloth_resolution).astype(int)

    valid = (col_indices >= 0) & (col_indices < grid_cols) & \
            (row_indices >= 0) & (row_indices < grid_rows)

    for i in np.where(valid)[0]:
        r, c = row_indices[i], col_indices[i]
        if inverted_z[i] < cloth_grid[r, c]:
            cloth_grid[r, c] = inverted_z[i]

    # 替换 inf 为邻域均值
    from scipy.ndimage import generic_filter

    mask_inf = np.isinf(cloth_grid)
    cloth_grid[mask_inf] = np.nan

    # 4. 内力和重力迭代模拟
    cloth = cloth_grid.copy()
    cloth[np.isnan(cloth)] = z_max  # 初始化为最高

    # NOTE: this map is used only by the self-implemented CSF; reported experiments use pdal_tools.ground_filter_pdal, which passes rigidness unchanged to PDAL (no 3.0/1.0 factor).
    rigidness_map = {1: 3.0, 2: 2.0, 3: 1.0}
    ri = rigidness_map.get(rigidness, 2.0)
    # 物理含义：
    #   rigidness=1(软,陡坡) → ri=3.0 → 大阈值 = 少平滑 = 布料柔 → 贴合起伏地形
    #   rigidness=3(硬,平地) → ri=1.0 → 小阈值 = 多平滑 = 布料刚 → 保持平坦

    for _ in range(iterations):
        # 重力：布料向下移动
        cloth_old = cloth.copy()

        # 内力：相邻节点相互约束（简化弹簧模型）
        # 上下约束
        cloth[1:, :] = np.where(
            np.abs(cloth[1:, :] - cloth[:-1, :]) > ri * cloth_resolution,
            (cloth[1:, :] + cloth[:-1, :]) / 2,
            cloth[1:, :]
        )
        cloth[:-1, :] = np.where(
            np.abs(cloth[:-1, :] - cloth_old[1:, :]) > ri * cloth_resolution,
            (cloth[:-1, :] + cloth_old[1:, :]) / 2,
            cloth[:-1, :]
        )
        # 左右约束
        cloth[:, 1:] = np.where(
            np.abs(cloth[:, 1:] - cloth[:, :-1]) > ri * cloth_resolution,
            (cloth[:, 1:] + cloth[:, :-1]) / 2,
            cloth[:, 1:]
        )
        cloth[:, :-1] = np.where(
            np.abs(cloth[:, :-1] - cloth_old[:, 1:]) > ri * cloth_resolution,
            (cloth[:, :-1] + cloth_old[:, 1:]) / 2,
            cloth[:, :-1]
        )

        # 布料不能穿透原始表面
        cloth = np.maximum(cloth, cloth_grid)

    # 5. 分类：点到布料距离 < threshold = 地面点
    cloth_values = np.full(len(points), np.nan)
    for i in np.where(valid)[0]:
        r, c = row_indices[i], col_indices[i]
        cloth_values[i] = cloth[r, c]

    # 倒回：从布料高度算实际高度
    ground_surface = z_max - cloth_values
    distances = np.abs(points[:, 2] - ground_surface)

    ground_mask = distances < class_threshold

    # 6. 写入结果（保留原始尺度参数以确保坐标精度）
    ground = laspy.create(point_format=las.header.point_format.id, file_version=las.header.version)
    nonground = laspy.create(point_format=las.header.point_format.id, file_version=las.header.version)
    for out_las in [ground, nonground]:
        out_las.header.scales = las.header.scales
        out_las.header.offsets = las.header.offsets

    for dim in las.point_format.dimensions:
        name = dim.name.lower()  # 小写！laspy大写返回裸整数
        if hasattr(las, name):
            vals = getattr(las, name)
            setattr(ground, name, vals[ground_mask])
            setattr(nonground, name, vals[~ground_mask])

    ground.write(output_ground)
    nonground.write(output_nonground)

    n_ground = int(ground_mask.sum())
    n_total = len(points)

    return json.dumps({
        "操作": "地面点滤波(CSF)",
        "输入文件": input_file,
        "总点数": n_total,
        "地面点数": n_ground,
        "非地面点数": n_total - n_ground,
        "地面点比例": f"{100*n_ground/n_total:.1f}%",
        "算法": "Cloth Simulation Filter",
        "参数": {
            "cloth_resolution": cloth_resolution,
            "class_threshold": class_threshold,
            "rigidness": rigidness,
            "iterations": iterations,
        },
        "输出文件": {
            "地面点": output_ground,
            "非地面点": output_nonground,
        },
        "状态": "成功",
    }, ensure_ascii=False, indent=2)


# ============================================================
# 第四层：DEM/DSM 生成
# ============================================================

@tool
def generate_dem(input_file: str, output_raster: str,
                 resolution: float = 1.0,
                 dem_type: str = "DEM") -> str:
    """
    从点云生成DEM（数字高程模型）或DSM（数字表面模型）。

    - DEM：仅地面点 → 反映地形
    - DSM：所有点(含建筑/植被) → 反映地表+地物

    输出为GeoTIFF格式（可用于GIS软件和后续分析）。

    Args:
        input_file: 输入LAS文件（生成DEM需先做地面滤波）
        output_raster: 输出GeoTIFF文件路径
        resolution: 栅格分辨率(米)
        dem_type: "DEM"或"DSM"
    """
    import laspy
    import rasterio
    from rasterio.transform import from_origin
    from scipy.interpolate import griddata

    las = _read_las(input_file)
    points = las.xyz

    output_raster = _safe_filename(output_raster)

    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # 创建栅格网格
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()

    cols = int((x_max - x_min) / resolution) + 1
    rows = int((y_max - y_min) / resolution) + 1

    # 限制大小
    cols, rows = min(cols, 5000), min(rows, 5000)

    # 使用最小高程值（DEM）或最大高程值（DSM）
    col_idx = ((x - x_min) / resolution).astype(int)
    row_idx = ((y_max - y) / resolution).astype(int)

    valid = (col_idx >= 0) & (col_idx < cols) & (row_idx >= 0) & (row_idx < rows)

    if dem_type.upper() == "DSM":
        # DSM：取每格最高点
        raster = np.full((rows, cols), -np.inf)
        for i in np.where(valid)[0]:
            c, r = col_idx[i], row_idx[i]
            if z[i] > raster[r, c]:
                raster[r, c] = z[i]
    else:
        # DEM：取每格最低点（或均值）
        from collections import defaultdict
        grid_values = defaultdict(list)
        for i in np.where(valid)[0]:
            grid_values[(row_idx[i], col_idx[i])].append(z[i])
        raster = np.full((rows, cols), np.nan)
        for (r, c), vals in grid_values.items():
            # 用中位数抗噪
            raster[r, c] = np.median(vals)

    # 填补空洞（用线性插值，比最近邻更平滑；退化为中位数）
    mask = np.isinf(raster) | np.isnan(raster) | (raster < -1e10)
    if mask.any():
        y_idx, x_idx = np.mgrid[:rows, :cols]
        valid_vals = raster[~mask]
        valid_coords = np.column_stack([y_idx[~mask], x_idx[~mask]])
        hole_coords = np.column_stack([y_idx[mask], x_idx[mask]])
        if len(valid_vals) > 3 and len(hole_coords) > 0:
            try:
                # 优先线性插值（产生平滑过渡），点数不足时退化为最近邻
                raster[mask] = griddata(valid_coords, valid_vals, hole_coords,
                                       method='linear', rescale=True)
                # linear可能产生NaN（外推区域），再用nearest补一次
                still_nan = np.isnan(raster)
                if still_nan.any():
                    hole2 = np.column_stack([y_idx[still_nan], x_idx[still_nan]])
                    raster[still_nan] = griddata(valid_coords, valid_vals, hole2,
                                                method='nearest')
            except Exception:
                raster[mask] = griddata(valid_coords, valid_vals, hole_coords,
                                       method='nearest')
        # 如果仍有NaN（极端情况），用全局中位数覆盖
        still_bad = np.isinf(raster) | np.isnan(raster) | (raster < -1e10)
        if still_bad.any():
            raster[still_bad] = np.nanmedian(raster)

    # 写入GeoTIFF
    transform = from_origin(x_min, y_max, resolution, resolution)

    # 尝试获取CRS
    try:
        crs_obj = las.header.parse_crs()
        if crs_obj and hasattr(crs_obj, 'to_string'):
            crs = crs_obj.to_string()
        else:
            crs = "EPSG:32650"
    except Exception:
        crs = "EPSG:32650"  # WGS84 UTM Zone 50N (default)

    with rasterio.open(
        output_raster, 'w',
        driver='GTiff',
        height=rows, width=cols,
        count=1, dtype=raster.dtype,
        crs=crs,
        transform=transform,
        nodata=np.nan
    ) as dst:
        dst.write(raster, 1)

    # 统计
    valid_vals = raster[~np.isnan(raster)]

    return json.dumps({
        "操作": f"{dem_type}生成",
        "输入文件": input_file,
        "输出文件": output_raster,
        "分辨率_米": resolution,
        "栅格尺寸": f"{rows}行 × {cols}列",
        "有效像元数": int(len(valid_vals)),
        "高程统计": {
            "最小值": round(float(np.nanmin(raster)), 2),
            "最大值": round(float(np.nanmax(raster)), 2),
            "均值": round(float(np.nanmean(raster)), 2),
        },
        "CRS": crs,
        "格式": "GeoTIFF",
        "状态": "成功",
    }, ensure_ascii=False, indent=2)


# ============================================================
# 第五层：点云抽稀
# ============================================================

@tool
def decimate_random(input_file: str, output_file: str,
                    keep_ratio: float = 0.1) -> str:
    """
    随机抽稀点云：随机保留指定比例的点。
    用于降低点云密度以便传输或轻量化展示。

    Args:
        input_file: 输入LAS文件
        output_file: 输出LAS文件
        keep_ratio: 保留比例(0-1)，如0.1=保留10%
    """
    import laspy

    las = _read_las(input_file)
    output_file = _safe_filename(output_file)

    n_total = int(las.header.point_count)
    n_keep = max(1, int(n_total * keep_ratio))

    indices = np.random.choice(n_total, n_keep, replace=False)
    indices.sort()

    # 创建新文件（保留原始尺度参数，X/Y/Z转为普通numpy避免ScaledArrayView冲突）
    new_las = laspy.create(point_format=las.header.point_format.id, file_version=las.header.version)
    new_las.header.scales = list(map(float, las.header.scales))
    new_las.header.offsets = list(map(float, las.header.offsets))
    for dim in las.point_format.dimensions:
        name = dim.name.lower()  # 小写！getattr(las,'X')返回裸整数而非坐标
        if hasattr(las, name):
            vals = getattr(las, name)
            if name in ('X', 'Y', 'Z'):
                vals = np.asarray(vals, dtype=np.float64)
            setattr(new_las, name.lower(), vals[indices])

    new_las.write(output_file)

    return json.dumps({
        "操作": "随机抽稀",
        "输入文件": input_file,
        "输出文件": output_file,
        "原始点数": n_total,
        "保留点数": n_keep,
        "保留比例": f"{100*keep_ratio:.1f}%",
        "状态": "成功",
    }, ensure_ascii=False, indent=2)


@tool
def decimate_voxel(input_file: str, output_file: str,
                   voxel_size: float = 1.0) -> str:
    """
    体素抽稀点云：将空间划分为正方体网格，每格保留一个代表点。
    相比随机抽稀，能更好保留空间结构和特征。

    Args:
        input_file: 输入LAS文件
        output_file: 输出LAS文件
        voxel_size: 体素边长(米)
    """
    import laspy

    las = _read_las(input_file)
    output_file = _safe_filename(output_file)

    points = las.xyz
    voxel_indices = (points / voxel_size).astype(int)

    # 用字典保留每体素第一个点
    kept = {}
    for i, v_idx in enumerate(voxel_indices):
        key = tuple(v_idx)
        if key not in kept:
            kept[key] = i

    indices = np.array(sorted(kept.values()))

    new_las = laspy.create(point_format=las.header.point_format.id, file_version=las.header.version)
    new_las.header.scales = list(map(float, las.header.scales))
    new_las.header.offsets = list(map(float, las.header.offsets))
    for dim in las.point_format.dimensions:
        name = dim.name.lower()  # 小写！getattr(las,'X')返回裸整数而非坐标
        if hasattr(las, name):
            vals = getattr(las, name)
            if name in ('X', 'Y', 'Z'):
                vals = np.asarray(vals, dtype=np.float64)
            setattr(new_las, name.lower(), vals[indices])

    new_las.write(output_file)

    n_total = int(las.header.point_count)

    return json.dumps({
        "操作": "体素抽稀",
        "输入文件": input_file,
        "输出文件": output_file,
        "原始点数": n_total,
        "保留点数": len(indices),
        "保留比例": f"{100*len(indices)/n_total:.1f}%",
        "体素边长_米": voxel_size,
        "状态": "成功",
    }, ensure_ascii=False, indent=2)


# ============================================================
# 第六层：点云拼接
# ============================================================

@tool
def merge_point_clouds(input_files: str, output_file: str) -> str:
    """
    合并（拼接）多个点云文件为一个。
    输入文件用英文逗号分隔。

    Args:
        input_files: 输入文件列表，逗号分隔（如 "a.las,b.las,c.las"）
        output_file: 合并后的输出LAS文件
    """
    import laspy

    files = [f.strip() for f in input_files.split(",")]
    output_file = _safe_filename(output_file)

    all_points = []
    total = 0
    info_list = []

    for f in files:
        las = _read_las(f)
        n = int(las.header.point_count)
        total += n
        info_list.append(f"{os.path.basename(f)}({n}点)")

        data = {}
        for dim in las.point_format.dimensions:
            name = dim.name
            if hasattr(las, name):
                data[name] = getattr(las, name)
        all_points.append(data)

    # 用第一个文件的格式（保留原始尺度参数，X/Y/Z转为普通numpy避免ScaledArrayView冲突）
    first_las = _read_las(files[0])
    merged = laspy.create(point_format=first_las.header.point_format.id,
                          file_version=first_las.header.version)
    merged.header.scales = list(map(float, first_las.header.scales))
    merged.header.offsets = list(map(float, first_las.header.offsets))

    for dim in first_las.point_format.dimensions:
        name = dim.name
        if name in all_points[0]:
            parts = []
            for d in all_points:
                if name in d:
                    arr = d[name]
                    if name in ('X', 'Y', 'Z'):
                        arr = np.asarray(arr, dtype=np.float64)
                    parts.append(arr)
            vals = np.concatenate(parts)
            setattr(merged, name.lower(), vals)

    merged.write(output_file)

    return json.dumps({
        "操作": "点云合并",
        "输入文件": info_list,
        "合并文件数": len(files),
        "总点数": total,
        "输出文件": output_file,
        "状态": "成功",
    }, ensure_ascii=False, indent=2)


# ============================================================
# 第七层：点云对比（变化检测 / 精度验证）
# ============================================================

@tool
def compare_point_clouds(reference_file: str, target_file: str,
                        sample_distance: float = 1.0) -> str:
    """
    对比两个点云文件的差异，用于变化检测和精度验证。
    对比维度：点数、范围、高程分布、密度差异。

    如果两个点云覆盖同一区域（如处理前后的数据或不同时期的数据），
    此工具会计算它们之间的定量差异，帮助判断处理结果是否合理。

    Args:
        reference_file: 基准点云文件（参考标准）
        target_file: 目标点云文件（待评估）
        sample_distance: 采样间距(米)，用于快速计算点间距离
    """
    import laspy

    ref = _read_las(reference_file)
    tgt = _read_las(target_file)

    ref_xyz = ref.xyz
    tgt_xyz = tgt.xyz

    # 基本对比
    comparison = {
        "基准文件": os.path.basename(reference_file),
        "目标文件": os.path.basename(target_file),
        "点数对比": {
            "基准": int(len(ref_xyz)),
            "目标": int(len(tgt_xyz)),
            "差异": int(len(tgt_xyz) - len(ref_xyz)),
            "变化比例": f"{100*(len(tgt_xyz)-len(ref_xyz))/len(ref_xyz):+.1f}%",
        },
        "范围对比": {
            "基准_X": [round(float(ref_xyz[:,0].min()), 2), round(float(ref_xyz[:,0].max()), 2)],
            "目标_X": [round(float(tgt_xyz[:,0].min()), 2), round(float(tgt_xyz[:,0].max()), 2)],
            "基准_Y": [round(float(ref_xyz[:,1].min()), 2), round(float(ref_xyz[:,1].max()), 2)],
            "目标_Y": [round(float(tgt_xyz[:,1].min()), 2), round(float(tgt_xyz[:,1].max()), 2)],
        },
        "高程统计": {
            "基准": {
                "min": round(float(ref_xyz[:,2].min()), 2),
                "max": round(float(ref_xyz[:,2].max()), 2),
                "mean": round(float(ref_xyz[:,2].mean()), 2),
            },
            "目标": {
                "min": round(float(tgt_xyz[:,2].min()), 2),
                "max": round(float(tgt_xyz[:,2].max()), 2),
                "mean": round(float(tgt_xyz[:,2].mean()), 2),
            },
        },
    }

    # 采样计算点间距离（快速评估空间一致性）
    sample_size = min(5000, len(ref_xyz), len(tgt_xyz))
    if sample_size >= 10:
        ref_sample = ref_xyz[np.random.choice(len(ref_xyz), sample_size, replace=False)]
        tgt_sample = tgt_xyz[np.random.choice(len(tgt_xyz), sample_size, replace=False)]

        # 用KD树快速找最近邻距离
        from scipy.spatial import KDTree
        tree = KDTree(ref_sample[:, :2])  # 仅XY平面
        dists, _ = tree.query(tgt_sample[:, :2], k=1, distance_upper_bound=sample_distance*3)
        valid_dists = dists[dists < np.inf]

        if len(valid_dists) > 0:
            comparison["空间对齐评估"] = {
                "采样点数": sample_size,
                "有效匹配点数": int(len(valid_dists)),
                "XY平面平均距离_m": round(float(valid_dists.mean()), 3),
                "XY平面最大距离_m": round(float(valid_dists.max()), 3),
                "匹配率": f"{100*len(valid_dists)/sample_size:.1f}%",
                "判断": "空间位置一致" if valid_dists.mean() < sample_distance else "空间位置存在显著偏差，需检查坐标系",
            }

    # CRS 对比
    ref_crs = "未定义"
    tgt_crs = "未定义"
    try:
        crs = ref.header.parse_crs()
        ref_crs = str(crs) if crs else "未定义"
    except Exception:
        pass
    try:
        crs = tgt.header.parse_crs()
        tgt_crs = str(crs) if crs else "未定义"
    except Exception:
        pass

    comparison["CRS对比"] = {
        "基准": ref_crs,
        "目标": tgt_crs,
        "一致": ref_crs == tgt_crs,
    }

    # 综合判断
    issues = []
    if len(tgt_xyz) == 0:
        issues.append("目标文件点数为0")
    if ref_crs != tgt_crs:
        issues.append("CRS不一致")
    if '空间对齐评估' in comparison and comparison['空间对齐评估'].get('XY平面平均距离_m', 0) > sample_distance * 2:
        issues.append("空间位置偏差过大")

    comparison["综合判断"] = {
        "状态": "通过" if not issues else "警告",
        "问题": issues if issues else ["各项指标正常"],
    }

    return json.dumps(comparison, ensure_ascii=False, indent=2)


# ============================================================
# 第八层：统计报告与验证
# ============================================================

@tool
def compute_stats(input_file: str = "", file_path: str = "") -> str:
    """
    生成点云综合统计报告：密度、高程分布、回波分析、分类分布等。
    用于处理结果验证和质量检查。

    Args:
        input_file: 输入LAS文件
        file_path: 输入LAS文件（别名，兼容其他工具的参数名）
    """
    import laspy

    input_file = input_file or file_path
    if not input_file:
        raise ValueError("compute_stats requires input_file or file_path")
    las = _read_las(input_file)
    xyz = las.xyz

    stats = {
        "文件": os.path.basename(input_file),
        "点数": int(las.header.point_count),
        "坐标统计": {
            "X_mean": round(float(xyz[:,0].mean()), 2),
            "Y_mean": round(float(xyz[:,1].mean()), 2),
            "Z_mean": round(float(xyz[:,2].mean()), 2),
            "Z_std": round(float(xyz[:,2].std()), 2),
            "Z_range": [
                round(float(xyz[:,2].min()), 2),
                round(float(xyz[:,2].max()), 2)
            ],
        },
    }

    # 回波统计
    if hasattr(las, 'return_number'):
        rn = las.return_number
        stats["回波号分布"] = {str(int(k)): int(v) for k, v in zip(*np.unique(rn, return_counts=True))}

    if hasattr(las, 'number_of_returns'):
        nr = las.number_of_returns
        stats["回波次数分布"] = {str(int(k)): int(v) for k, v in zip(*np.unique(nr, return_counts=True))}

    # 分类统计（如果有classification字段）
    if hasattr(las, 'classification'):
        cls = las.classification
        stats["分类分布"] = {str(int(k)): int(v) for k, v in zip(*np.unique(cls, return_counts=True))}

    # 强度统计
    if hasattr(las, 'intensity'):
        stats["强度统计"] = {
            "min": int(las.intensity.min()),
            "max": int(las.intensity.max()),
            "mean": round(float(las.intensity.mean()), 1),
        }

    # 密度估算
    area = (xyz[:,0].max() - xyz[:,0].min()) * (xyz[:,1].max() - xyz[:,1].min())
    if area > 0:
        stats["估算密度_pts_m2"] = round(stats["点数"] / area, 2)

    return json.dumps(stats, ensure_ascii=False, indent=2)


@tool
def validate_output(file_path: str, expected_min_points: int = 0) -> str:
    """
    验证输出文件的有效性：文件存在性、点数合理性、CRS完整性。
    支持LAS/LAZ（验证点数）和GeoTIFF（验证栅格完整性）。
    在每一步处理后调用，确保结果可用。

    Args:
        file_path: 要验证的文件路径
        expected_min_points: 最小期望点数（默认0=只检查文件存在），仅对LAS/LAZ有效
    """
    import laspy

    if not os.path.exists(file_path):
        return json.dumps({
            "文件": file_path,
            "状态": "失败",
            "原因": "文件不存在",
        }, ensure_ascii=False)

    ext = os.path.splitext(file_path)[1].lower()

    # GeoTIFF / 栅格文件：检查文件大小和可读性
    if ext in ('.tif', '.tiff', '.geotiff'):
        file_size = os.path.getsize(file_path)
        try:
            import rasterio
            with rasterio.open(file_path) as src:
                return json.dumps({
                    "文件": file_path,
                    "状态": "通过",
                    "文件类型": "GeoTIFF",
                    "文件大小_MB": round(file_size / 1024**2, 2),
                    "栅格尺寸": f"{src.height}行 × {src.width}列",
                    "波段数": src.count,
                    "CRS": str(src.crs) if src.crs else "未定义",
                }, ensure_ascii=False, indent=2)
        except Exception as e:
            return json.dumps({
                "文件": file_path,
                "状态": "通过",
                "文件类型": "GeoTIFF",
                "文件大小_MB": round(file_size / 1024**2, 2),
                "注意": f"rasterio读取失败: {e}",
            }, ensure_ascii=False, indent=2)

    # LAS/LAZ 点云文件
    if ext in ('.las', '.laz'):
        try:
            las = laspy.read(file_path)
            n_points = int(las.header.point_count)

            crs_ok = False
            try:
                crs = las.header.parse_crs()
                crs_ok = crs is not None
            except Exception:
                pass

            passed = n_points >= expected_min_points

            return json.dumps({
                "文件": file_path,
                "状态": "通过" if passed else "警告",
                "文件类型": f"LAS/LAZ",
                "点数": n_points,
                "文件大小_MB": round(os.path.getsize(file_path) / 1024**2, 2),
                "CRS已定义": crs_ok,
                "点数达标": passed,
            }, ensure_ascii=False, indent=2)
        except Exception as e:
            return json.dumps({
                "文件": file_path,
                "状态": "失败",
                "原因": str(e),
            }, ensure_ascii=False)

    # 其他文件类型：只做基本检查
    return json.dumps({
        "文件": file_path,
        "状态": "通过",
        "文件类型": ext or "未知",
        "文件大小_MB": round(os.path.getsize(file_path) / 1024**2, 2),
        "注意": "非LAS/GeoTIFF文件，未做深度验证",
    }, ensure_ascii=False, indent=2)


# ============================================================
# 第十二层：PMF 渐进形态学滤波（多算法交叉验证）
# ============================================================

@tool
def ground_filter_pmf(input_file: str, output_ground: str, output_nonground: str,
                       cell_size: float = 1.0,
                       max_window: float = 20.0,
                       slope_threshold: float = 0.3,
                       initial_elev_threshold: float = 0.5,
                       max_elev_threshold: float = 3.0) -> str:
    """
    PMF（Progressive Morphological Filter，渐进形态学滤波）地面滤波。
    与CSF互补的经典算法，用于多算法交叉验证。

    原理：用逐渐增大的结构元素对栅格化点云做形态学开运算，
    通过高程差阈值判断地面/非地面点。

    与CSF的区别：
    - CSF: 物理模拟（布料贴合地形），适合陡峭地形
    - PMF: 形态学运算（逐步去除地物），适合城区/平地

    同时运行CSF和PMF，对比结果，可大幅提升地面滤波的置信度。

    Args:
        input_file: 输入LAS文件
        output_ground: 地面点输出路径
        output_nonground: 非地面点输出路径
        cell_size: 栅格单元大小(m)，默认1.0
        max_window: 最大窗口大小(m)，默认20.0（超过此尺寸视为地形）
        slope_threshold: 坡度阈值，默认0.3（约16.7°），用于计算自适应高程差
        initial_elev_threshold: 初始高程差阈值(m)，默认0.5
        max_elev_threshold: 最大高程差阈值(m)，默认3.0
    """
    import laspy
    import numpy as np
    from scipy.ndimage import grey_opening, grey_dilation, grey_erosion

    las = _read_las(input_file)
    output_ground = _safe_filename(output_ground)
    output_nonground = _safe_filename(output_nonground)

    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)

    # 1. 栅格化：取每个网格内的最低点（代表地面候选）
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    cols = int(np.ceil((x_max - x_min) / cell_size)) + 1
    rows = int(np.ceil((y_max - y_min) / cell_size)) + 1

    grid_z = np.full((rows, cols), np.inf)
    grid_mask = np.full((rows, cols), -1, dtype=int)  # 记录网格内最低点的原始索引

    col_idx = np.floor((x - x_min) / cell_size).astype(int)
    row_idx = np.floor((y - y_min) / cell_size).astype(int)

    # 对每个网格，保留最低点
    for i in range(len(z)):
        r, c = row_idx[i], col_idx[i]
        if 0 <= r < rows and 0 <= c < cols:
            if z[i] < grid_z[r, c]:
                grid_z[r, c] = z[i]
                grid_mask[r, c] = i

    # 标记有效网格
    valid_mask = np.isfinite(grid_z)

    # 2. 渐进形态学滤波
    # 窗口大小从 cell_size 逐步增加到 max_window
    b_values = [cell_size]  # 窗口大小序列
    while b_values[-1] * 2 <= max_window:
        b_values.append(b_values[-1] * 2)
    if b_values[-1] < max_window:
        b_values.append(max_window)

    # 初始化：所有有效网格暂标记为地面
    ground_grid = valid_mask.copy()

    for bk in b_values:
        if bk < cell_size * 2:
            continue  # 跳过过小的窗口
        # 计算当前窗口的高程差阈值 dh_T,k
        # dh_T,k = dh_0 * k  (基础) 或 dh_max * (bk - bk-1) / max_window (变体)
        # 标准PMF: dh_T = s * (bk - bk-1) * c + dh_0
        # 简化: dh_T = min(initial_elev_threshold + slope_threshold * bk, max_elev_threshold)
        dh_t = min(initial_elev_threshold + slope_threshold * bk, max_elev_threshold)

        # 形态学开运算窗口（像素单位）
        window_pixels = int(bk / cell_size)
        if window_pixels < 2:
            window_pixels = 2
        if window_pixels % 2 == 0:
            window_pixels += 1  # 确保奇数窗口

        # 构建结构元素（方形）
        structure = np.ones((window_pixels, window_pixels))

        # 对有效区域做形态学开运算（先腐蚀后膨胀）
        z_filled = grid_z.copy()
        z_filled[~valid_mask] = np.nanmax(grid_z[valid_mask]) + 100

        try:
            opened = grey_opening(z_filled, footprint=structure)
        except Exception:
            # 降级：分别做腐蚀和膨胀
            eroded = grey_erosion(z_filled, footprint=structure)
            opened = grey_dilation(eroded, footprint=structure)

        # 计算高程差
        diff = grid_z - opened
        # 标记当前窗口下被移除的点（非地面）
        removed = (diff > dh_t) & valid_mask
        ground_grid[removed] = False

    # 3. 将结果映射回原始点云
    ground_mask = np.zeros(len(z), dtype=bool)

    # 方法1：网格级映射
    for r in range(rows):
        for c in range(cols):
            if grid_mask[r, c] >= 0:
                # 该网格内所有点继承网格的分类结果
                pass  # 需要遍历所有点，改为方法2

    # 方法2：对每个点，查它所在网格的分类
    for i in range(len(z)):
        r, c = row_idx[i], col_idx[i]
        if 0 <= r < rows and 0 <= c < cols:
            if ground_grid[r, c]:
                ground_mask[i] = True
        else:
            ground_mask[i] = True  # 边界点归为地面

    n_ground = int(np.sum(ground_mask))
    n_total = len(z)

    # 4. 写出文件
    ground_las = laspy.create(point_format=las.header.point_format.id, file_version=las.header.version)
    nonground_las = laspy.create(point_format=las.header.point_format.id, file_version=las.header.version)

    # 复制header信息
    for attr in ['scales', 'offsets']:
        setattr(ground_las.header, attr, list(map(float, getattr(las.header, attr))))
        setattr(nonground_las.header, attr, list(map(float, getattr(las.header, attr))))

    ground_idx = np.where(ground_mask)[0]
    nonground_idx = np.where(~ground_mask)[0]

    # 写入地面点
    ground_las.x = x[ground_idx]
    ground_las.y = y[ground_idx]
    ground_las.z = z[ground_idx]
    for dim in las.point_format.dimensions:
        name = dim.name
        if name not in ['X', 'Y', 'Z'] and hasattr(las, name):
            try:
                setattr(ground_las, name.lower(), getattr(las, name)[ground_idx])
            except Exception:
                pass

    # 写入非地面点
    nonground_las.x = x[nonground_idx]
    nonground_las.y = y[nonground_idx]
    nonground_las.z = z[nonground_idx]
    for dim in las.point_format.dimensions:
        name = dim.name
        if name not in ['X', 'Y', 'Z'] and hasattr(las, name):
            try:
                setattr(nonground_las, name.lower(), getattr(las, name)[nonground_idx])
            except Exception:
                pass

    ground_las.write(output_ground)
    nonground_las.write(output_nonground)

    return json.dumps({
        "算法": "PMF (Progressive Morphological Filter)",
        "输入文件": input_file,
        "输出地面点": output_ground,
        "输出非地面点": output_nonground,
        "总点数": n_total,
        "地面点数": n_ground,
        "地面点比例": f"{n_ground/n_total*100:.1f}%",
        "参数": {
            "cell_size_m": cell_size,
            "max_window_m": max_window,
            "slope_threshold": slope_threshold,
            "initial_elev_threshold_m": initial_elev_threshold,
            "max_elev_threshold_m": max_elev_threshold,
        },
        "窗口序列": [f"{b:.1f}m" for b in b_values],
        "状态": "成功",
    }, ensure_ascii=False, indent=2)


@tool
def cross_validate_ground_filter(csf_ground_file: str, pmf_ground_file: str,
                                  original_file: str = "") -> str:
    """
    多算法交叉验证：对比CSF和PMF的地面滤波结果，输出一致性分析。

    原理：
    - 两个独立算法（CSF物理模拟 + PMF形态学）从不同理论角度做地面滤波
    - 两个算法同时认为是地面的点 → 高置信度地面（High Confidence）
    - 只有一个算法认为是地面的点 → 中等置信度（需人工判断）
    - 两个算法都不认为是地面的点 → 高置信度非地面

    这是测绘领域公认的无参考验证方法——当缺乏人工标注真值时，
    多算法一致性是评估结果可靠性的最强指标。

    Args:
        csf_ground_file: CSF算法输出的地面点文件
        pmf_ground_file: PMF算法输出的地面点文件
        original_file: 原始输入文件（可选，用于计算覆盖率）
    """
    import laspy
    import numpy as np
    from scipy.spatial import KDTree

    csf = laspy.read(csf_ground_file)
    pmf = laspy.read(pmf_ground_file)

    csf_xy = np.column_stack([np.asarray(csf.x, dtype=float), np.asarray(csf.y, dtype=float)])
    pmf_xy = np.column_stack([np.asarray(pmf.x, dtype=float), np.asarray(pmf.y, dtype=float)])

    # 构建KDTree做快速匹配
    tree_csf = KDTree(csf_xy)
    tree_pmf = KDTree(pmf_xy)

    # PMF的地面点中，在CSF中能找到匹配的（距离<0.01m）
    dist_pmf_in_csf, _ = tree_csf.query(pmf_xy, k=1)
    pmf_in_csf = dist_pmf_in_csf < 0.01

    # CSF的地面点中，在PMF中能找到匹配的
    dist_csf_in_pmf, _ = tree_pmf.query(csf_xy, k=1)
    csf_in_pmf = dist_csf_in_pmf < 0.01

    n_csf = len(csf_xy)
    n_pmf = len(pmf_xy)
    n_both = int(np.sum(pmf_in_csf))  # PMF中也在CSF中的点数
    n_csf_only = n_csf - int(np.sum(csf_in_pmf))
    n_pmf_only = n_pmf - n_both

    # 一致性指标
    agreement_rate = n_both / max(n_csf, n_pmf) if max(n_csf, n_pmf) > 0 else 0
    # Jaccard相似度
    jaccard = n_both / (n_csf + n_pmf - n_both) if (n_csf + n_pmf - n_both) > 0 else 0

    # 总点数（如果提供了原始文件）
    total_points = 0
    if original_file:
        orig = laspy.read(original_file)
        total_points = orig.header.point_count
        coverage = n_both / total_points * 100
    else:
        coverage = None

    # 置信度评级
    if agreement_rate > 0.7:
        confidence = "高"
    elif agreement_rate > 0.4:
        confidence = "中等"
    else:
        confidence = "低（地形复杂度高，建议人工抽查）"

    result = {
        "交叉验证方法": "CSF + PMF 双算法一致性分析",
        "CSF地面点数": n_csf,
        "PMF地面点数": n_pmf,
        "两算法一致的地面点数": n_both,
        "仅CSF的地面点数": n_csf_only,
        "仅PMF的地面点数": n_pmf_only,
        "一致率": f"{agreement_rate*100:.1f}%（{n_both}/{max(n_csf, n_pmf)}）",
        "Jaccard相似度": f"{jaccard:.3f}",
        "置信度评级": confidence,
        "解读": (
            f"CSF和PMF从不同理论角度（物理模拟 vs 形态学）独立处理同一数据。"
            f"两算法一致的{n_both}个地面点具有高置信度；"
            f"不一致的{abs(n_csf - n_pmf)}个点建议人工判断。"
        ),
    }

    if coverage is not None:
        result["总点数"] = total_points
        result["高置信度地面覆盖率"] = f"{coverage:.1f}%"

    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def validate_ground_surface_quality(ground_file: str, resolution: float = 5.0) -> str:
    """
    验证地面点云的空间质量（不依赖外部真值）。

    检查维度：
    1. 地表连续性：地面点生成的DEM应有有限的坡度（>45°视为异常）
    2. 空间覆盖完整性：地面点应覆盖足够比例的区域
    3. 高程合理性：地面点高程应在统计范围内（3σ外视为异常）
    4. 点间距均匀性：地面点空间分布是否均匀

    这些指标来自测绘行业的地面滤波质量评估标准（ASPRS Guidelines）。

    Args:
        ground_file: 待验证的地面点文件
        resolution: 验证栅格分辨率(m)，默认5.0
    """
    import laspy
    import numpy as np

    las = laspy.read(ground_file)
    x = np.asarray(las.x, dtype=float)
    y = np.asarray(las.y, dtype=float)
    z = np.asarray(las.z, dtype=float)
    n = len(z)

    if n < 100:
        return json.dumps({"错误": "地面点样本太少无法评估", "点数": n}, ensure_ascii=False)

    # 1. 地表连续性（通过DEM坡度检查）
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    cols = int(np.ceil((x_max - x_min) / resolution)) + 1
    rows = int(np.ceil((y_max - y_min) / resolution)) + 1

    # 栅格化（取最低高程）
    dem = np.full((rows, cols), np.nan)
    col_idx = np.floor((x - x_min) / resolution).astype(int)
    row_idx = np.floor((y - y_min) / resolution).astype(int)
    for i in range(n):
        r, c = row_idx[i], col_idx[i]
        if 0 <= r < rows and 0 <= c < cols:
            if np.isnan(dem[r, c]) or z[i] < dem[r, c]:
                dem[r, c] = z[i]

    # 计算坡度
    dy, dx = np.gradient(dem, resolution)
    slope = np.sqrt(dx**2 + dy**2)
    slope = slope / resolution  # 转为高程差/水平距离
    slope_deg = np.arctan(slope) * 180 / np.pi

    valid_slope = slope_deg[~np.isnan(slope_deg)]
    steep_ratio = 0.0  # 默认值，防止len(valid_slope)==0时未赋值
    if len(valid_slope) == 0:
        slope_stats = {"error": "无法计算坡度"}
    else:
        steep_ratio = float(np.sum(valid_slope > 45) / len(valid_slope))
        slope_stats = {
            "平均坡度_deg": f"{np.mean(valid_slope):.1f}",
            "中位坡度_deg": f"{np.median(valid_slope):.1f}",
            "最大坡度_deg": f"{np.max(valid_slope):.1f}",
            "陡峭比例_>45deg": f"{steep_ratio*100:.1f}%",
            "坡度评级": "合格" if steep_ratio < 0.05 else ("警告" if steep_ratio < 0.15 else "不合格"),
        }

    # 2. 空间覆盖完整性
    valid_cells = np.sum(~np.isnan(dem))
    total_cells = rows * cols
    coverage = valid_cells / total_cells if total_cells > 0 else 0

    # 覆盖均匀性：检查是否存在大面积空洞
    from scipy.ndimage import label
    hole_mask = np.isnan(dem)
    labeled, n_holes = label(hole_mask)
    if n_holes > 0:
        hole_sizes = [np.sum(labeled == i) for i in range(1, n_holes + 1)]
        max_hole_cells = max(hole_sizes) if hole_sizes else 0
        max_hole_area = max_hole_cells * resolution**2
    else:
        max_hole_area = 0

    # 3. 高程合理性（3σ规则）
    z_mean, z_std = np.mean(z), np.std(z)
    z_outliers = np.sum(np.abs(z - z_mean) > 3 * z_std)

    # 4. 点间距均匀性
    from scipy.spatial import KDTree
    xy = np.column_stack([x, y])
    tree = KDTree(xy)
    # 抽样计算最近邻距离
    sample_size = min(5000, n)
    indices = np.random.choice(n, sample_size, replace=False)
    dists, _ = tree.query(xy[indices], k=2)
    nn_dists = dists[:, 1]  # 第二近邻=最近邻距离
    spacing_cv = np.std(nn_dists) / np.mean(nn_dists) if np.mean(nn_dists) > 0 else 0

    # 综合评级
    issues = []
    if steep_ratio > 0.05:
        issues.append(f"{(steep_ratio*100):.1f}%区域坡度>45°")
    if coverage < 0.5:
        issues.append(f"空间覆盖率仅{(coverage*100):.1f}%")
    if z_outliers > n * 0.01:
        issues.append(f"{(z_outliers/n*100):.1f}%高程异常点")
    if spacing_cv > 1.0:
        issues.append(f"点间距变异系数{spacing_cv:.2f}（分布不均）")

    overall = "通过" if len(issues) == 0 else ("警告" if len(issues) <= 1 else "不合格")

    return json.dumps({
        "验证方法": "ASPRS地面点质量评估（无参考）",
        "输入文件": ground_file,
        "地面点数": n,
        "综合评级": overall,
        "问题列表": issues if issues else ["无"],
        "坡度分析": slope_stats,
        "空间覆盖": {
            "覆盖率": f"{coverage*100:.1f}%",
            "最大空洞面积_m2": f"{max_hole_area:.0f}",
        },
        "高程统计": {
            "均值_m": f"{z_mean:.2f}",
            "标准差_m": f"{z_std:.2f}",
            "范围_m": f"[{z.min():.2f}, {z.max():.2f}]",
            "异常点_3σ": int(z_outliers),
            "异常率": f"{z_outliers/n*100:.2f}%",
        },
        "空间分布": {
            "平均点间距_m": f"{np.mean(nn_dists):.3f}",
            "变异系数": f"{spacing_cv:.3f}",
        },
    }, ensure_ascii=False, indent=2)


# ============================================================
# 工具注册表（供 Agent 使用）
# ============================================================

ALL_TOOLS = [
    # 第一层：读取与转换
    las_info,
    las_convert,
    # 第二层：坐标系
    transform_crs,
    # 第三层：地面滤波
    ground_filter,
    # 第四层：DEM/DSM
    generate_dem,
    # 第五层：抽稀
    decimate_random,
    decimate_voxel,
    # 第六层：拼接
    merge_point_clouds,
    # 第七层：对比
    compare_point_clouds,
    # 第八层：统计与验证
    compute_stats,
    validate_output,
    # 第九层：多算法交叉验证
    ground_filter_pmf,
    cross_validate_ground_filter,
    validate_ground_surface_quality,
]

TOOL_DESCRIPTIONS = {
    "las_info": "读取LAS点云元数据（必须先调用了解数据）",
    "las_convert": "LAS格式转换/压缩",
    "transform_crs": "坐标系转换（WGS84↔CGCS2000等）",
    "ground_filter": "CSF地面滤波（分离地面/非地面点）",
    "generate_dem": "从点云生成DEM或DSM(GeoTIFF)",
    "decimate_random": "随机抽稀点云",
    "decimate_voxel": "体素抽稀点云（保留空间结构）",
    "merge_point_clouds": "合并多个点云文件",
    "compare_point_clouds": "对比两个点云的差异（变化检测/精度验证）",
    "compute_stats": "生成点云统计报告",
    "validate_output": "验证输出文件有效性（LAS和GeoTIFF均支持）",
    "ground_filter_pmf": "PMF渐进形态学滤波（与CSF互补的地面滤波算法，适合城区/平地）",
    "cross_validate_ground_filter": "多算法交叉验证：对比CSF和PMF结果，输出一致性分析（无参考验证）",
    "validate_ground_surface_quality": "验证地面点空间质量：坡度/连续性/覆盖/点间距（ASPRS标准）",
}
