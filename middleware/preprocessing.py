"""
预处理管线 (Preprocessing Pipeline)
=================================
真实 LiDAR 点云在进入处理管线前，通常存在以下问题：
  - 空中噪点（飞鸟、尘埃、多路径反射）
  - 低密度区域（水面吸收、镜面反射）
  - 离群点（传感器噪声、拼接误差）
  - 密度不均匀（扫描重叠区 vs 边缘区）

本模块提供纯 Python/NumPy 实现的预处理工具，不依赖 PCL/PDAL，
确保在任意测绘工作站上可直接运行。

参考：
  - Rusu et al. "Towards 3D Point Cloud Based Object Maps" (SOR算法)
  - PDAL filters.outlier (statistical outlier removal)
  - ASPRS LAS Specification 1.4
"""

import json
import os
from typing import Tuple, Optional

import numpy as np
from langchain.tools import tool
from scipy.spatial import KDTree


def _safe_json(obj, **kwargs):
    """JSON序列化，自动处理numpy类型"""
    class _Encoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return super().default(o)
    return json.dumps(obj, cls=_Encoder, **kwargs)


# ============================================================
# 辅助函数
# ============================================================

def _read_las_safe(file_path: str):
    """安全读取LAS文件（复用工具集逻辑，但本模块独立可用）"""
    import laspy
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in ('.las', '.laz'):
        raise ValueError(f"'{file_path}' 不是LAS/LAZ格式（扩展名: {ext}）")
    return laspy.read(file_path)


def _safe_output(output_path: str) -> str:
    """确保输出目录存在"""
    from pathlib import Path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    return output_path


# ============================================================
# 工具1：数据质量分析
# ============================================================

@tool
def analyze_data_quality(file_path: str, sample_size: int = 10000) -> str:
    """
    分析LAS点云的数据质量，检测潜在问题。
    用于在正式处理之前了解数据健康状况，决定是否需要预处理。

    检测项目：
    - 离群点比例（基于高程统计和局部密度）
    - 密度均匀性（网格法）
    - 高程分布异常（偏度/峰度）
    - 回波信息完整性（多次回波比例）
    - 点间距一致性

    Args:
        file_path: LAS/LAZ文件路径
        sample_size: 用于密度分析的采样点数（大数据集加速用）
    """
    las = _read_las_safe(file_path)
    xyz = las.xyz
    n_total = len(xyz)

    # 对大数据集采样以加速
    if n_total > sample_size:
        indices = np.random.choice(n_total, sample_size, replace=False)
        xyz_sample = xyz[indices]
    else:
        xyz_sample = xyz
        indices = np.arange(n_total)

    x, y, z = xyz_sample[:, 0], xyz_sample[:, 1], xyz_sample[:, 2]

    result = {
        "文件": os.path.basename(file_path),
        "总点数": n_total,
        "文件大小_MB": round(os.path.getsize(file_path) / 1024**2, 2),
        "采样点数": len(xyz_sample),
    }

    # === 1. 坐标范围检查 ===
    x_range = float(x.max() - x.min())
    y_range = float(y.max() - y.min())
    z_range = float(z.max() - z.min())

    result["坐标范围"] = {
        "X_min": round(float(x.min()), 2),
        "X_max": round(float(x.max()), 2),
        "Y_min": round(float(y.min()), 2),
        "Y_max": round(float(y.max()), 2),
        "Z_min": round(float(z.min()), 2),
        "Z_max": round(float(z.max()), 2),
        "XY面积_m2": round(x_range * y_range, 1),
        "Z极差_m": round(z_range, 2),
    }

    # === 2. 离群点检测（基于高程Z-score） ===
    z_mean = float(z.mean())
    z_std = float(z.std())
    z_scores = np.abs((z - z_mean) / z_std)
    extreme_z_ratio = float((z_scores > 5).mean())  # 超过5σ
    moderate_z_ratio = float((z_scores > 3).mean())  # 超过3σ

    result["高程异常检测"] = {
        "Z均值": round(z_mean, 2),
        "Z标准差": round(z_std, 2),
        "极值点比例_5σ": f"{100*extreme_z_ratio:.3f}%",
        "异常点比例_3σ": f"{100*moderate_z_ratio:.3f}%",
        "高程分布偏度": round(float(((z - z_mean) ** 3).mean() / max(z_std**3, 1e-6)), 2),
    }

    # === 3. 局部密度分析（基于采样点的最近邻距离） ===
    if len(xyz_sample) > 10:
        tree = KDTree(xyz_sample[:, :2])  # XY 平面
        # 用一小部分点计算最近邻距离以加速
        query_indices = np.random.choice(len(xyz_sample), min(2000, len(xyz_sample)), replace=False)
        dists, _ = tree.query(xyz_sample[query_indices, :2], k=6)  # k=6，第1个是自身
        nn_dists = dists[:, 1:]  # 去掉自身
        mean_nn = nn_dists.mean(axis=1)
        global_mean_nn = float(mean_nn.mean())
        global_std_nn = float(mean_nn.std())

        # 低密度点：最近邻距离 > 均值 + 3σ
        low_density_ratio = float((mean_nn > global_mean_nn + 3 * global_std_nn).mean())

        result["密度分析"] = {
            "平均最近邻距离_m": round(global_mean_nn, 3),
            "最近邻距离标准差_m": round(global_std_nn, 3),
            "估算点密度_pts_m2": round(1.0 / max(global_mean_nn**2, 1e-6), 2),
            "低密度点比例": f"{100*low_density_ratio:.2f}%",
            "密度变异系数": round(global_std_nn / max(global_mean_nn, 1e-6), 2),
        }

        # 密度均匀性（网格法）
        grid_size = max(x_range, y_range) / 20  # 20×20网格
        if grid_size > 0:
            xi = (x / grid_size).astype(int)
            yi = (y / grid_size).astype(int)
            from collections import Counter
            cell_counts = Counter(zip(xi, yi))
            counts = np.array(list(cell_counts.values()))
            if len(counts) > 4:
                result["密度均匀性"] = {
                    "网格大小_m": round(grid_size, 1),
                    "有效网格数": len(counts),
                    "网格点数均值": round(float(counts.mean()), 1),
                    "网格点数标准差": round(float(counts.std()), 1),
                    "均匀性CV": round(float(counts.std()) / max(float(counts.mean()), 1), 2),
                    "空网格比例": "低" if len(counts) > 100 else "需关注",
                }

    # === 4. 回波分析 ===
    if hasattr(las, 'return_number') and hasattr(las, 'number_of_returns'):
        rn = las.return_number
        nr = las.number_of_returns
        multi_return = (nr > 1).sum()
        result["回波分析"] = {
            "多次回波点数": int(multi_return),
            "多次回波比例": f"{100*multi_return/n_total:.1f}%",
            "回波号分布": {str(int(k)): int(v) for k, v in zip(*np.unique(rn, return_counts=True))},
        }

    # === 5. 综合质量评分与建议 ===
    issues = []
    warnings = []

    if extreme_z_ratio > 0.01:
        issues.append(f"高程极值点过多({100*extreme_z_ratio:.1f}% > 1%)，建议运行离群去除")
    elif moderate_z_ratio > 0.05:
        warnings.append(f"存在高程异常点({100*moderate_z_ratio:.1f}%)，建议检查数据来源")

    if '密度变异系数' in result.get('密度分析', {}):
        cv = result['密度分析']['密度变异系数']
        if cv > 1.0:
            issues.append(f"点密度极不均匀(CV={cv:.2f})，可能影响后续处理效果")
        elif cv > 0.5:
            warnings.append(f"点密度存在一定不均(CV={cv:.2f})")

    if z_range < 0.01:
        issues.append("高程范围极小（<1cm），可能是二维数据或平坦表面")

    # 分类分布检查
    if hasattr(las, 'classification'):
        cls = las.classification
        unclassified = (cls == 0).sum()
        if unclassified > 0:
            result["分类状态"] = {
                "未分类点数": int(unclassified),
                "未分类比例": f"{100*unclassified/n_total:.1f}%",
                "已有分类": {str(int(k)): int(v) for k, v in zip(*np.unique(cls, return_counts=True)) if k != 0},
            }

    quality_level = "良好"
    if len(issues) >= 2:
        quality_level = "需处理"
    elif len(issues) == 1:
        quality_level = "一般"
    elif len(warnings) >= 2:
        quality_level = "一般"

    result["质量评估"] = {
        "质量等级": quality_level,
        "严重问题": issues if issues else ["无"],
        "注意事项": warnings if warnings else ["无"],
        "建议": _generate_quality_suggestions(issues, warnings, result),
    }

    return _safe_json(result, ensure_ascii=False, indent=2)


def _generate_quality_suggestions(issues: list, warnings: list, analysis: dict) -> list:
    """根据质量问题生成处理建议"""
    suggestions = []
    for issue in issues:
        if "极值" in issue or "异常点" in issue:
            suggestions.append("建议运行 remove_outliers_sor 去除离群点（k=20, threshold=2.0）")
        if "密度极不均" in issue:
            suggestions.append("建议先运行体素抽稀（voxel_size=平均点间距的3-5倍）均匀化密度")
    if not suggestions:
        suggestions.append("数据质量良好，可直接进入处理管线")
    return suggestions


# ============================================================
# 工具2：SOR 统计离群去除
# ============================================================

@tool
def remove_outliers_sor(input_file: str, output_file: str,
                        k: int = 20, std_threshold: float = 2.0) -> str:
    """
    SOR（Statistical Outlier Removal）统计离群去除。
    对每个点计算其到 k 个最近邻的平均距离，移除平均距离超出
    (全局均值 + std_threshold × 全局标准差) 的点。

    这是 PCL/PDAL 中标准的离群点过滤算法，用于去除：
    - 空中噪点（飞鸟、尘埃）
    - 多路径反射点
    - 传感器噪声
    - 拼接边缘离群点

    Args:
        input_file: 输入LAS/LAZ文件
        output_file: 输出LAS文件（过滤后）
        k: 最近邻数量（默认20，PDAL默认值）
        std_threshold: 标准差倍数阈值（默认2.0，越小越激进）
    """
    import laspy

    las = _read_las_safe(input_file)
    xyz = las.xyz
    n_total = len(xyz)
    output_file = _safe_output(output_file)

    # 对大数据集采样计算阈值（全量KD树太慢）
    if n_total > 50000:
        sample_idx = np.random.choice(n_total, 50000, replace=False)
        sample_xyz = xyz[sample_idx]
    else:
        sample_xyz = xyz

    # KD树 + 最近邻距离计算
    tree = KDTree(sample_xyz)
    # k+1 因为第1个最近邻是点自身
    if len(sample_xyz) <= k + 1:
        k_actual = max(2, len(sample_xyz) - 1)
    else:
        k_actual = k
    dists, _ = tree.query(sample_xyz, k=k_actual + 1)
    mean_dists = dists[:, 1:].mean(axis=1)  # 去掉自身

    global_mean = mean_dists.mean()
    global_std = mean_dists.std()
    threshold = global_mean + std_threshold * global_std

    # 在采样点上确定的阈值，应用于全量数据
    # 对大文件分块处理以避免内存问题
    if n_total > 100000:
        # 分块过滤
        chunk_size = 50000
        keep_mask = np.zeros(n_total, dtype=bool)
        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            chunk_xyz = xyz[start:end]
            # 用全局KD树查最近邻
            chunk_dists, _ = tree.query(chunk_xyz, k=k_actual + 1)
            chunk_mean = chunk_dists[:, 1:].mean(axis=1)
            keep_mask[start:end] = chunk_mean <= threshold
    else:
        # 全量计算
        full_dists, _ = tree.query(xyz, k=k_actual + 1)
        full_mean = full_dists[:, 1:].mean(axis=1)
        keep_mask = full_mean <= threshold

    n_removed = n_total - keep_mask.sum()
    n_kept = keep_mask.sum()

    if n_kept == 0:
        raise ValueError(
            f"SOR过滤后点数为0！阈值可能过严（k={k}, std_threshold={std_threshold}）。"
            f"请增大std_threshold或减小k后重试。"
        )

    # 写入过滤后的文件
    new_las = laspy.create(
        point_format=las.header.point_format.id,
        file_version=las.header.version
    )
    new_las.header.scales = list(map(float, las.header.scales))
    new_las.header.offsets = list(map(float, las.header.offsets))

    for dim in las.point_format.dimensions:
        name = dim.name.lower()
        if hasattr(las, name):
            vals = getattr(las, name)
            if name in ('x', 'y', 'z'):
                vals = np.asarray(vals, dtype=np.float64)
            setattr(new_las, name, vals[keep_mask])

    new_las.write(output_file)

    return _safe_json({
        "操作": "SOR统计离群去除",
        "输入文件": input_file,
        "输出文件": output_file,
        "原始点数": n_total,
        "保留点数": int(n_kept),
        "移除点数": int(n_removed),
        "移除比例": f"{100*n_removed/n_total:.1f}%",
        "参数": {
            "k": k,
            "std_threshold": std_threshold,
            "全局平均距离_m": round(float(global_mean), 4),
            "全局标准差_m": round(float(global_std), 4),
            "过滤阈值_m": round(float(threshold), 4),
        },
        "状态": "成功",
    }, ensure_ascii=False, indent=2)


# ============================================================
# 工具3：点间距估算
# ============================================================

@tool
def estimate_point_spacing(file_path: str, sample_points: int = 3000) -> str:
    """
    估算点云的平均点间距和密度分布。
    用于帮助 Agent 确定合适的 DEM 分辨率、体素大小等参数。

    基于采样点的最近邻距离统计，给出：
    - 平均/中位数点间距
    - 建议的 DEM 分辨率范围
    - 建议的体素抽稀大小

    Args:
        file_path: LAS/LAZ文件路径
        sample_points: 用于估算的采样点数
    """
    las = _read_las_safe(file_path)
    xyz = las.xyz
    n_total = len(xyz)

    # 采样
    n_sample = min(sample_points, n_total)
    indices = np.random.choice(n_total, n_sample, replace=False)
    sample = xyz[indices]

    # XY平面最近邻距离
    tree = KDTree(sample[:, :2])
    dists, _ = tree.query(sample[:, :2], k=6)  # 第1个是自身
    nn_dists = dists[:, 1:].flatten()
    nn_dists = nn_dists[nn_dists > 0]  # 去除可能的零距离

    if len(nn_dists) == 0:
        return _safe_json({
            "错误": "无法估算点间距",
            "原因": "所有采样点具有相同XY坐标或点云过于稀疏",
            "建议": "检查输入文件的坐标范围",
        }, ensure_ascii=False)

    mean_spacing = float(nn_dists.mean())
    median_spacing = float(np.median(nn_dists))
    std_spacing = float(nn_dists.std())
    min_spacing = float(nn_dists.min())
    max_spacing = float(nn_dists.max())

    # 密度估算
    est_density = 1.0 / max(mean_spacing ** 2, 1e-6)

    # 参数建议
    dem_res_min = round(mean_spacing * 2, 1)
    dem_res_opt = round(mean_spacing * 2.5, 1)
    dem_res_max_val = round(mean_spacing * 3, 1)
    voxel_min = round(mean_spacing * 3, 1)
    voxel_opt = round(mean_spacing * 5, 1)
    cloth_res_min = max(0.5, round(mean_spacing * 2, 1))
    cloth_res_max_val = max(2.0, round(mean_spacing * 8, 1))

    return _safe_json({
        "文件": os.path.basename(file_path),
        "总点数": n_total,
        "采样点数": n_sample,
        "点间距统计": {
            "均值_m": round(mean_spacing, 3),
            "中位数_m": round(median_spacing, 3),
            "标准差_m": round(std_spacing, 3),
            "最小值_m": round(min_spacing, 3),
            "最大值_m": round(max_spacing, 3),
        },
        "估算点密度_pts_m2": round(est_density, 2),
        "参数建议": {
            "DEM分辨率范围_m": f"{dem_res_min} ~ {dem_res_max_val}",
            "DEM推荐分辨率_m": dem_res_opt,
            "体素抽稀大小范围_m": f"{voxel_min} ~ {voxel_opt*2:.1f}",
            "体素推荐大小_m": voxel_opt,
            "CSF布料分辨率范围_m": f"{cloth_res_min} ~ {cloth_res_max_val}",
        },
        "计算方法": "基于采样点的XY平面最近邻距离统计",
    }, ensure_ascii=False, indent=2)
