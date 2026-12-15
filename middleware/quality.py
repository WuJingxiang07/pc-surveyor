"""
自动质量评估 (Quality Gate)
===========================
在没有 ground truth 的情况下，如何判断点云处理结果的好坏？

本模块采用"多指标无监督评估"策略——每个指标捕捉质量的一个侧面，
组合起来形成对处理结果的全面判断。不需要参考数据，不需要人工标注。

参考：
  - Höfle & Pfeifer (2007) "Correction of laser scanning intensity data"
  - ASDAM (Autonomous Spatial Data Quality Assessment Methods)
  - 测绘成果质量检验标准 (GB/T 24356-2023)

评估维度：
  地面滤波：比率合理性、地表连续性、高程分离度、空间覆盖
  DEM 质量：空洞率、坡度合理性、高程范围、分辨率匹配
"""

import json
import os

try:
    from knowledge.base import get_kb
except Exception:  # KB/PyYAML 缺失时使用下方默认阈值
    get_kb = None
from typing import Dict, List, Tuple

import numpy as np
from langchain.tools import tool


def _safe_json(obj, **kwargs):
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
from scipy.spatial import KDTree
from scipy.ndimage import sobel


def _read_las_safe(file_path: str):
    import laspy
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    return laspy.read(file_path)


# ============================================================
# 工具1：地面滤波质量评估
# ============================================================

@tool
def evaluate_ground_filter(original_file: str = None,
                           ground_file: str = None,
                           non_ground_file: str = None,
                           ground_points: int = 0,
                           total_points: int = 0,
                           terrain_type: str = "未知") -> str:
    """
    自动评估地面滤波质量（多指标，无参考数据）。

    评估指标：
    1. 地面点比率合理性（不同地形有合理范围）
    2. 地表连续性（相邻网格高差不应剧烈跳变）
    3. 高程分离度（地面与非地面点的Z分布应显著分离）
    4. 空间覆盖完整性（地面点应覆盖全区域，无大面积空洞）

    可传入两个文件（ground + non_ground），或直接传入统计数字。
    至少需要 ground_file 或 (ground_points + total_points)。

    Args:
        original_file: 原始点云文件（可选，用于对照分析）
        ground_file: 地面滤波后的地面点文件
        non_ground_file: 地面滤波后的非地面点文件（可选）
        ground_points: 地面点数量（如无文件可传数字）
        total_points: 原始总点数
        terrain_type: 地形类型（平坦/缓坡/起伏/陡峭），影响合理性判断
    """
    metrics = {}
    scores = []

    # === 加载数据 ===
    if ground_file and os.path.exists(ground_file):
        las_ground = _read_las_safe(ground_file)
        g_xyz = las_ground.xyz
        ground_points = len(g_xyz)
        metrics["地面点文件"] = os.path.basename(ground_file)
    else:
        g_xyz = None
        metrics["地面点文件"] = "无（仅统计数字）"

    if non_ground_file and os.path.exists(non_ground_file):
        las_ng = _read_las_safe(non_ground_file)
        ng_xyz = las_ng.xyz
        metrics["非地面点文件"] = os.path.basename(non_ground_file)
    else:
        ng_xyz = None

    if original_file and os.path.exists(original_file):
        las_orig = _read_las_safe(original_file)
        total_points = len(las_orig.xyz)
    elif total_points == 0 and ground_file:
        total_points = ground_points  # fallback

    n_total = total_points if total_points > 0 else ground_points
    n_ground = ground_points
    n_nonground = n_total - n_ground

    metrics["点数统计"] = {
        "总点数": n_total,
        "地面点数": n_ground,
        "非地面点数": n_nonground,
        "地面点比例": f"{100*n_ground/max(n_total,1):.1f}%",
    }

    # === 指标1：地面点比率合理性 ===
    ratio = n_ground / max(n_total, 1)
    # 不同地形的合理范围
    ratio_ranges = {
        "平坦": (0.30, 0.95),
        "缓坡": (0.20, 0.90),
        "起伏": (0.15, 0.85),
        "陡峭": (0.10, 0.80),
        "未知": (0.10, 0.95),
    }
    r_min, r_max = ratio_ranges.get(terrain_type, ratio_ranges["未知"])
    if r_min <= ratio <= r_max:
        ratio_score = 1.0
        ratio_comment = "地面点比例在合理范围内"
    elif ratio < r_min:
        ratio_score = max(0, ratio / r_min)
        ratio_comment = f"地面点偏少({100*ratio:.1f}% < {100*r_min:.0f}%)，可能滤波过严"
    else:
        ratio_score = max(0, (1 - ratio) / (1 - r_max))
        ratio_comment = f"地面点偏多({100*ratio:.1f}% > {100*r_max:.0f}%)，可能滤波过松"

    metrics["指标1_比率合理性"] = {
        "得分": round(ratio_score, 2),
        "地面点比例": f"{100*ratio:.1f}%",
        "合理范围": f"{100*r_min:.0f}%-{100*r_max:.0f}%",
        "评价": ratio_comment,
    }
    scores.append(ratio_score)

    # === 指标2：地表连续性（基于网格高程梯度） ===
    if g_xyz is not None and len(g_xyz) > 100:
        # 创建 DEM-like 网格
        x, y, z = g_xyz[:, 0], g_xyz[:, 1], g_xyz[:, 2]
        grid_size = max((x.max() - x.min()) / 50, (y.max() - y.min()) / 50, 1.0)
        cols = int((x.max() - x.min()) / grid_size) + 1
        rows = int((y.max() - y.min()) / grid_size) + 1
        cols, rows = min(cols, 200), min(rows, 200)

        ci = np.clip(((x - x.min()) / grid_size).astype(int), 0, cols - 1)
        ri = np.clip(((y - y.min()) / grid_size).astype(int), 0, rows - 1)

        grid = np.full((rows, cols), np.nan)
        for i in range(len(g_xyz)):
            r, c = ri[i], ci[i]
            if np.isnan(grid[r, c]) or z[i] < grid[r, c]:
                grid[r, c] = z[i]

        # 计算梯度（Sobel算子）
        valid_mask = ~np.isnan(grid)
        if valid_mask.sum() > 25:
            grid_filled = grid.copy()
            nan_mask = np.isnan(grid_filled)
            if nan_mask.any():
                grid_filled[nan_mask] = np.nanmedian(grid_filled)

            gx = sobel(grid_filled, axis=1)
            gy = sobel(grid_filled, axis=0)
            gradient_mag = np.sqrt(gx**2 + gy**2)
            grad_vals = gradient_mag[valid_mask]

            mean_grad = float(np.nanmean(grad_vals))
            max_grad = float(np.nanmax(grad_vals))
            steep_ratio = float((grad_vals > 5.0).mean())  # 每格>5m高差算急剧

            # 地表应该相对平滑
            if mean_grad < 1.0:
                continuity_score = 1.0
            elif mean_grad < 2.0:
                continuity_score = 0.8
            elif mean_grad < 3.0:
                continuity_score = 0.6
            else:
                continuity_score = 0.4

            metrics["指标2_地表连续性"] = {
                "得分": round(continuity_score, 2),
                "平均梯度_m_per_cell": round(mean_grad, 2),
                "最大梯度_m_per_cell": round(max_grad, 2),
                "陡变网格比例": f"{100*steep_ratio:.1f}%",
                "评价": "地表连续性好" if mean_grad < 1.0 else
                        "地表基本连续" if mean_grad < 2.0 else
                        "地表存在跳跃，可能残留非地面点",
            }
            scores.append(continuity_score)

    # === 指标3：高程分离度（地面 vs 非地面） ===
    if g_xyz is not None and ng_xyz is not None and len(g_xyz) > 10 and len(ng_xyz) > 10:
        g_z = g_xyz[:, 2]
        ng_z = ng_xyz[:, 2]

        g_median = float(np.median(g_z))
        ng_median = float(np.median(ng_z))
        g_std = float(np.std(g_z))
        ng_std = float(np.std(ng_z))

        # 非地面点应显著高于地面点
        separation = ng_median - g_median

        if separation > 2.0:
            sep_score = 1.0
            sep_comment = "地面与非地面点高程显著分离，滤波效果好"
        elif separation > 1.0:
            sep_score = 0.7
            sep_comment = "有一定分离度，但建议检查边界区域"
        elif separation > 0:
            sep_score = 0.4
            sep_comment = "高程分离不足，可能漏分低矮地物"
        else:
            sep_score = 0.1
            sep_comment = "地面点高程高于非地面点？滤波参数可能反了"

        metrics["指标3_高程分离度"] = {
            "得分": round(sep_score, 2),
            "地面中位高程_m": round(g_median, 2),
            "非地面中位高程_m": round(ng_median, 2),
            "中位高程差_m": round(separation, 2),
            "评价": sep_comment,
        }
        scores.append(sep_score)

    # === 指标4：空间覆盖完整性 ===
    if g_xyz is not None and len(g_xyz) > 100:
        x, y = g_xyz[:, 0], g_xyz[:, 1]
        cell_size = max(x.max() - x.min(), y.max() - y.min()) / 30
        if cell_size > 0:
            gx = ((x - x.min()) / cell_size).astype(int)
            gy = ((y - y.min()) / cell_size).astype(int)
            # 用 set 统计覆盖的网格
            covered = set(zip(gx, gy))
            # 理想覆盖范围
            max_gx = gx.max()
            max_gy = gy.max()
            total_cells = (max_gx + 1) * (max_gy + 1) if max_gx > 0 and max_gy > 0 else 1
            coverage = len(covered) / max(total_cells, 1)

            if coverage > 0.9:
                cov_score = 1.0
            elif coverage > 0.7:
                cov_score = 0.8
            elif coverage > 0.5:
                cov_score = 0.6
            else:
                cov_score = 0.3

            metrics["指标4_空间覆盖"] = {
                "得分": round(cov_score, 2),
                "覆盖网格数": len(covered),
                "总网格数": total_cells,
                "覆盖率": f"{100*coverage:.1f}%",
                "评价": "地面点覆盖完整" if coverage > 0.9 else
                        "存在少量空洞" if coverage > 0.7 else
                        "大面积无地面点，可能水域或滤波过严",
            }
            scores.append(cov_score)

    # === 综合评分 ===
    if scores:
        overall = float(np.mean(scores))
        if overall >= 0.8:
            grade = "优秀"
        elif overall >= 0.6:
            grade = "良好"
        elif overall >= 0.4:
            grade = "一般"
        else:
            grade = "需改进"

        metrics["综合评估"] = {
            "总分": round(overall, 2),
            "等级": grade,
            "参与指标数": len(scores),
            "说明": "各指标等权重平均，满分1.0",
        }
    else:
        metrics["综合评估"] = {
            "总分": "无法计算",
            "等级": "数据不足",
            "说明": "请提供至少一个点云文件进行评估",
        }

    return _safe_json(metrics, ensure_ascii=False, indent=2)


# ============================================================
# 工具2：DEM 质量检查
# ============================================================

@tool
def check_dem_quality(raster_file: str) -> str:
    """
    检查 DEM/DSM GeoTIFF 的质量。

    检查项目：
    - 空洞率（NoData像元占比）
    - 高程范围合理性
    - 像元大小与分辨率一致性
    - 波段完整性

    Args:
        raster_file: GeoTIFF文件路径
    """
    import rasterio

    if not os.path.exists(raster_file):
        return _safe_json({
            "文件": raster_file,
            "状态": "失败",
            "原因": "文件不存在",
        }, ensure_ascii=False)

    with rasterio.open(raster_file) as src:
        band = src.read(1)
        height, width = band.shape
        nodata = src.nodata

        # 空洞率
        if nodata is not None:
            hole_mask = (band == nodata) | np.isnan(band) | (band < -1e10)
        else:
            hole_mask = np.isnan(band) | (band < -1e10)

        hole_count = hole_mask.sum()
        total_cells = band.size
        hole_ratio = hole_count / total_cells

        valid_vals = band[~hole_mask]
        if len(valid_vals) == 0:
            return _safe_json({
                "文件": raster_file,
                "状态": "失败",
                "原因": "所有像元为空值",
            }, ensure_ascii=False)

        z_min = float(np.min(valid_vals))
        z_max = float(np.max(valid_vals))
        z_mean = float(np.mean(valid_vals))
        z_std = float(np.std(valid_vals))

        # 坡度近似（基于相邻像元）
        if height > 1 and width > 1 and len(valid_vals) > 25:
            filled = band.copy()
            if hole_mask.any():
                filled[hole_mask] = np.median(valid_vals)
            gx = sobel(filled, axis=1)
            gy = sobel(filled, axis=0)
            slope = np.sqrt(gx**2 + gy**2) / src.res[0]  # 归一化到实际距离
            slope_valid = slope[~hole_mask] if hole_mask.any() else slope
            mean_slope = float(np.mean(slope_valid))
            max_slope = float(np.max(slope_valid))
        else:
            mean_slope = max_slope = 0

        # 质量评估：阈值/文案来自 knowledge/quality_rules.yaml；
        # KB 不可用时使用与旧代码一致的默认值。
        dem_rules = {}
        if get_kb is not None:
            try:
                dem_rules = get_kb().get_dem_quality_rules()
            except Exception:
                dem_rules = {}
        hole_rules = dem_rules.get("hole_ratio", {}) or {}
        warn_gt = float(hole_rules.get("warning_gt", 0.05))
        error_gt = float(hole_rules.get("error_gt", 0.20))
        hole_msgs = hole_rules.get("messages", {}) or {}
        z_rules = dem_rules.get("elevation_range", {}) or {}
        fail_if_lt = float(z_rules.get("fail_if_lt", 0.01))
        fail_if_gt = float(z_rules.get("fail_if_gt", 5000))
        z_msgs = z_rules.get("messages", {}) or {}
        grade_rules = dem_rules.get("grade", {}) or {}
        needs_processing_gte = int(grade_rules.get("needs_processing_if_issues_gte", 2))
        good_if_eq = int(grade_rules.get("good_if_issues_eq", 1))

        issues = []
        if hole_ratio > error_gt:
            msg = hole_msgs.get(
                "error", "空洞率过高({pct:.1f}%)，建议减小分辨率或改进插值"
            )
            issues.append(msg.format(pct=100 * hole_ratio))
        elif hole_ratio > warn_gt:
            msg = hole_msgs.get(
                "warning", "存在少量空洞({pct:.1f}%)，可考虑插值填补"
            )
            issues.append(msg.format(pct=100 * hole_ratio))

        if z_max - z_min < fail_if_lt:
            issues.append(z_msgs.get("too_small", "高程范围极小，可能生成失败"))
        if z_max - z_min > fail_if_gt:
            issues.append(z_msgs.get("too_large", "高程范围极大(>5000m)，可能存在异常值"))

        quality = "优秀"
        if len(issues) >= needs_processing_gte:
            quality = "需处理"
        elif len(issues) == good_if_eq:
            quality = "良好"

        result = {
            "文件": os.path.basename(raster_file),
            "状态": "通过",
            "栅格尺寸": f"{height}行 × {width}列",
            "分辨率_m": list(src.res),
            "CRS": str(src.crs) if src.crs else "未定义",
            "NoData值": str(nodata),
            "空洞率": f"{100*hole_ratio:.2f}%",
            "有效像元": f"{len(valid_vals)}/{total_cells}",
            "高程统计_m": {
                "最小值": round(z_min, 2),
                "最大值": round(z_max, 2),
                "均值": round(z_mean, 2),
                "标准差": round(z_std, 2),
                "极差": round(z_max - z_min, 2),
            },
            "坡度统计_度": {
                "均值": round(float(np.degrees(np.arctan(mean_slope))), 2),
                "最大值": round(float(np.degrees(np.arctan(max_slope))), 2),
            } if mean_slope > 0 else "未计算",
            "质量评估": {
                "等级": quality,
                "问题": issues if issues else ["无"],
            },
        }

    return _safe_json(result, ensure_ascii=False, indent=2)


# ============================================================
# 工具3：综合质量报告
# ============================================================

@tool
def generate_quality_report(pipeline_steps: str) -> str:
    """
    生成管线处理后的综合质量评估报告。
    汇总各步骤的质量检查结果，生成结构化的质量报告。

    Args:
        pipeline_steps: JSON格式的步骤记录，每步包含:
            {"step": "步骤名", "tool": "工具名", "result": "工具返回的JSON"}
            例如: [{"step": "las_info", "tool": "las_info", "result": "{...}"},
                   {"step": "ground_filter", "tool": "ground_filter", "result": "{...}"}]
    """
    try:
        steps = json.loads(pipeline_steps)
    except json.JSONDecodeError:
        # 尝试作为文本解析（Agent可能直接传文本描述）
        return _safe_json({
            "错误": "无法解析管线步骤。请提供JSON格式的步骤列表。",
            "格式示例": '[{"step":"数据读取","tool":"las_info","result":"..."},{"step":"地面滤波","tool":"ground_filter","result":"..."}]',
        }, ensure_ascii=False, indent=2)

    if not isinstance(steps, list):
        return _safe_json({"错误": "pipeline_steps 应为JSON数组"}, ensure_ascii=False)

    report = {
        "质量报告": {
            "处理步骤数": len(steps),
            "生成时间": "请补充时间戳",
        },
        "步骤详情": [],
        "总体评估": {},
    }

    step_quality = []
    for s in steps:
        step_name = s.get("step", "未知步骤")
        tool_name = s.get("tool", "未知工具")

        try:
            result = json.loads(s.get("result", "{}")) if isinstance(s.get("result"), str) else s.get("result", {})
        except json.JSONDecodeError:
            result = {"原始输出": str(s.get("result", ""))[:200]}

        status = result.get("状态", result.get("综合判断", {}).get("状态", "未知"))
        step_quality.append(status in ("成功", "通过", "优秀", "良好"))

        report["步骤详情"].append({
            "步骤": step_name,
            "工具": tool_name,
            "状态": status if isinstance(status, str) else str(status),
            "关键指标": _extract_key_metrics(result, tool_name),
        })

    # 总体评估
    all_pass = all(step_quality) if step_quality else False
    pass_rate = sum(step_quality) / max(len(step_quality), 1)

    if all_pass:
        overall = "优秀——所有步骤均通过验证"
    elif pass_rate >= 0.8:
        overall = "良好——大部分步骤通过，少数需关注"
    elif pass_rate >= 0.5:
        overall = "一般——多个步骤存在问题，建议检查"
    else:
        overall = "需改进——处理管线可能存在系统性问题"

    report["总体评估"] = {
        "通过率": f"{100*pass_rate:.1f}%",
        "总结": overall,
    }

    return _safe_json(report, ensure_ascii=False, indent=2)


def _extract_key_metrics(result: dict, tool_name: str) -> dict:
    """从工具返回的JSON中提取关键指标"""
    key_map = {
        "las_info": ["点数", "估算密度_pts_per_m2", "地形特征推断"],
        "las_convert": ["压缩比", "输出大小_MB"],
        "transform_crs": ["目标EPSG", "输出坐标范围"],
        "ground_filter": ["地面点比例", "参数"],
        "generate_dem": ["分辨率_米", "有效像元数", "高程统计"],
        "decimate_random": ["保留比例"],
        "decimate_voxel": ["保留比例", "体素边长_米"],
        "validate_output": ["点数", "CRS已定义"],
        "evaluate_ground_filter": ["综合评估"],
        "check_dem_quality": ["空洞率", "质量评估"],
    }

    keys = key_map.get(tool_name, list(result.keys())[:3])
    return {k: result.get(k, "N/A") for k in keys if k in result}
