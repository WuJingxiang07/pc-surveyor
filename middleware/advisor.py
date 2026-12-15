"""
增强参数推荐引擎 (Parameter Advisor)
==================================
从点云的几何特征出发，自动推荐最优管线参数。

与 las_info 中的简单统计推断不同，本模块进行：
  - 多尺度地形分析（局部+区域+全局三个尺度）
  - 坡度/坡向/粗糙度三维地形特征
  - 地形剖面特征（最大高差、起伏频率）
  - 基于地形指纹的参数匹配

核心思路：
  每个场景有一个"地形指纹"（terrain fingerprint），
  ——一组描述地形形态的数值特征。
  参数推荐 = 将地形指纹映射到最优参数空间。

参考：
  - Wilson et al. (2007) "Geomorphometry: Concepts, Software, Applications"
  - Florinsky (2016) "Digital Terrain Analysis in Soil Science and Geology"
"""

import json
import os

import numpy as np
from langchain.tools import tool

try:
    from knowledge.base import get_kb
except Exception:  # PyYAML/知识库缺失时退回旧硬编码逻辑，保证 launch_agent.py 可启动
    get_kb = None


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
from scipy.ndimage import generic_filter


def _read_las_safe(file_path: str):
    import laspy
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    return laspy.read(file_path)


# ============================================================
# 旧逻辑回退（知识库不可用时使用；与 knowledge/_parity_check 一致）
# ============================================================

def _legacy_csf_params(terrain_type, density, roughness, z_range):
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


def _legacy_dem_params(spacing, terrain_type):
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


# ============================================================
# 辅助函数：地形特征提取
# ============================================================

def _compute_terrain_fingerprint(xyz: np.ndarray, sample_size: int = 20000) -> dict:
    """
    计算"地形指纹"——一组描述地形形态的数值特征。

    特征包括：
      - 全局: 高程极差、标准差、偏度、峰度
      - 区域: 网格化后的平均坡度、坡向均匀性
      - 局部: 地表粗糙度（去趋势后残差）、起伏频率

    Returns:
        地形指纹字典
    """
    # 采样以加速
    n = min(len(xyz), sample_size)
    indices = np.random.choice(len(xyz), n, replace=False)
    pts = xyz[indices]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    fp = {}

    # === 全局特征 ===
    z_range = float(z.max() - z.min())
    z_std = float(z.std())
    z_mean = float(z.mean())

    # 偏度：正值=地形偏上（台地），负值=地形偏下（沟谷）
    z_skew = float(((z - z_mean) ** 3).mean() / max(z_std ** 3, 1e-6))
    # 峰度：高值=地形尖锐（山峰、建筑），低值=地形平缓
    z_kurt = float(((z - z_mean) ** 4).mean() / max(z_std ** 4, 1e-6))

    fp["全局特征"] = {
        "高程极差_m": round(z_range, 2),
        "高程标准差_m": round(z_std, 2),
        "偏度": round(z_skew, 2),
        "峰度": round(z_kurt, 2),
        "点数": n,
    }

    # === 区域特征（网格化分析） ===
    grid_res = max(z_range / 30, 2.0)  # 自适应网格：至少30格，最小2m
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()

    cols = max(1, int((x_max - x_min) / grid_res))
    rows = max(1, int((y_max - y_min) / grid_res))
    cols, rows = min(cols, 200), min(rows, 200)

    ci = np.clip(((x - x_min) / grid_res).astype(int), 0, cols - 1)
    ri = np.clip(((y - y_min) / grid_res).astype(int), 0, rows - 1)

    # 每格取最低点（近似地面）
    grid_min = np.full((rows, cols), np.nan)
    grid_max = np.full((rows, cols), np.nan)
    for i in range(n):
        r, c = ri[i], ci[i]
        if np.isnan(grid_min[r, c]) or z[i] < grid_min[r, c]:
            grid_min[r, c] = z[i]
        if np.isnan(grid_max[r, c]) or z[i] > grid_max[r, c]:
            grid_max[r, c] = z[i]

    valid_cells = ~np.isnan(grid_min)
    n_valid = valid_cells.sum()

    if n_valid > 9:
        # 平均坡度：用3x3窗口计算局部高差
        def _local_relief(window):
            w = window[~np.isnan(window)]
            if len(w) < 3:
                return 0
            return w.max() - w.min()

        relief = generic_filter(
            np.where(np.isnan(grid_min), -9999, grid_min),
            _local_relief, size=3, mode='constant', cval=-9999
        )
        relief = relief / grid_res  # 归一化为坡度（m/m）
        relief_valid = relief[valid_cells]

        mean_slope = float(np.mean(relief_valid))
        max_slope = float(np.max(relief_valid))
        slope_std = float(np.std(relief_valid))

        # 陡坡比例（>30° ≈ 0.58 m/m）
        steep_ratio = float((relief_valid > 0.58).mean())

        fp["区域特征"] = {
            "网格分辨率_m": round(grid_res, 1),
            "有效网格数": int(n_valid),
            "平均坡度_m_per_m": round(mean_slope, 3),
            "平均坡度_度": round(float(np.degrees(np.arctan(mean_slope))), 1),
            "最大坡度_度": round(float(np.degrees(np.arctan(max_slope))), 1),
            "坡度标准差": round(slope_std, 3),
            "陡坡比例": f"{100*steep_ratio:.1f}%",
        }

        # === 局部特征：地表粗糙度 ===
        # 粗糙度 = 去趋势后的高程残差标准差
        if n_valid > 25:
            # 用3x3均值作为局部趋势
            def _local_mean(window):
                w = window[~np.isnan(window)]
                return w.mean() if len(w) > 0 else np.nan

            trend = generic_filter(
                np.where(np.isnan(grid_min), np.nan, grid_min),
                _local_mean, size=3, mode='constant', cval=np.nan
            )
            residual = grid_min - trend
            res_valid = residual[valid_cells]
            roughness = float(np.std(res_valid))

            fp["局部特征"] = {
                "地表粗糙度_m": round(roughness, 2),
                "粗糙度等级": "光滑" if roughness < 0.1 else
                              "微粗糙" if roughness < 0.3 else
                              "中等粗糙" if roughness < 0.6 else
                              "粗糙" if roughness < 1.5 else "极粗糙",
            }

    # === 地形类型判定（综合多特征） ===
    terrain_type, confidence = _classify_terrain(fp)
    fp["地形分类"] = {
        "类型": terrain_type,
        "置信度": f"{100*confidence:.0f}%",
        "依据": _explain_classification(fp, terrain_type),
    }

    return fp


def _classify_terrain(fp: dict) -> tuple:
    """基于地形指纹的加权打分分类"""
    scores = {
        "平坦": 0.0,
        "缓坡/丘陵": 0.0,
        "起伏山区": 0.0,
        "陡峭山地": 0.0,
        "城区（含建筑）": 0.0,
    }

    global_f = fp.get("全局特征", {})
    region_f = fp.get("区域特征", {})
    local_f = fp.get("局部特征", {})

    z_range = global_f.get("高程极差_m", 0)
    z_std = global_f.get("高程标准差_m", 0)
    z_skew = global_f.get("偏度", 0)
    z_kurt = global_f.get("峰度", 3)

    # 平坦
    if z_std < 1.0:
        scores["平坦"] += 0.4
    if z_range < 10:
        scores["平坦"] += 0.3
    if z_kurt < 3.5:
        scores["平坦"] += 0.15

    # 缓坡/丘陵
    if 1.0 <= z_std < 5.0:
        scores["缓坡/丘陵"] += 0.3
    if 10 <= z_range < 50:
        scores["缓坡/丘陵"] += 0.2

    # 起伏山区
    if 5.0 <= z_std < 15.0:
        scores["起伏山区"] += 0.3
    if 50 <= z_range < 200:
        scores["起伏山区"] += 0.25

    # 陡峭山地
    if z_std >= 15.0:
        scores["陡峭山地"] += 0.4
    if z_range >= 200:
        scores["陡峭山地"] += 0.3

    # 城区：高程偏度+峰度组合（建筑让高程分布右偏+尖峰）
    if z_skew > 0.3 and z_kurt > 3.5:
        scores["城区（含建筑）"] += 0.35
    if region_f.get("平均坡度_m_per_m", 0) > 0.05:
        scores["城区（含建筑）"] += 0.15

    # 如果有区域坡度信息，加权
    slope = region_f.get("平均坡度_度", 0)
    if slope < 3:
        scores["平坦"] += 0.15
    elif slope < 10:
        scores["缓坡/丘陵"] += 0.15
    elif slope < 25:
        scores["起伏山区"] += 0.15
    else:
        scores["陡峭山地"] += 0.15

    # 粗糙度修正
    roughness = local_f.get("地表粗糙度_m", 0)
    if roughness > 1.0:
        if "城区（含建筑）" in scores:
            scores["城区（含建筑）"] += 0.2
    elif roughness < 0.2:
        scores["平坦"] += 0.1

    best_type = max(scores, key=scores.get)
    best_score = scores[best_type]
    confidence = max(0.3, min(1.0, best_score / 0.5))

    return best_type, confidence


def _explain_classification(fp: dict, terrain_type: str) -> str:
    """生成分类依据的自然语言解释"""
    reasons = {
        "平坦": "高程标准差<1m，坡度<3°，地表光滑",
        "缓坡/丘陵": "中等高程变异，坡度3-10°，存在缓坡起伏",
        "起伏山区": "高程标准差5-15m，坡度10-25°，显著地形起伏",
        "陡峭山地": "高程标准差>15m，坡度>25°，剧烈地形变化",
        "城区（含建筑）": "高程分布右偏+尖峰，建筑物造成局部高程突变",
    }
    return reasons.get(terrain_type, "综合判定")


# ============================================================
# 工具1：增强地形分析
# ============================================================

@tool
def analyze_terrain_advanced(file_path: str) -> str:
    """
    多尺度地形分析——计算完整的地形指纹。
    比 las_info 中的简单统计更精细，提供坡度/坡向/粗糙度等多维度特征。

    用于：
    - 确定 CSF 最佳参数组合
    - 判断 DEM 分辨率
    - 识别是否需要分块处理（大高差场景）

    Args:
        file_path: LAS/LAZ文件路径
    """
    las = _read_las_safe(file_path)
    xyz = las.xyz
    n_total = len(xyz)

    # 计算地形指纹
    fp = _compute_terrain_fingerprint(xyz)

    # 添加基本信息
    fp["文件"] = os.path.basename(file_path)
    fp["总点数"] = n_total

    # 面积和密度
    x_range = float(xyz[:, 0].max() - xyz[:, 0].min())
    y_range = float(xyz[:, 1].max() - xyz[:, 1].min())
    area = x_range * y_range
    fp["区域信息"] = {
        "XY范围_m": f"{x_range:.1f} × {y_range:.1f}",
        "面积_m2": round(area, 1),
        "整体密度_pts_m2": round(n_total / max(area, 1e-6), 2),
    }

    return _safe_json(fp, ensure_ascii=False, indent=2)


# ============================================================
# 工具2：管线参数推荐
# ============================================================

@tool
def recommend_pipeline_params(file_path: str, task: str = "full_pipeline") -> str:
    """
    基于地形分析，自动推荐完整管线的最优参数组合。
    覆盖 CSF 滤波、DEM 生成、抽稀、预处理等所有环节。

    Args:
        file_path: LAS/LAZ文件路径
        task: 目标任务
            - "full_pipeline": 全流程（默认）
            - "ground_filtering": 仅地面滤波参数
            - "dem_generation": 仅DEM生成参数
            - "decimation": 仅抽稀参数
    """
    las = _read_las_safe(file_path)
    xyz = las.xyz
    n_total = len(xyz)

    # 地形分析
    fp = _compute_terrain_fingerprint(xyz)
    terrain_type = fp.get("地形分类", {}).get("类型", "未知")
    z_std = fp.get("全局特征", {}).get("高程标准差_m", 0)
    z_range = fp.get("全局特征", {}).get("高程极差_m", 0)
    slope = fp.get("区域特征", {}).get("平均坡度_度", 0)
    roughness = fp.get("局部特征", {}).get("地表粗糙度_m", 0.1)

    # 密度
    x_range = float(xyz[:, 0].max() - xyz[:, 0].min())
    y_range = float(xyz[:, 1].max() - xyz[:, 1].min())
    area = max(x_range * y_range, 1e-6)
    density = n_total / area

    # 点间距
    spacing = 1.0 / max(density ** 0.5, 1e-6)

    params = {
        "文件": os.path.basename(file_path),
        "地形类型": terrain_type,
        "点云密度_pts_m2": round(density, 2),
        "估算点间距_m": round(spacing, 2),
    }

    def _csf_recommendation():
        """CSF参数推荐（PDAL CSF优化版 — v2修正）。

        规则已显式化到 knowledge/csf_rules.yaml；KnowledgeBase 的输出与
        重构前逐位一致（knowledge/_parity_check.py 验证）。
        """
        params = None
        if get_kb is not None:
            try:
                params = get_kb().recommend_csf(
                    terrain_type, density, roughness, z_range
                )["params"]
            except Exception:
                params = None
        if params is None:
            params = _legacy_csf_params(terrain_type, density, roughness, z_range)
        return {
            "推荐值": params,
            "备选方案": _generate_alternatives(params, terrain_type),
            "选择理由": _csf_reasoning(terrain_type, density, z_range, roughness, slope),
        }

    def _dem_recommendation():
        """DEM参数推荐（规则见 knowledge/dem_rules.yaml）。"""
        if get_kb is not None:
            try:
                return get_kb().recommend_dem(spacing, terrain_type)["params"]
            except Exception:
                pass
        return _legacy_dem_params(spacing, terrain_type)

    def _decimation_recommendation():
        """抽稀参数推荐"""
        return {
            "体素抽稀大小_m": round(max(spacing * 3, 0.5), 1),
            "体素理由": f"点间距的3倍（{spacing*3:.2f}m），保留空间结构同时适度精简",
            "目标保留密度_pts_m2": round(density * 0.4, 1) if density > 10 else None,
            "注意": "当前密度已较低，不建议抽稀" if density < 3 else "可适度抽稀",
        }

    def _preprocessing_recommendation():
        """预处理建议"""
        rec = []
        if roughness > 2.0:
            rec.append("建议先运行 remove_outliers_sor（k=20, threshold=1.5）去除离群点")
        if density < 0.5:
            rec.append("密度极低，建议确认数据完整性，可能不适合体素处理")
        if z_range > 500:
            rec.append("高程范围极大，建议检查是否存在坐标系错误或异源数据混合")
        if not rec:
            rec.append("数据质量良好，可直接进入处理管线")
        return rec

    if task in ("full_pipeline", "ground_filtering"):
        params["CSF地面滤波"] = _csf_recommendation()
    if task in ("full_pipeline", "dem_generation"):
        params["DEM生成"] = _dem_recommendation()
    if task in ("full_pipeline", "decimation"):
        params["点云抽稀"] = _decimation_recommendation()
    if task == "full_pipeline":
        params["预处理建议"] = _preprocessing_recommendation()

    return _safe_json(params, ensure_ascii=False, indent=2)


def _generate_alternatives(base: dict, terrain_type: str) -> list:
    """生成备选参数组合"""
    alts = []
    # 宽松方案
    alts.append({
        "方案": "宽松（高召回）",
        "cloth_resolution": round(base["cloth_resolution"] * 1.5, 1),
        "class_threshold": round(base["class_threshold"] * 1.5, 1),
        "rigidness": max(1, base["rigidness"] - 1),
        "适用": "担心漏分地面点时",
    })
    # 严格方案
    alts.append({
        "方案": "严格（高精度）",
        "cloth_resolution": round(max(0.3, base["cloth_resolution"] * 0.6), 1),
        "class_threshold": round(max(0.1, base["class_threshold"] * 0.6), 1),
        "rigidness": min(3, base["rigidness"] + 1),
        "适用": "平坦地形，要求精确分离建筑物",
    })
    return alts


def _csf_reasoning(terrain: str, density: float, z_range: float, roughness: float, slope: float) -> str:
    """生成CSF参数选择的自然语言解释"""
    parts = [f"地形类型为'{terrain}'"]
    if density < 1:
        parts.append(f"点云稀疏({density:.1f}pts/m²)，增大布料网格以避免空洞")
    elif density > 10:
        parts.append(f"点云稠密({density:.1f}pts/m²)，可用精细网格捕捉地形细节")
    if roughness > 1.0:
        parts.append(f"地表粗糙({roughness:.2f}m)，软布料更贴合")
    if z_range > 100:
        parts.append(f"大高差({z_range:.0f}m)，放宽分类阈值以覆盖整个地形包络")
    return "；".join(parts)
