"""
PDAL 工具集 — 工业级点云处理后端
================================
基于 PDAL (Point Data Abstraction Library) C++ 实现的工具，
作为自研 Python CSF 的高精度替代方案。

设计原则：
  - 不改动现有 pointcloud_tools.py
  - 与现有工具接口兼容（同样的输入输出规范）
  - Agent 可自由选择自研CSF（轻量/快速）或 PDAL CSF（高精度）
  - 利用 conda 环境: python

PDAL CSF 的核心优势：
  1. 无网格限制（自研版有 2000×2000 硬截断）
  2. C++ 原生实现，完整 Zhang 2016 算法
  3. 坡度后处理（对陡峭地形至关重要）
  4. 工业验证（USGS 等国家级测绘机构使用）
"""

import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
from langchain.tools import tool

# PDAL 安装于 conda 环境
_PDAL_AVAILABLE = False
try:
    import pdal
    _PDAL_AVAILABLE = True
except ImportError:
    pass


# Miniconda PDAL 环境路径（subprocess fallback 使用）
from tools.pdal_config import find_pdal_python
_MINICONDA_PYTHON = find_pdal_python()


def _ground_filter_pdal_subprocess(
    input_file: str,
    output_ground: str,
    output_nonground: str,
    resolution: float,
    threshold: float,
    rigidness: int,
    iterations: int,
) -> str:
    """通过 Miniconda Python 子进程执行 PDAL CSF（当前环境无 PDAL 时的 fallback）。"""
    import subprocess, os

    worker_script = r"""
import json, sys, os, time
import numpy as np
import laspy, pdal

input_file = sys.argv[1]
output_ground = sys.argv[2]
output_nonground = sys.argv[3]
resolution = float(sys.argv[4])
threshold = float(sys.argv[5])
rigidness = int(sys.argv[6])
iterations = int(sys.argv[7])

t0 = time.time()
try:
    las = laspy.read(input_file)
    n_total = len(las.xyz)
    full_out = output_ground + '.classified_tmp.las'

    pipeline = (
        pdal.Reader(input_file)
        | pdal.Filter.csf(resolution=resolution, threshold=threshold,
                          rigidness=rigidness, iterations=iterations)
        | pdal.Writer(full_out, forward='all')
    )
    pipeline.execute()

    classified = laspy.read(full_out)
    is_ground = np.asarray(classified.classification) == 2
    n_ground = int(is_ground.sum())

    ground_las = laspy.create(
        point_format=classified.header.point_format.id,
        file_version=classified.header.version,
    )
    ground_las.header.scales = classified.header.scales
    ground_las.header.offsets = classified.header.offsets
    for dim in classified.point_format.dimensions:
        name = dim.name.lower()
        if hasattr(classified, name):
            vals = getattr(classified, name)
            setattr(ground_las, name, vals[is_ground])
    ground_las.write(output_ground)

    ng_las = laspy.create(
        point_format=classified.header.point_format.id,
        file_version=classified.header.version,
    )
    ng_las.header.scales = classified.header.scales
    ng_las.header.offsets = classified.header.offsets
    for dim in classified.point_format.dimensions:
        name = dim.name.lower()
        if hasattr(classified, name):
            vals = getattr(classified, name)
            setattr(ng_las, name, vals[~is_ground])
    ng_las.write(output_nonground)

    try: os.remove(full_out)
    except OSError: pass

    elapsed = time.time() - t0
    print(json.dumps({
        "status": "ok",
        "n_total": n_total,
        "n_ground": n_ground,
        "n_nonground": n_total - n_ground,
        "ground_pct": round(100 * n_ground / max(n_total, 1), 1),
        "params": {"resolution": resolution, "threshold": threshold, "rigidness": rigidness},
        "elapsed": round(elapsed, 2),
        "backend": "PDAL C++ (subprocess fallback)",
    }))
except Exception as e:
    import traceback
    print(json.dumps({
        "status": "error",
        "error": str(e),
        "traceback": traceback.format_exc()[:500],
    }))
"""
    try:
        result = subprocess.run(
            [_MINICONDA_PYTHON, "-c", worker_script,
             str(input_file), str(output_ground), str(output_nonground),
             str(resolution), str(threshold), str(rigidness), str(iterations)],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            return json.dumps({
                "操作": "地面点滤波(PDAL CSF)",
                "状态": "失败",
                "错误": f"子进程退出码 {result.returncode}: {result.stderr[:500]}",
                "建议": "检查 Miniconda Python 环境和 PDAL 安装",
            }, ensure_ascii=False, indent=2)

        data = json.loads(result.stdout.strip())
        if data.get("status") == "ok":
            return json.dumps({
                "操作": "地面点滤波(PDAL CSF)",
                "算法": "Cloth Simulation Filter (PDAL C++实现, subprocess fallback)",
                "输入文件": input_file,
                "总点数": data["n_total"],
                "地面点数": data["n_ground"],
                "非地面点数": data["n_nonground"],
                "地面点比例": f"{data['ground_pct']:.1f}%",
                "参数": data["params"],
                "实现": "C++ (PDAL via Miniconda subprocess)",
                "优势": "无网格限制，含坡度后处理，工业级精度",
                "耗时_秒": data["elapsed"],
                "输出文件": {"地面点": output_ground, "非地面点": output_nonground},
                "状态": "成功",
            }, ensure_ascii=False, indent=2)
        else:
            return json.dumps({
                "操作": "地面点滤波(PDAL CSF)",
                "状态": "失败",
                "错误": data.get("error", "Unknown"),
                "建议": "1) 检查参数是否合理 2) 减小 resolution 3) 检查输入文件完整性",
            }, ensure_ascii=False, indent=2)

    except Exception as e:
        return json.dumps({
            "操作": "地面点滤波(PDAL CSF)",
            "状态": "失败",
            "错误": f"Subprocess fallback 异常: {str(e)}",
            "建议": "请确保 Miniconda Python 环境已安装 PDAL: conda install -c conda-forge pdal python-pdal",
        }, ensure_ascii=False, indent=2)


@tool
def ground_filter_pdal(
    input_file: str,
    output_ground: str,
    output_nonground: str,
    resolution: float = 1.0,
    threshold: float = 0.5,
    rigidness: int = 2,
    iterations: int = 500,
) -> str:
    """
    地面点滤波（PDAL C++ 工业实现）。
    使用 PDAL filters.csf —— Zhang 2016 布料模拟滤波的官方 C++ 实现。

    【与 ground_filter (自研CSF) 的区别】
    - PDAL 版：C++ 实现，无网格限制，含坡度后处理，精度高（实测 F1=0.61 vs 自研 0.17）
    - 自研版：纯 Python，有 2000×2000 网格限制，速度快但精度受限
    - 推荐：精度优先选 PDAL，速度优先选自研

    【PDAL 参数指南 (与自研CSF参数空间不完全相同)】
    - PDAL默认值 (res=1.0, thr=0.5, rig=1) 是良好起点
    - 精细地形/高密度(>5pts/m²): res=0.5~1.0, thr=0.2~0.5, rig=2~3
    - 中等密度(1-5pts/m²): res=1.0~2.0, thr=0.3~0.5, rig=1~2
    - 低密度/稀疏(<1pts/m²): res=1.5~3.0, thr=0.5~1.0, rig=1
    - 陡峭地形: rig=1（软布料），res不宜超过3.0（PDAL含坡度后处理，细分辨率常更优）
    - 注意：PDAL CSF与自研CSF参数不可互换——同一组参数在两套实现上结果差异显著

    Args:
        input_file: 输入 LAS/LAZ 文件路径
        output_ground: 地面点输出路径 (.las)
        output_nonground: 非地面点输出路径 (.las)
        resolution: 布料网格分辨率（米），越小越精细。推荐 0.5~2.0
        threshold: 分类距离阈值（米），点到布料距离<此值=地面。推荐 0.2~0.5
        rigidness: 布料刚性 1=软(陡坡) 2=中等 3=硬(平地)
        iterations: 最大迭代次数，默认 500

    Returns:
        JSON 格式的处理结果，包含地面点数量、参数、耗时等
    """
    import laspy
    from tools.pointcloud_tools import _read_las, _safe_filename

    if not _PDAL_AVAILABLE:
        # 尝试通过 Miniconda Python 子进程调用 PDAL
        return _ground_filter_pdal_subprocess(
            input_file, output_ground, output_nonground,
            resolution, threshold, rigidness, iterations,
        )

    las = _read_las(input_file)
    n_total = len(las.xyz)
    output_ground = _safe_filename(output_ground)
    output_nonground = _safe_filename(output_nonground)

    t0 = time.time()
    try:
        # PDAL pipeline: Reader → CSF filter → 分别写地面/非地面
        # Step 1: 完整分类（输出含 classification 维度）
        full_out = str(Path(output_ground).with_suffix('.classified.las'))

        pipeline = (
            pdal.Reader(input_file)
            | pdal.Filter.csf(
                resolution=resolution,
                threshold=threshold,
                rigidness=rigidness,
                iterations=iterations,
            )
            | pdal.Writer(full_out, forward='all')
        )
        pipeline.execute()

        # Step 2: 分离地面/非地面
        classified = laspy.read(full_out)
        is_ground = np.asarray(classified.classification) == 2
        n_ground = int(is_ground.sum())

        # 写地面点
        ground_las = laspy.create(
            point_format=classified.header.point_format.id,
            file_version=classified.header.version,
        )
        ground_las.header.scales = classified.header.scales
        ground_las.header.offsets = classified.header.offsets
        for dim in classified.point_format.dimensions:
            name = dim.name.lower()
            if hasattr(classified, name):
                vals = getattr(classified, name)
                setattr(ground_las, name, vals[is_ground])
        ground_las.write(output_ground)

        # 写非地面点
        ng_las = laspy.create(
            point_format=classified.header.point_format.id,
            file_version=classified.header.version,
        )
        ng_las.header.scales = classified.header.scales
        ng_las.header.offsets = classified.header.offsets
        for dim in classified.point_format.dimensions:
            name = dim.name.lower()
            if hasattr(classified, name):
                vals = getattr(classified, name)
                setattr(ng_las, name, vals[~is_ground])
        ng_las.write(output_nonground)

        # 清理中间文件
        try:
            os.remove(full_out)
        except OSError:
            pass

        elapsed = time.time() - t0

        return json.dumps({
            "操作": "地面点滤波(PDAL CSF)",
            "算法": "Cloth Simulation Filter (PDAL C++实现)",
            "输入文件": input_file,
            "总点数": n_total,
            "地面点数": n_ground,
            "非地面点数": n_total - n_ground,
            "地面点比例": f"{100*n_ground/max(n_total,1):.1f}%",
            "参数": {
                "resolution": resolution,
                "threshold": threshold,
                "rigidness": rigidness,
                "iterations": iterations,
            },
            "实现": "C++ (PDAL)",
            "优势": "无网格限制，含坡度后处理，工业级精度",
            "耗时_秒": round(elapsed, 2),
            "输出文件": {
                "地面点": output_ground,
                "非地面点": output_nonground,
            },
            "状态": "成功",
        }, ensure_ascii=False, indent=2)

    except Exception as e:
        elapsed = time.time() - t0
        return json.dumps({
            "操作": "地面点滤波(PDAL CSF)",
            "状态": "失败",
            "错误": str(e),
            "耗时_秒": round(elapsed, 2),
            "建议": "1) 检查参数是否合理 2) 减小 resolution 可能超出内存 3) 可选 fallback: ground_filter（自研CSF）",
        }, ensure_ascii=False, indent=2)


# ============================================================
# 后处理工具：孤立面片去除
# ============================================================

@tool
def remove_isolated_patches(
    input_ground: str,
    output_cleaned: str,
    min_area_m2: float = 10.0,
    connectivity: int = 8,
) -> str:
    """
    后处理：移除地面滤波结果中的孤立小面片（假阳性地面碎片）。

    【原理】
    PDAL CSF（以及大多数地面滤波算法）在建筑物边缘、植被茂密区
    可能产生离散的"地面碎片"——小面积区域被误判为地面。
    通过连通分量分析（Connected Component Analysis），
    识别并移除面积 < min_area_m2 的孤立面片，提升 Precision。

    【效果预期】
    - Precision ↑：移除虚假地面碎片
    - Recall ↓（轻微）：极少数真实小面积地面可能被误删
    - 总体 F1 ↑：Precision 的提升通常超过 Recall 损失

    【参数指南】
    - min_area_m2: 最小保留面积（m²）。城区建议 5-10m²，乡村/森林建议 10-20m²
    - connectivity: 连通性定义，8=8邻域(默认)，4=4邻域

    Args:
        input_ground: 地面滤波后的地面点 LAS 文件
        output_cleaned: 清理后的输出路径 (.las)
        min_area_m2: 最小保留面积（m²），默认 10.0
        connectivity: 连通性 4 或 8，默认 8

    Returns:
        JSON 格式的清理结果，包含移除的面片数量和点数
    """
    import laspy
    from scipy import ndimage
    from tools.pointcloud_tools import _read_las, _safe_filename

    las = _read_las(input_ground)
    xyz = las.xyz
    n_total = len(xyz)
    output_cleaned = _safe_filename(output_cleaned)

    t0 = time.time()

    try:
        # Step 1: 将点云映射到 2D 栅格
        # 使用最小点间距作为栅格分辨率
        from scipy.spatial import KDTree
        tree = KDTree(xyz[:, :2])
        distances, _ = tree.query(xyz[:, :2], k=2)
        point_spacing = float(np.median(distances[:, 1]))
        # 栅格分辨率 = 点间距的 2 倍以确保连通性
        grid_res = max(point_spacing * 2, 0.1)

        x_min, y_min = xyz[:, 0].min(), xyz[:, 1].min()
        x_max, y_max = xyz[:, 0].max(), xyz[:, 1].max()

        cols = int(np.ceil((x_max - x_min) / grid_res)) + 1
        rows = int(np.ceil((y_max - y_min) / grid_res)) + 1

        # 限制栅格大小避免内存溢出
        max_dim = 20000
        if cols > max_dim or rows > max_dim:
            grid_res = max((x_max - x_min) / max_dim, (y_max - y_min) / max_dim)
            cols = int(np.ceil((x_max - x_min) / grid_res)) + 1
            rows = int(np.ceil((y_max - y_min) / grid_res)) + 1

        # Step 2: 栅格化（二值：有点=1，无点=0）
        grid = np.zeros((rows, cols), dtype=np.uint8)
        col_idx = np.clip(((xyz[:, 0] - x_min) / grid_res).astype(int), 0, cols - 1)
        row_idx = np.clip(((xyz[:, 1] - y_min) / grid_res).astype(int), 0, rows - 1)
        grid[row_idx, col_idx] = 1

        # Step 3: 连通分量标记
        if connectivity == 4:
            structure = ndimage.generate_binary_structure(2, 1)  # 4邻域
        else:
            structure = ndimage.generate_binary_structure(2, 2)  # 8邻域

        labeled, n_components = ndimage.label(grid, structure=structure)

        # Step 4: 计算每个连通分量的面积（m²）
        cell_area_m2 = grid_res ** 2
        component_areas_m2 = np.zeros(n_components + 1, dtype=np.float64)
        for i in range(1, n_components + 1):
            component_areas_m2[i] = float(np.sum(labeled == i)) * cell_area_m2

        # 找出大分量（面积 >= min_area_m2）
        large_components = set(
            i for i in range(1, n_components + 1)
            if component_areas_m2[i] >= min_area_m2
        )

        # Step 5: 标记每个点所属的分量
        point_labels = labeled[row_idx, col_idx]  # 0 = 背景（无点栅格）, >0 = 分量ID
        keep_mask = np.array([(pl in large_components) for pl in point_labels])

        n_removed = int((~keep_mask).sum())
        n_kept = int(keep_mask.sum())
        small_components = n_components - len(large_components)

        # Step 6: 写清理后的 LAS
        cleaned_las = laspy.create(
            point_format=las.header.point_format.id,
            file_version=las.header.version,
        )
        cleaned_las.header.scales = las.header.scales
        cleaned_las.header.offsets = las.header.offsets
        for dim in las.point_format.dimensions:
            name = dim.name.lower()
            if hasattr(las, name):
                vals = getattr(las, name)
                setattr(cleaned_las, name, vals[keep_mask])
        cleaned_las.write(output_cleaned)

        elapsed = time.time() - t0

        result = {
            "操作": "孤立面片去除",
            "输入文件": input_ground,
            "输入地面点数": n_total,
            "清理后地面点数": n_kept,
            "移除点数": n_removed,
            "移除比例": f"{100*n_removed/max(n_total,1):.2f}%",
            "连通分量总数": n_components,
            "小面片数量(<面积阈值)": small_components,
            "参数": {
                "min_area_m2": min_area_m2,
                "grid_resolution_m": round(grid_res, 3),
                "connectivity": connectivity,
                "cell_area_m2": round(cell_area_m2, 4),
            },
            "耗时_秒": round(elapsed, 2),
            "输出文件": output_cleaned,
            "状态": "成功",
        }
        return json.dumps(result, ensure_ascii=False, indent=2)

    except Exception as e:
        elapsed = time.time() - t0
        return json.dumps({
            "操作": "孤立面片去除",
            "状态": "失败",
            "错误": str(e),
            "耗时_秒": round(elapsed, 2),
        }, ensure_ascii=False, indent=2)


# ============================================================
# 工具列表
# ============================================================
PDAL_TOOLS = [ground_filter_pdal, remove_isolated_patches]
