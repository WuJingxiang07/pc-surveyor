"""基线脚本共用工具函数"""
import json, time, os, sys
from pathlib import Path

import laspy
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()  # experiments/baseline/ → pc_agent/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from tools.pointcloud_tools import (
    las_info as _las_info,
    las_convert as _las_convert,
    transform_crs as _transform_crs,
    ground_filter as _ground_filter,
    generate_dem as _generate_dem,
    decimate_random as _decimate_random,
    decimate_voxel as _decimate_voxel,
    merge_point_clouds as _merge_point_clouds,
    compare_point_clouds as _compare_point_clouds,
    compute_stats as _compute_stats,
    validate_output as _validate_output,
)

# 导出原始函数（非 LangChain Tool 包装），供 baseline 脚本直接调用
las_info = _las_info.func
las_convert = _las_convert.func
transform_crs = _transform_crs.func
ground_filter = _ground_filter.func
generate_dem = _generate_dem.func
decimate_random = _decimate_random.func
decimate_voxel = _decimate_voxel.func
merge_point_clouds = _merge_point_clouds.func
compare_point_clouds = _compare_point_clouds.func
compute_stats = _compute_stats.func
validate_output = _validate_output.func

def run_baseline(name, input_file, output_dir, fn):
    """运行单个基线脚本，记录结果"""
    os.makedirs(output_dir, exist_ok=True)
    t0 = time.time()
    success = False
    error = None
    try:
        fn(input_file, output_dir)
        success = True
    except Exception as e:
        error = str(e)
    elapsed = time.time() - t0
    return {
        "场景": name,
        "方法": "传统脚本",
        "耗时_秒": round(elapsed, 2),
        "成功": success,
        "错误信息": error,
    }
