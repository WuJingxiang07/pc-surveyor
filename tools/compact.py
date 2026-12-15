"""
工具输出精简模块
================
解决 LLM 上下文膨胀问题：真实点云任务中，22个工具的完整JSON返回会
快速占满上下文窗口。本模块提供精简模式——Agent只看到关键摘要，
完整JSON写入日志文件供调试。

使用方式：
  from tools.compact import compact_result, set_compact_mode
  set_compact_mode(True)  # 开启精简模式

设计原则：
  - Agent 只需要知道：成功/失败 + 核心数字 + 输出文件路径
  - 详细统计（坐标范围、分布等）写日志，Agent不需要知道
  - 如果失败，保留完整错误信息（Agent 需要诊断）
"""

import json
import os
import time
from pathlib import Path
from functools import wraps
from typing import Optional

# 全局开关
_COMPACT_MODE = True
_LOG_DIR = None


def set_compact_mode(enabled: bool = True, log_dir: Optional[str] = None):
    """开启/关闭精简模式"""
    global _COMPACT_MODE, _LOG_DIR
    _COMPACT_MODE = enabled
    if log_dir:
        _LOG_DIR = log_dir


def get_log_dir() -> str:
    """获取日志目录"""
    if _LOG_DIR:
        return _LOG_DIR
    return "data/processed/tool_logs"


def _compact_json(full_result: dict, status: str = "成功") -> dict:
    """
    从完整JSON结果中提取关键摘要。
    根据工具类型智能选择保留哪些字段。
    """
    compact = {"状态": status}

    # 点云操作类工具
    if "点数" in full_result:
        compact["点数"] = full_result["点数"]
    if "总点数" in full_result:
        n = full_result["总点数"]
        compact["总点数"] = n
        if "地面点数" in full_result:
            compact["地面点数"] = full_result["地面点数"]
            compact["地面点比例"] = full_result.get("地面点比例", "?")
    if "原始点数" in full_result and "保留点数" in full_result:
        compact["点数变化"] = f"{full_result['原始点数']} → {full_result['保留点数']}"
        compact["保留比例"] = full_result.get("保留比例", "?")

    # 输出文件路径
    if "输出文件" in full_result:
        out = full_result["输出文件"]
        if isinstance(out, dict):
            compact["输出"] = {k: os.path.basename(v) if isinstance(v, str) else v
                            for k, v in out.items()}
        else:
            compact["输出"] = os.path.basename(str(out))
    elif "输出文件" in full_result:
        compact["输出"] = os.path.basename(str(full_result.get("输出文件", "")))

    # 压缩/转换类
    if "压缩比" in full_result:
        compact["压缩比"] = full_result["压缩比"]
    if "输入大小_MB" in full_result and "输出大小_MB" in full_result:
        compact["大小变化"] = f"{full_result['输入大小_MB']}MB → {full_result['输出大小_MB']}MB"

    # 坐标转换类
    if "目标EPSG" in full_result:
        compact["目标EPSG"] = full_result["目标EPSG"]
    if "源CRS" in full_result:
        compact["源CRS"] = str(full_result["源CRS"])[:50]

    # DEM/栅格类
    if "分辨率_米" in full_result:
        compact["分辨率"] = f"{full_result['分辨率_米']}m"
    if "栅格尺寸" in full_result:
        compact["栅格"] = full_result["栅格尺寸"]
    if "高程统计" in full_result:
        es = full_result["高程统计"]
        compact["高程范围"] = f"{es.get('最小值','?')}~{es.get('最大值','?')}m"

    # 质量评估类
    if "质量等级" in full_result:
        compact["质量等级"] = full_result["质量等级"]
    if "评分" in full_result:
        compact["评分"] = full_result["评分"]

    # 文件验证类
    if "文件类型" in full_result:
        compact["文件类型"] = full_result["文件类型"]
    if "文件大小_MB" in full_result:
        compact["大小"] = f"{full_result['文件大小_MB']}MB"

    # 保留操作类型
    if "操作" in full_result:
        compact["操作"] = full_result["操作"][:60]

    # 保留参数（精简版）
    if "参数" in full_result:
        params = full_result["参数"]
        if isinstance(params, dict) and len(params) <= 5:
            compact["参数"] = params

    return compact


def compact_tool_result(tool_name: str, result_str: str) -> str:
    """
    处理工具返回的JSON字符串，转换为精简版本。

    Args:
        tool_name: 工具名称
        result_str: 工具返回的完整JSON字符串

    Returns:
        精简后的JSON字符串（Agent看到的内容）
    """
    if not _COMPACT_MODE:
        return result_str

    try:
        full_result = json.loads(result_str)
    except json.JSONDecodeError:
        return result_str  # 不是JSON，保持原样

    if not isinstance(full_result, dict):
        return result_str

    # 如果已经失败，保留完整错误信息
    status = full_result.get("状态", full_result.get("status", ""))
    if status in ("失败", "警告", "error", "failed"):
        return json.dumps(full_result, ensure_ascii=False, indent=2)

    # 写入完整日志
    log_dir = get_log_dir()
    os.makedirs(log_dir, exist_ok=True)
    timestamp = int(time.time() * 1000)
    log_file = os.path.join(log_dir, f"{tool_name}_{timestamp}.json")
    try:
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(full_result, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    # 构建精简结果
    compact = _compact_json(full_result, status if status else "成功")
    compact["_详细日志"] = log_file

    return json.dumps(compact, ensure_ascii=False, indent=2)


# ============================================================
# 工具包装器（装饰每个 @tool 函数）
# ============================================================

def wrap_tool_for_compact(tool_func):
    """
    装饰器：包装 LangChain @tool 函数，自动精简输出。
    用法：在 @tool 装饰之后使用。

    @tool
    def my_tool(...) -> str:
        return json.dumps(...)

    my_tool = wrap_tool_for_compact(my_tool)
    """
    @wraps(tool_func)
    def wrapper(*args, **kwargs):
        result = tool_func(*args, **kwargs)
        if _COMPACT_MODE:
            tool_name = getattr(tool_func, 'name', tool_func.__name__)
            return compact_tool_result(tool_name, result)
        return result
    # 保留原函数的属性（LangChain需要）
    wrapper.name = getattr(tool_func, 'name', tool_func.__name__)
    wrapper.description = getattr(tool_func, 'description', '')
    wrapper.args_schema = getattr(tool_func, 'args_schema', None)
    wrapper.func = wrapper  # LangChain Tool 需要 .func 属性
    return wrapper


def apply_compact_to_tools(tools: list) -> list:
    """对工具列表应用精简包装"""
    wrapped = []
    for t in tools:
        try:
            wrapped.append(wrap_tool_for_compact(t))
        except Exception:
            wrapped.append(t)  # 包装失败就保留原样
    return wrapped
