"""
Advisor 反馈学习模块 (Advisor Feedback Learning)
==============================================
将参数推荐引擎从静态规则升级为记忆闭环：

闭环路径:
  1. Agent 调用 recommend_pipeline_params → 获取推荐参数
  2. Agent 使用推荐参数 → 失败 → record_failure
  3. Error Memory 积累同类地形多次失败
  4. recommend_pipeline_params 下次同类地形 → 查询 Error Memory
  5. 检测到失败模式 → 修正参数 → 避开失败区间
  6. 形成 "Memory → Advisor → Execution → Memory" 学习闭环

论文价值:
  - 从"静态规则映射"升级为"经验驱动的自适应推荐"
  - 系统运行越多越准确（持续学习）
  - 体现 Agent 记忆机制的实际效用
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
from langchain.tools import tool

# 导入现有的 advisor 核心函数
from middleware.advisor import (
    _compute_terrain_fingerprint,
    _classify_terrain,
    _csf_reasoning,
)


# ============================================================
# 参数修正表 (Parameter Correction Table)
# ============================================================

class ParameterCorrectionTable:
    """
    持久化的参数修正表。

    记录每个地形类型中哪些参数区间会导致失败，
    下次推荐时自动避开这些区间。

    与 Error Memory 的区别:
      - Error Memory: 记录具体失败实例（工具+参数+原因），单次会话
      - Correction Table: 聚合失败模式（地形→参数区间），跨会话持久化
    """

    def __init__(self, persist_path: Optional[str] = None):
        self._corrections: Dict[str, Dict] = defaultdict(lambda: {
            "avoid_zones": [],      # 需要避开的参数区间
            "preferred_zones": [],  # 验证有效的参数区间
            "failure_count": 0,
            "success_count": 0,
            "last_updated": "",
        })
        self._persist_path = persist_path
        self._load()

    def _load(self):
        if self._persist_path and os.path.exists(self._persist_path):
            try:
                with open(self._persist_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for terrain, v in data.items():
                        self._corrections[terrain] = v
            except Exception:
                pass

    def save(self):
        if self._persist_path:
            try:
                Path(self._persist_path).parent.mkdir(parents=True, exist_ok=True)
                with open(self._persist_path, 'w', encoding='utf-8') as f:
                    json.dump(dict(self._corrections), f, ensure_ascii=False, indent=2)
            except Exception:
                pass

    def add_avoid_zone(self, terrain_type: str, param_name: str,
                       min_val: float, max_val: float, reason: str = ""):
        """添加一个需要避开的参数区间"""
        entry = self._corrections[terrain_type]
        zone = {
            "param": param_name,
            "min": round(min_val, 2),
            "max": round(max_val, 2),
            "reason": reason,
        }
        # 检查是否与已有区间重叠，合并
        merged = False
        for existing in entry["avoid_zones"]:
            if existing["param"] == param_name:
                if not (max_val < existing["min"] or min_val > existing["max"]):
                    existing["min"] = min(existing["min"], min_val)
                    existing["max"] = max(existing["max"], max_val)
                    existing["reason"] += f"; {reason}" if reason else ""
                    merged = True
                    break
        if not merged:
            entry["avoid_zones"].append(zone)
        entry["failure_count"] += 1
        self.save()

    def add_preferred_zone(self, terrain_type: str, param_name: str,
                           min_val: float, max_val: float):
        """添加一个验证有效的参数区间"""
        entry = self._corrections[terrain_type]
        entry["preferred_zones"].append({
            "param": param_name,
            "min": round(min_val, 2),
            "max": round(max_val, 2),
        })
        entry["success_count"] += 1
        self.save()

    def get_terrain_corrections(self, terrain_type: str) -> Dict:
        """获取某地形类型的全部修正信息"""
        return dict(self._corrections.get(terrain_type, {
            "avoid_zones": [],
            "preferred_zones": [],
            "failure_count": 0,
            "success_count": 0,
        }))

    def is_in_avoid_zone(self, terrain_type: str, param_name: str, value: float) -> Tuple[bool, str]:
        """检查某个参数值是否在避开区间内"""
        entry = self._corrections.get(terrain_type, {})
        for zone in entry.get("avoid_zones", []):
            if zone["param"] == param_name and zone["min"] <= value <= zone["max"]:
                return True, zone.get("reason", "历史失败记录")
        return False, ""

    def get_safe_range(self, terrain_type: str, param_name: str,
                       default_min: float, default_max: float) -> Tuple[float, float]:
        """
        获取安全的参数范围（避开已知失败区间）。

        Args:
            terrain_type: 地形类型
            param_name: 参数名
            default_min: 默认最小值
            default_max: 默认最大值

        Returns:
            (safe_min, safe_max) 安全范围
        """
        entry = self._corrections.get(terrain_type, {})
        avoid_ranges = []
        for zone in entry.get("avoid_zones", []):
            if zone["param"] == param_name:
                avoid_ranges.append((zone["min"], zone["max"]))

        if not avoid_ranges:
            return default_min, default_max

        # 合并避开区间，找到安全区间
        avoid_ranges.sort()
        safe_min, safe_max = default_min, default_max

        # 如果有多个避开区间覆盖了整个默认范围，偏移到范围外
        for a_min, a_max in avoid_ranges:
            if a_min <= safe_min and a_max >= safe_max:
                # 整个范围都被排除，需要偏移
                span = default_max - default_min
                if a_max < (default_min + default_max) / 2:
                    safe_min = a_max + span * 0.1
                    safe_max = safe_min + span
                else:
                    safe_max = a_min - span * 0.1
                    safe_min = safe_max - span
            elif a_min <= safe_min < a_max:
                safe_min = a_max + (default_max - default_min) * 0.1
            elif a_min < safe_max <= a_max:
                safe_max = a_min - (default_max - default_min) * 0.1

        safe_min = max(0.01, safe_min)
        safe_max = max(safe_min + 0.01, safe_max)

        return safe_min, safe_max


# ============================================================
# 全局单例
# ============================================================

_correction_table: Optional[ParameterCorrectionTable] = None

DEFAULT_CORRECTION_PATH = str(Path(__file__).resolve().parent.parent / "data" / "advisor_corrections.json")


def get_correction_table(persist_path: Optional[str] = None) -> ParameterCorrectionTable:
    global _correction_table
    if _correction_table is None:
        _correction_table = ParameterCorrectionTable(
            persist_path=persist_path or DEFAULT_CORRECTION_PATH
        )
    return _correction_table


def reset_correction_table():
    global _correction_table
    _correction_table = None


# ============================================================
# 工具1：从 Error Memory 学习并更新 Advisor
# ============================================================

@tool
def learn_from_failures(file_path: str = "", terrain_type: str = "") -> str:
    """
    从当前会话的失败记录中学习，更新参数推荐引擎。
    在任务完成后调用，将本次会话的经验持久化到 Advisor 的修正表中。

    学习逻辑：
    1. 从 Error Memory 中提取所有与地形相关的失败记录
    2. 对于同类地形上的重复失败（≥2次），在修正表中添加"避开区间"
    3. 对于成功的参数组合，添加到"有效区间"

    Args:
        file_path: 处理的点云文件路径（用于识别地形类型，可选）
        terrain_type: 地形类型名称（如已知，可直接传入）
    """
    from agent.memory import get_memory

    mem = get_memory()
    ct = get_correction_table()

    if not mem._failures:
        return json.dumps({
            "操作": "学习",
            "状态": "无新数据",
            "消息": "当前会话无失败记录，Advisor未更新",
        }, ensure_ascii=False, indent=2)

    # 如果提供了文件路径，获取地形类型
    detected_terrain = terrain_type
    if file_path and os.path.exists(file_path) and not terrain_type:
        try:
            import laspy
            las = laspy.read(file_path)
            fp = _compute_terrain_fingerprint(las.xyz)
            detected_terrain, _ = _classify_terrain(fp)
        except Exception:
            pass

    # 分析失败模式
    learnings = []
    tool_failures = defaultdict(list)
    for f in mem._failures:
        tool_failures[f["tool"]].append(f)

    for tool_name, failures in tool_failures.items():
        if len(failures) < 2:
            continue  # 至少2次失败才形成模式

        # 提取参数区间
        param_ranges = defaultdict(list)
        for f in failures:
            for pname, pval in f["params"].items():
                if isinstance(pval, (int, float)):
                    param_ranges[pname].append(float(pval))

        terrain = detected_terrain or "未知地形"
        for pname, values in param_ranges.items():
            if len(values) >= 2:
                pmin, pmax = min(values), max(values)
                # 扩展区间10%以覆盖邻近危险区域
                margin = max((pmax - pmin) * 0.1, 0.01)
                ct.add_avoid_zone(
                    terrain, pname,
                    pmin - margin, pmax + margin,
                    f"{len(values)}次失败于{tool_name}"
                )
                learnings.append({
                    "地形": terrain,
                    "工具": tool_name,
                    "参数": pname,
                    "失败区间": f"[{pmin-margin:.2f}, {pmax+margin:.2f}]",
                    "失败次数": len(values),
                })

    # 从成功记录中学习
    successes_added = 0
    for s in mem._successes:
        if s["tool"] in ("ground_filter", "ground_filter_pmf"):
            terrain = detected_terrain or "未知地形"
            for pname, pval in s["params"].items():
                if isinstance(pval, (int, float)):
                    ct.add_preferred_zone(terrain, pname, float(pval)*0.9, float(pval)*1.1)
                    successes_added += 1

    ct.save()

    return json.dumps({
        "操作": "反馈学习完成",
        "新增避开区间": len(learnings),
        "学习详情": learnings,
        "新增有效区间": successes_added,
        "修正表总条目": sum(1 for _ in ct._corrections),
        "提示": "下次同类地形将自动避开这些参数区间",
    }, ensure_ascii=False, indent=2)


# ============================================================
# 工具2：带反馈修正的参数推荐
# ============================================================

@tool
def recommend_pipeline_params_with_feedback(file_path: str, task: str = "full_pipeline") -> str:
    """
    基于地形分析推荐管线参数，同时考虑历史失败记录自动修正。

    与 recommend_pipeline_params 的区别：
    本工具会额外查询参数修正表（跨会话持久化），
    如果之前同类地形有失败记录，自动避开失败参数区间。

    Args:
        file_path: LAS/LAZ文件路径
        task: 目标任务 ("full_pipeline", "ground_filtering", "dem_generation", "decimation")
    """
    from middleware.advisor import recommend_pipeline_params, _read_las_safe

    # 1. 获取原始推荐
    raw_result = recommend_pipeline_params.invoke({"file_path": file_path, "task": task})
    try:
        params = json.loads(raw_result)
    except json.JSONDecodeError:
        params = {"原始推荐": raw_result}

    terrain_type = params.get("地形类型", "未知")

    # 2. 查询修正表
    ct = get_correction_table()
    corrections = ct.get_terrain_corrections(terrain_type)

    # 2b. GT-validated preferred zones: reuse prior successful parameters
    # (experience transfer).  Empty table -> no effect.
    preferred = corrections.get("preferred_zones", [])
    preferred_mods = []
    if preferred:
        csf_pref = params.get("CSF地面滤波", {})
        rec_pref = csf_pref.get("推荐值", {})
        for zone in preferred:
            key = zone.get("param")
            if key in rec_pref:
                val = (zone.get("min", 0) + zone.get("max", 0)) / 2.0
                if key == "rigidness":
                    val = int(round(val))
                else:
                    val = round(val, 2)
                if rec_pref[key] != val:
                    preferred_mods.append({
                        "参数": key,
                        "原值": rec_pref[key],
                        "修正为": val,
                        "来源": "GT-validated preferred zone",
                    })
                    rec_pref[key] = val

    if not corrections.get("avoid_zones") and not preferred_mods:
        params["反馈修正"] = {
            "状态": "无历史失败记录",
            "说明": f"地形'{terrain_type}'无失败记录，使用原始推荐",
        }
        return json.dumps(params, ensure_ascii=False, indent=2)

    # 3. 检查并修正 CSF 参数
    csf = params.get("CSF地面滤波", {})
    csf_recommended = csf.get("推荐值", {})

    modifications = []
    for key in ["cloth_resolution", "class_threshold"]:
        if key in csf_recommended:
            orig_val = csf_recommended[key]
            in_zone, reason = ct.is_in_avoid_zone(terrain_type, key, orig_val)
            if in_zone:
                safe_min, safe_max = ct.get_safe_range(
                    terrain_type, key,
                    orig_val * 0.5, orig_val * 2.0
                )
                new_val = round((safe_min + safe_max) / 2, 2)
                csf_recommended[key] = new_val
                modifications.append({
                    "参数": key,
                    "原值": orig_val,
                    "修正为": new_val,
                    "原因": reason,
                    "安全范围": [round(safe_min, 2), round(safe_max, 2)],
                })

    # 4. 修正 rigidness
    if "rigidness" in csf_recommended:
        orig_rig = csf_recommended["rigidness"]
        in_zone, reason = ct.is_in_avoid_zone(terrain_type, "rigidness", orig_rig)
        if in_zone:
            # rigidness 是 1-3 的整数
            new_rig = 1 if orig_rig >= 2 else 3
            csf_recommended["rigidness"] = new_rig
            modifications.append({
                "参数": "rigidness",
                "原值": orig_rig,
                "修正为": new_rig,
                "原因": reason,
            })

    params["反馈修正"] = {
        "地形": terrain_type,
        "历史失败次数": corrections.get("failure_count", 0),
        "历史成功次数": corrections.get("success_count", 0),
        "避开区间数": len(corrections.get("avoid_zones", [])),
        "优先区间": preferred_mods if preferred_mods else "无",
        "本次修正": modifications if modifications else "无需修正",
    }

    return json.dumps(params, ensure_ascii=False, indent=2)


# ============================================================
# 工具3：查看 Advisor 学习状态
# ============================================================

@tool
def get_advisor_status(dummy: str = "") -> str:
    """
    查看参数推荐引擎的学习状态——哪些地形类型有修正记录，避开了哪些参数区间。

    Args:
        dummy: 占位参数（调用时留空）
    """
    ct = get_correction_table()

    status = {
        "Advisor状态": "反馈学习已启用",
        "修正表路径": ct._persist_path or "内存模式",
        "地形类型数": len(ct._corrections),
        "详情": {},
    }

    for terrain, entry in ct._corrections.items():
        status["详情"][terrain] = {
            "失败次数": entry["failure_count"],
            "成功次数": entry["success_count"],
            "避开区间": [
                f"{z['param']}: [{z['min']}, {z['max']}] ({z.get('reason', '')})"
                for z in entry["avoid_zones"]
            ],
            "有效区间": [
                f"{z['param']}: [{z['min']}, {z['max']}]"
                for z in entry["preferred_zones"]
            ],
        }

    if not ct._corrections:
        status["消息"] = "尚无学习记录。运行更多任务后，系统将从失败中学习。"

    return json.dumps(status, ensure_ascii=False, indent=2)


# ============================================================
# 工具列表（供外部导入）
# ============================================================

ADVISOR_FEEDBACK_TOOLS = [
    learn_from_failures,
    recommend_pipeline_params_with_feedback,
    get_advisor_status,
]

ADVISOR_FEEDBACK_DESCRIPTIONS = {
    "learn_from_failures": "从失败记录中学习，更新参数推荐引擎的修正表",
    "recommend_pipeline_params_with_feedback": "推荐管线参数（含历史失败反馈修正）",
    "get_advisor_status": "查看Advisor学习状态和修正记录",
}
