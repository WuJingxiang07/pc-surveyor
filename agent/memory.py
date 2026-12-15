"""
Agent 记忆模块 (Error Memory + Plan Tracking)
=============================================
为 LLM Agent 提供跨轮次的错误记忆和计划追踪能力。

设计思路（参考 GISclaw 的 Error Memory）：
  - Agent 每次工具调用失败后，记录失败参数+原因
  - 下次尝试前，Agent 可以查询"这个参数组合之前失败过吗？"
  - 避免 Agent 在同一个参数空间反复撞墙

与 GISclaw 的区别：
  - GISclaw 在沙箱环境中持久化错误日志
  - 本系统在单次会话内维护内存字典 + 可选 JSON 文件跨会话持久化
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class ErrorMemory:
    """
    错误记忆库。

    记录每次工具调用的失败信息，提供查询接口帮助 Agent 避免重蹈覆辙。
    支持内存模式（单次会话）和持久化模式（JSON文件）。
    """

    def __init__(self, persist_path: Optional[str] = None):
        """
        Args:
            persist_path: JSON文件路径。None = 仅内存模式。
        """
        self._failures: List[Dict] = []
        self._successes: List[Dict] = []
        self._plan: List[str] = []
        self._plan_completed: List[str] = []
        self._persist_path = persist_path

        if persist_path and os.path.exists(persist_path):
            try:
                with open(persist_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self._failures = data.get("failures", [])
                    self._successes = data.get("successes", [])
            except Exception:
                pass

    # === 记录接口 ===

    def record_failure(self, tool: str, params: dict, error: str):
        """记录一次失败的工具调用"""
        entry = {
            "tool": tool,
            "params": params,
            "error": str(error)[:300],
        }
        self._failures.append(entry)
        self._maybe_persist()

    def record_success(self, tool: str, params: dict, key_result: str = ""):
        """记录一次成功的工具调用"""
        entry = {
            "tool": tool,
            "params": params,
            "key_result": key_result[:200],
        }
        self._successes.append(entry)
        self._maybe_persist()

    # === 查询接口 ===

    def check_similar_failure(self, tool: str, params: dict) -> Optional[str]:
        """
        检查是否有类似的失败记录。

        Returns:
            失败原因描述（如果有），否则 None
        """
        for entry in reversed(self._failures[-20:]):  # 只看最近20条
            if entry["tool"] != tool:
                continue
            # 参数相似度判断（简单重叠度）
            ep = entry["params"]
            overlap = 0
            total = 0
            for k, v in params.items():
                total += 1
                if k in ep and self._values_similar(v, ep[k]):
                    overlap += 1
            if total > 0 and overlap / total >= 0.5:
                return (
                    f"[警告] 类似参数之前失败过：{entry['params']}\n"
                    f"   失败原因：{entry['error']}\n"
                    f"   建议：调整参数方向，避免重复相同错误"
                )
        return None

    def get_failure_summary(self, tool: Optional[str] = None) -> str:
        """获取失败统计摘要"""
        if tool:
            relevant = [f for f in self._failures if f["tool"] == tool]
        else:
            relevant = self._failures

        if not relevant:
            return "无失败记录"

        # 按工具聚合
        from collections import Counter
        tool_counts = Counter(f["tool"] for f in relevant)
        lines = [f"共 {len(relevant)} 次失败"]
        for t, c in tool_counts.most_common():
            # 收集该工具尝试过的参数
            params_tried = [f["params"] for f in relevant if f["tool"] == t]
            lines.append(f"  {t}: {c}次失败，尝试过参数: {params_tried}")
        return "\n".join(lines)

    def get_success_count(self, tool: Optional[str] = None) -> int:
        if tool:
            return sum(1 for s in self._successes if s["tool"] == tool)
        return len(self._successes)

    # === 计划追踪 ===

    def set_plan(self, steps: List[str]):
        """设定当前任务计划"""
        self._plan = steps
        self._plan_completed = []

    def mark_step_done(self, step: str):
        """标记计划中的某步已完成"""
        if step not in self._plan_completed:
            self._plan_completed.append(step)

    def get_pending_steps(self) -> List[str]:
        """获取未完成的计划步骤"""
        return [s for s in self._plan if s not in self._plan_completed]

    def is_plan_complete(self) -> bool:
        """计划是否全部完成"""
        return len(self.get_pending_steps()) == 0

    # === 持久化 ===

    def _maybe_persist(self):
        if self._persist_path:
            try:
                Path(self._persist_path).parent.mkdir(parents=True, exist_ok=True)
                with open(self._persist_path, 'w', encoding='utf-8') as f:
                    json.dump({
                        "failures": self._failures[-100:],  # 只保留最近100条
                        "successes": self._successes[-100:],
                    }, f, ensure_ascii=False, indent=2)
            except Exception:
                pass

    # === 辅助 ===

    @staticmethod
    def _values_similar(v1, v2) -> bool:
        """判断两个参数值是否相似"""
        if v1 == v2:
            return True
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            if v1 == 0 and v2 == 0:
                return True
            if max(abs(v1), abs(v2)) == 0:
                return True
            return abs(v1 - v2) / max(abs(v1), abs(v2)) < 0.3  # 30%以内算相似
        return False


# ============================================================
# 全局单例（跨工具调用共享）
# ============================================================

_memory_instance: Optional[ErrorMemory] = None


def get_memory(persist_path: Optional[str] = None) -> ErrorMemory:
    global _memory_instance
    if _memory_instance is None:
        _memory_instance = ErrorMemory(persist_path=persist_path)
    return _memory_instance


def reset_memory():
    global _memory_instance
    _memory_instance = None
