"""PC-Surveyor 知识库（v0.1）。

对外只暴露 get_kb()；规则文件在 csf_rules.yaml / dem_rules.yaml。
"""

from .base import KnowledgeBase, get_kb, reset_kb

__all__ = ["KnowledgeBase", "get_kb", "reset_kb"]
