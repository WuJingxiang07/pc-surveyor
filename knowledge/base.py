"""
轻量结构化知识库
================
把 middleware/advisor.py 里原本硬编码的 CSF / DEM 参数知识显式化为
可读、可追溯、可版本化的规则。

硬约束（v0.1）：
  recommend_csf(...)["params"] 与重构前 _csf_recommendation() 逐位一致；
  recommend_dem(...)["params"] 与重构前 _dem_recommendation() 逐位一致。
  knowledge/_parity_check.py 负责验证。

这不是完整 KG/ontology：只有"条件 → 动作"规则和 provenance。
"""

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

KB_DIR = Path(__file__).resolve().parent


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class KnowledgeBase:
    def __init__(self, kb_dir: Optional[str] = None):
        self.kb_dir = Path(kb_dir) if kb_dir else KB_DIR
        self.csf = _load_yaml(self.kb_dir / "csf_rules.yaml")
        self.dem = _load_yaml(self.kb_dir / "dem_rules.yaml")
        self.quality = _load_yaml(self.kb_dir / "quality_rules.yaml")
        self.version = str(self.csf.get("version") or self.dem.get("version") or "0.1.0")
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------
    def recommend_csf(
        self,
        terrain_type: str,
        density: float,
        roughness: float,
        z_range: float,
        log: bool = True,
    ) -> Dict[str, Any]:
        """返回 params + 命中的规则链 + provenance。"""
        base_rule = self._select_base(terrain_type)
        params = {k: v for k, v in (base_rule.get("then") or {}).items()}
        rule_ids = [base_rule.get("id", "")]
        provenance = [base_rule.get("provenance") or {}]
        rationales = [base_rule.get("rationale", "")]
        rationales_en = [base_rule.get("rationale_en", "")]

        ctx = {
            "terrain_type": terrain_type,
            "density": density,
            "roughness": roughness,
            "z_range": z_range,
        }
        for rule in self.csf.get("correction_rules") or []:
            if self._match(rule.get("when") or {}, ctx):
                self._apply(rule.get("then") or {}, params)
                rule_ids.append(rule.get("id", ""))
                provenance.append(rule.get("provenance") or {})
                rationales.append(rule.get("rationale", ""))
                rationales_en.append(rule.get("rationale_en", ""))

        self._postprocess(self.csf.get("postprocess") or {}, params)
        result = {
            "params": params,
            "rule_ids": [r for r in rule_ids if r],
            "provenance": provenance,
            "rationale": rationales,
            "rationale_en": rationales_en,
            "terrain_name_en": base_rule.get("terrain_name_en", ""),
            "kb_version": self.version,
        }
        if log:
            self._log_decision("csf", ctx, result)
        return result

    def get_dem_quality_rules(self) -> Dict[str, Any]:
        """DEM quality-gate thresholds/messages from quality_rules.yaml."""
        return (self.quality or {}).get("dem", {}) or {}

    def recommend_dem(
        self,
        spacing: float,
        terrain_type: str,
        log: bool = True,
    ) -> Dict[str, Any]:
        """返回 DEM 推荐参数（与旧 _dem_recommendation 输出一致）。"""
        spec = self.dem or {}
        formula = spec.get("formula") or {}
        multiplier = float(formula.get("base_resolution_multiplier", 2.5))
        clamp = formula.get("clamp") or {}
        digits = int(formula.get("rounding", 1))

        base_res = round(spacing * multiplier, digits)
        base_res = max(float(clamp.get("min", 0.3)), min(float(clamp.get("max", 10.0)), base_res))

        range_rule = self._select_dem_range(terrain_type)
        low_mult = float((range_rule.get("range_multipliers") or {}).get("low", 1.0))
        high_mult = float((range_rule.get("range_multipliers") or {}).get("high", 2.0))
        low_floor = float(range_rule.get("low_floor", 0.3))
        res_range = f"{max(low_floor, round(base_res * low_mult, 1))} ~ {round(base_res * high_mult, 1)}"

        dem_key = "urban" if terrain_type == "城区（含建筑）" else "default"
        dem_type = (spec.get("dem_type") or {}).get(dem_key, "DEM（全点或地面点）")
        dem_type_en = (spec.get("dem_type_en") or {}).get(dem_key, "DEM (all points or ground points)")
        params = {
            "推荐分辨率_m": base_res,
            "推荐范围_m": res_range,
            "DEM类型建议": dem_type,
            "理由": f"点间距{spacing:.2f}m，取2.5倍，考虑{terrain_type}地形特征",
        }
        result = {
            "params": params,
            "rule_ids": [range_rule.get("id", "DEM-RANGE-DEFAULT")],
            "provenance": [range_rule.get("provenance") or {}],
            "rationale_en": [range_rule.get("rationale_en", "")],
            "dem_type_en": dem_type_en,
            "kb_version": self.version,
        }
        if log:
            self._log_decision("dem", {"spacing": spacing, "terrain_type": terrain_type}, result)
        return result

    # ------------------------------------------------------------------
    # 规则匹配/执行
    # ------------------------------------------------------------------
    def _select_base(self, terrain_type: str) -> Dict[str, Any]:
        rules = self.csf.get("base_rules") or []
        for rule in rules:
            if (rule.get("when") or {}).get("terrain_type") == terrain_type:
                return rule
        for rule in rules:
            if (rule.get("when") or {}).get("terrain_type") == "*":
                return rule
        raise KeyError(f"知识库没有为地形 '{terrain_type}' 提供基值规则")

    def _select_dem_range(self, terrain_type: str) -> Dict[str, Any]:
        rules = self.dem.get("range_rules") or []
        for rule in rules:
            when = rule.get("when") or {}
            if when.get("terrain_type") == terrain_type:
                return rule
        for rule in rules:
            when = rule.get("when") or {}
            if terrain_type in (when.get("terrain_type_in") or []):
                return rule
        for rule in rules:
            if (rule.get("when") or {}).get("terrain_type") == "*":
                return rule
        return {"id": "DEM-RANGE-DEFAULT", "range_multipliers": {"low": 1.0, "high": 2.0}, "low_floor": 1.0}

    @staticmethod
    def _match(when: Dict[str, Any], ctx: Dict[str, Any]) -> bool:
        for key, expected in when.items():
            if key == "terrain_type":
                if expected != "*" and ctx.get("terrain_type") != expected:
                    return False
            elif key == "terrain_type_in":
                if ctx.get("terrain_type") not in (expected or []):
                    return False
            elif key.endswith("_lt"):
                if not (float(ctx.get(key[:-3], 0)) < float(expected)):
                    return False
            elif key.endswith("_lte"):
                if not (float(ctx.get(key[:-4], 0)) <= float(expected)):
                    return False
            elif key.endswith("_gt"):
                if not (float(ctx.get(key[:-3], 0)) > float(expected)):
                    return False
            elif key.endswith("_gte"):
                if not (float(ctx.get(key[:-4], 0)) >= float(expected)):
                    return False
            else:
                if ctx.get(key) != expected:
                    return False
        return True

    @staticmethod
    def _apply(then: Dict[str, Any], params: Dict[str, Any]) -> None:
        for key, factor in (then.get("multiply") or {}).items():
            params[key] = params[key] * factor
        for key, amount in (then.get("decrement") or {}).items():
            params[key] = params[key] - amount
        for key, floor in (then.get("floor") or {}).items():
            params[key] = max(params[key], floor)
        for key, value in (then.get("set") or {}).items():
            params[key] = value

    @staticmethod
    def _postprocess(spec: Dict[str, Any], params: Dict[str, Any]) -> None:
        for key, rule in (spec.get("clamp_round") or {}).items():
            if key not in params:
                continue
            value = max(float(rule.get("min", params[key])), min(float(rule.get("max", params[key])), params[key]))
            params[key] = round(value, int(rule.get("digits", 1)))

    # ------------------------------------------------------------------
    # 决策日志（旁路，不改变工具返回）
    # ------------------------------------------------------------------
    def _log_decision(self, kind: str, inputs: Dict[str, Any], result: Dict[str, Any]) -> None:
        path = os.environ.get("PCS_KB_LOG", "").strip()
        if not path:
            return
        item = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "kind": kind,
            "inputs": inputs,
            "params": result.get("params"),
            "rule_ids": result.get("rule_ids"),
            "provenance": result.get("provenance"),
            "kb_version": result.get("kb_version"),
        }
        try:
            parent = Path(path).parent
            parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass


_KB: Optional[KnowledgeBase] = None
_KB_LOCK = threading.Lock()


def get_kb() -> KnowledgeBase:
    global _KB
    if _KB is None:
        with _KB_LOCK:
            if _KB is None:
                _KB = KnowledgeBase()
    return _KB


def reset_kb() -> None:
    global _KB
    with _KB_LOCK:
        _KB = None
