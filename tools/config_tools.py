"""
配置与模式工具（仅 chat.py 单 Agent 产品模式加载）
==================================================
不进入论文实验的 29 工具集；launch_agent.py / experiments 不受影响。

工具：
  - get_agent_config       读取白名单配置与可用选项
  - update_agent_config    写入持久配置（下次启动生效）
  - get_available_modes    查看 single/dual、S1-S6、gate 模式
  - request_mode_change    登记下一轮切换请求（外层 /apply 应用）
"""

import json
from typing import Any, Dict, List

from langchain.tools import tool

from config import (
    GATE_MODES,
    MODES,
    SCENARIOS,
    available_models,
    clear_mode_request,
    load_config,
    read_mode_request,
    request_mode_change as _make_mode_request,
    update_config,
)

try:
    from knowledge.base import get_kb
except Exception:  # pragma: no cover
    get_kb = None


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _options() -> Dict[str, Any]:
    return {
        "available_models": available_models(),
        "available_modes": MODES,
        "available_scenarios": [s for s in SCENARIOS if s != "chat"],
        "available_gate_modes": GATE_MODES,
        "kb_version": get_kb().version if get_kb else "",
    }


@tool
def get_agent_config() -> str:
    """Read the whitelisted agent config, available models/modes/scenarios, and KB version.

    API keys are never stored or returned.
    """
    return _safe_json({
        "config": load_config(),
        **_options(),
        "pending_mode_request": read_mode_request(),
        "note": "API keys are never stored in this config.",
    })


@tool
def update_agent_config(patch_json: str) -> str:
    """Update persistent config (takes effect on the next chat.py launch; the current run is unchanged).

    patch_json is a JSON object string. Allowed fields:
      default_model, default_base_url, default_mode, default_scenario,
      gate_mode, cross_run_memory, default_output_root, ui_style

    ui_style: "plain" (default, no ANSI) / "color" (requires ANSI support) / "auto"

    Example:
      {"default_mode": "dual", "gate_mode": "key"}
    """
    try:
        patch = json.loads(patch_json)
    except json.JSONDecodeError as e:
        return _safe_json({"ok": False, "error": f"patch_json 不是合法 JSON: {e}"})
    result = update_config(patch)
    result["note"] = "Persistent config saved; takes effect on the next launch. The current run is unchanged."
    return _safe_json(result)


@tool
def get_available_modes() -> str:
    """List available orchestration modes (single/dual), scenarios (S1-S6), gate modes, and models."""
    return _safe_json({
        "current": load_config(),
        **_options(),
        "pending_mode_request": read_mode_request(),
    })


@tool
def request_mode_change(
    mode: str = "",
    scenario: str = "",
    gate: str = "",
    reason: str = "",
) -> str:
    """Request an orchestration mode/scenario/gate change for the NEXT run.

    The request is applied only after the user confirms with /apply.
    At least one of mode/scenario/gate must be provided:
      mode: "single" or "dual"
      scenario: "S1".."S6"
      gate: "none" / "key" / "all"
      reason: short justification
    The current run is unchanged.
    """
    return _safe_json(_make_mode_request(mode=mode, scenario=scenario, gate=gate, reason=reason))


CONFIG_TOOLS = [
    get_agent_config,
    update_agent_config,
    get_available_modes,
    request_mode_change,
]
