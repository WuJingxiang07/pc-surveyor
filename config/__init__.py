"""
Agent 配置（白名单字段，不存密钥）
================================
配置文件：config/agent_config.json（本地，gitignored）
示例：config/agent_config.example.json（提交）

只允许改这些字段：
  default_model / default_base_url / default_mode / default_scenario
  / gate_mode / cross_run_memory / default_output_root

模式切换请求（由 Agent 发起、外层确认）：
  data/config/mode_request.json
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CONFIG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CONFIG_DIR.parent
CONFIG_PATH = CONFIG_DIR / "agent_config.json"
EXAMPLE_PATH = CONFIG_DIR / "agent_config.example.json"
MODE_REQUEST_PATH = PROJECT_ROOT / "data" / "config" / "mode_request.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "default_model": "deepseek-v4-flash",
    "default_base_url": "https://api.deepseek.com/v1",
    "default_mode": "single",
    "default_scenario": "S3",
    "gate_mode": "review",
    "cross_run_memory": False,
    "default_output_root": "data/runs",
    "ui_style": "plain",
}

ALLOWED_KEYS = set(DEFAULT_CONFIG)
SCENARIOS = ["S1", "S2", "S3", "S4", "S5", "S6", "chat"]
MODES = ["single", "dual"]
GATE_MODES = ["none", "key", "all", "review"]
UI_STYLES = ["plain", "color", "auto"]


def available_models() -> List[Dict[str, str]]:
    models = []
    path = PROJECT_ROOT / "_models.txt"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 3:
                models.append({"label": parts[0], "id": parts[1], "url": parts[2]})
    if not models:
        models = [
            {"label": "DeepSeek V4-Flash (均衡)", "id": "deepseek-v4-flash",
             "url": "https://api.deepseek.com/v1"},
            {"label": "DeepSeek V4-Pro (旗舰)", "id": "deepseek-v4-pro",
             "url": "https://api.deepseek.com/v1"},
        ]
    return models


def _atomic_write(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def load_config() -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update({k: v for k, v in loaded.items() if k in ALLOWED_KEYS})
        except (OSError, json.JSONDecodeError):
            pass
    else:
        save_config(cfg)
    return cfg


def save_config(cfg: Dict[str, Any]) -> None:
    clean = {k: cfg.get(k, DEFAULT_CONFIG[k]) for k in DEFAULT_CONFIG}
    _atomic_write(CONFIG_PATH, clean)


def validate_patch(patch: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    if not isinstance(patch, dict):
        return False, "patch 必须是 JSON 对象", {}
    unknown = set(patch) - ALLOWED_KEYS
    if unknown:
        return False, f"不允许的字段: {sorted(unknown)}；允许: {sorted(ALLOWED_KEYS)}", {}

    cleaned: Dict[str, Any] = {}
    for key, value in patch.items():
        if key == "default_model":
            ids = {m["id"] for m in available_models()}
            if not isinstance(value, str) or value not in ids:
                return False, f"default_model 必须是 {sorted(ids)} 之一", {}
            cleaned[key] = value
        elif key == "default_base_url":
            if not isinstance(value, str) or not (value == "" or value.startswith(("http://", "https://"))):
                return False, "default_base_url 必须是 http(s) URL 或空字符串", {}
            if "sk-" in value:
                return False, "default_base_url 不能包含 API Key", {}
            cleaned[key] = value
        elif key == "default_mode":
            if value not in MODES:
                return False, f"default_mode 必须是 {MODES} 之一", {}
            cleaned[key] = value
        elif key == "default_scenario":
            if value not in SCENARIOS:
                return False, f"default_scenario 必须是 {SCENARIOS} 之一", {}
            cleaned[key] = value
        elif key == "gate_mode":
            if value not in GATE_MODES:
                return False, f"gate_mode 必须是 {GATE_MODES} 之一", {}
            cleaned[key] = value
        elif key == "cross_run_memory":
            if not isinstance(value, bool):
                return False, "cross_run_memory 必须是 true/false", {}
            cleaned[key] = value
        elif key == "default_output_root":
            if not isinstance(value, str):
                return False, "default_output_root 必须是相对路径", {}
            p = value.replace("\\", "/").strip().strip("/")
            if p.startswith("./"):
                p = p[2:]
            parts = Path(p).parts
            if not p or ".." in parts or not p.startswith("data/runs"):
                return False, "default_output_root 必须是 data/runs 或其子目录", {}
            cleaned[key] = p
        elif key == "ui_style":
            if value not in UI_STYLES:
                return False, f"ui_style 必须是 {UI_STYLES} 之一", {}
            cleaned[key] = value
    return True, "", cleaned


def update_config(patch: Dict[str, Any]) -> Dict[str, Any]:
    ok, err, cleaned = validate_patch(patch)
    cfg = load_config()
    if not ok:
        return {"ok": False, "error": err, "config": cfg}
    old = dict(cfg)
    cfg.update(cleaned)
    save_config(cfg)
    return {"ok": True, "changed": cleaned, "old": old, "config": cfg}


def request_mode_change(
    mode: str = "",
    scenario: str = "",
    gate: str = "",
    reason: str = "",
) -> Dict[str, Any]:
    patch: Dict[str, Any] = {}
    if mode:
        patch["default_mode"] = mode
    if scenario:
        patch["default_scenario"] = scenario
    if gate:
        patch["gate_mode"] = gate
    if not patch:
        return {"ok": False, "error": "至少要指定 mode / scenario / gate 之一"}
    ok, err, cleaned = validate_patch(patch)
    if not ok:
        return {"ok": False, "error": err}
    request = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": cleaned.get("default_mode", ""),
        "scenario": cleaned.get("default_scenario", ""),
        "gate": cleaned.get("gate_mode", ""),
        "reason": reason.strip()[:500],
    }
    _atomic_write(MODE_REQUEST_PATH, request)
    return {"ok": True, "request": request,
            "note": "Mode change request registered for the next run; the outer layer applies it with /apply. The current run is unchanged."}


def read_mode_request() -> Optional[Dict[str, Any]]:
    if not MODE_REQUEST_PATH.exists():
        return None
    try:
        data = json.loads(MODE_REQUEST_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def clear_mode_request() -> None:
    try:
        if MODE_REQUEST_PATH.exists():
            MODE_REQUEST_PATH.unlink()
    except OSError:
        pass
