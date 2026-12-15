"""
PC-Surveyor 启动诊断
====================
不依赖 chat.py，尽量在最小环境里运行：

    python doctor.py

检查 Python / 依赖 / 文件 / 配置 / 密钥存在性 / KB / chat.py 启动。
不会打印 API Key 内容。
"""

import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
PASS, FAIL, WARN = "PASS", "FAIL", "WARN"
results = []


def add(name, status, detail=""):
    results.append((name, status, detail))
    mark = {"PASS": "[OK]  ", "FAIL": "[FAIL]", "WARN": "[WARN]"}[status]
    print(f"{mark} {name}" + (f" — {detail}" if detail else ""))


def check_file(rel, required=True):
    p = ROOT / rel
    if p.exists():
        add(rel, PASS, f"{p.stat().st_size} bytes")
        return True
    add(rel, FAIL if required else WARN, "missing")
    return False


def check_import(mod):
    try:
        m = importlib.import_module(mod)
        version = getattr(m, "__version__", "")
        add(f"import {mod}", PASS, f"version={version}" if version else "")
        return True
    except Exception as e:
        add(f"import {mod}", FAIL, f"{type(e).__name__}: {e}")
        return False


def check_keys():
    env = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env:
        add("API key", PASS, "环境变量 DEEPSEEK_API_KEY 已设置（内容不显示）")
        return True
    keys_file = ROOT / "_keys.txt"
    if not keys_file.exists():
        add("API key", FAIL, "环境变量未设置，且 _keys.txt 不存在")
        return False
    n = 0
    for line in keys_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line.split("|")[0].strip().startswith("sk-"):
            n += 1
    if n:
        add("API key", PASS, f"_keys.txt 中有 {n} 个 sk- 条目（内容不显示）")
        return True
    add("API key", FAIL, "_keys.txt 中没有 sk- 条目")
    return False


def check_config():
    path = ROOT / "config" / "agent_config.json"
    if not path.exists():
        add("config/agent_config.json", WARN, "不存在；首次运行 chat.py 会自动生成默认值")
        return
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        add("config/agent_config.json", PASS, f"keys={sorted(cfg)}")
    except Exception as e:
        add("config/agent_config.json", FAIL, f"{type(e).__name__}: {e}")


def check_kb():
    parity = ROOT / "knowledge" / "_parity_check.py"
    if not parity.exists():
        add("knowledge parity", FAIL, "knowledge/_parity_check.py missing")
        return
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "knowledge._parity_check"],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
        )
        if proc.returncode == 0:
            line = (proc.stdout or "").strip().splitlines()
            add("knowledge parity", PASS, line[0] if line else "ok")
        else:
            add("knowledge parity", FAIL, (proc.stderr or proc.stdout or "")[-500:])
    except Exception as e:
        add("knowledge parity", FAIL, f"{type(e).__name__}: {e}")


def check_quality():
    script = ROOT / "knowledge" / "_quality_check.py"
    if not script.exists():
        add("DEM quality check", FAIL, "knowledge/_quality_check.py missing")
        return
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "knowledge._quality_check"],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
        )
        if proc.returncode == 0:
            add("DEM quality check", PASS, (proc.stdout or "").strip().splitlines()[0] if proc.stdout else "ok")
        else:
            add("DEM quality check", FAIL, (proc.stderr or proc.stdout or "")[-500:])
    except Exception as e:
        add("DEM quality check", FAIL, f"{type(e).__name__}: {e}")


def check_launch_agent():
    try:
        import launch_agent  # noqa: F401
        add("import launch_agent", PASS, "旧入口可导入")
    except Exception as e:
        add("import launch_agent", FAIL, f"{type(e).__name__}: {e}")


def check_chat_startup():
    chat = ROOT / "chat.py"
    if not chat.exists():
        add("chat.py --help", FAIL, "chat.py missing")
        return
    try:
        proc = subprocess.run(
            [sys.executable, "chat.py", "--help"],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
        )
        if proc.returncode == 0:
            add("chat.py --help", PASS, "exit 0")
        else:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            add("chat.py --help", FAIL, " | ".join(detail[-6:])[-800:])
    except Exception as e:
        add("chat.py --help", FAIL, f"{type(e).__name__}: {e}")


def main():
    print("=" * 70)
    print("PC-Surveyor 启动诊断")
    print("=" * 70)
    print(f"Python : {sys.version.split()[0]}  ({sys.executable})")
    print(f"系统   : {platform.platform()}")
    print(f"项目   : {ROOT}")
    print(f"工作区 : {Path.cwd()}")
    print("-" * 70)

    required = [
        "chat.py", "launch_agent.py", "requirements.txt",
        "agent/trace.py", "agent/terminal.py", "agent/interactive.py",
        "knowledge/base.py", "knowledge/csf_rules.yaml",
        "config/__init__.py", "tools/config_tools.py",
    ]
    for rel in required:
        check_file(rel)

    for mod in ["langchain", "langchain_openai", "laspy", "yaml",
                "prompt_toolkit", "numpy", "scipy", "rasterio", "pyproj"]:
        check_import(mod)

    check_keys()
    check_config()
    check_kb()
    check_quality()
    check_launch_agent()
    check_chat_startup()

    fails = [r for r in results if r[1] == FAIL]
    warns = [r for r in results if r[1] == WARN]
    print("-" * 70)
    print(f"结果: {len(results) - len(fails) - len(warns)} PASS / {len(warns)} WARN / {len(fails)} FAIL")
    if fails:
        print("\n需要先处理：")
        for name, _, detail in fails:
            print(f"  - {name}: {detail}")
        print("\n如果是缺少依赖：")
        print(f"  {sys.executable} -m pip install -r requirements.txt")
        return 1
    print("\n启动检查通过。运行：")
    print(f"  {sys.executable} chat.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
