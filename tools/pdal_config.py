# -*- coding: utf-8 -*-
"""PDAL 环境自动发现 — tools 和 experiments 共用"""
import os, sys, subprocess
from pathlib import Path


def find_pdal_python():
    """自动发现安装了 PDAL 的 Python 解释器。返回路径字符串或 None。"""
    # 1. 环境变量覆盖
    env = os.environ.get("PDAL_PYTHON", "")
    if env and Path(env).exists():
        return env

    # 2. 当前 Python 是否已装 PDAL
    try:
        subprocess.run(
            [sys.executable, "-c", "import pdal"],
            capture_output=True, timeout=5, check=True,
        )
        return sys.executable
    except Exception:
        pass

    # 3. 常见 conda 路径
    home = Path.home()
    if sys.platform == "win32":
        candidates = [
            home / "miniconda3" / "python.exe",
            home / "miniconda" / "python.exe",
            home / "Anaconda3" / "python.exe",
        ]
    else:
        candidates = [
            home / "miniconda3" / "bin" / "python",
            home / "miniconda" / "bin" / "python",
            home / "anaconda3" / "bin" / "python",
            Path("/opt/conda/bin/python"),
        ]

    for py in candidates:
        if py.exists():
            try:
                subprocess.run(
                    [str(py), "-c", "import pdal"],
                    capture_output=True, timeout=5, check=True,
                )
                return str(py)
            except Exception:
                pass

    # 4. 系统 python
    for cmd in ["python3", "python"]:
        try:
            subprocess.run(
                [cmd, "-c", "import pdal"],
                capture_output=True, timeout=5, check=True,
            )
            return cmd
        except Exception:
            pass

    return None


def find_project_python():
    """自动发现安装了 langchain 的 Python 解释器。"""
    # 1. 当前 Python 是否已装 langchain
    try:
        import langchain  # noqa
        return sys.executable
    except ImportError:
        pass

    # 2. 常见路径
    home = Path.home()
    candidates = []
    if sys.platform == "win32":
        for ver in ["39", "310", "311", "312", "313"]:
            candidates.append(
                Path(os.environ.get("LOCALAPPDATA", ""))
                / "Programs" / "Python" / f"Python{ver}" / "python.exe"
            )

    for py in candidates:
        if py.exists():
            try:
                subprocess.run(
                    [str(py), "-c", "import langchain"],
                    capture_output=True, timeout=5, check=True,
                )
                return str(py)
            except Exception:
                pass

    # 3. 系统 python
    for cmd in ["python3", "python"]:
        try:
            subprocess.run(
                [cmd, "-c", "import langchain"],
                capture_output=True, timeout=5, check=True,
            )
            return cmd
        except Exception:
            pass

    return sys.executable
