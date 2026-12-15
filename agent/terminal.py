"""
终端显示层
==========
把轨迹记录渲染成终端里滚动的步骤流，不做仪表盘。

原则：
  - 一行一件事，长内容截断；要看全用 /show N
  - 颜色只标记状态，不喧宾夺主
  - 终端不支持 ANSI / 非 TTY 时自动进入 plain 模式（无转义码）
  - 所有输出都经过 print(..., flush=True)，方便 prompt_toolkit 的 patch_stdout 重绘
"""

import json
import os
import sys
import textwrap
from typing import Any, Dict, List, Optional


def _enable_ansi() -> bool:
    """检测/开启 Windows VT；失败则返回 False，由调用方使用 plain 模式。"""
    if os.environ.get("PCS_PLAIN", "").lower() in ("1", "true", "yes"):
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if not sys.stdout.isatty():
        return False
    if sys.platform != "win32":
        return True
    try:
        import ctypes
        k = ctypes.windll.kernel32
        handle = k.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if not k.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        enable_vt = 0x0004
        if not (mode.value & enable_vt):
            k.SetConsoleMode(handle, mode.value | enable_vt)
            mode = ctypes.c_uint32()
            k.GetConsoleMode(handle, ctypes.byref(mode))
        return bool(mode.value & enable_vt)
    except Exception:
        return False


_ANSI = _enable_ansi()
_PLAIN = not _ANSI

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
CYAN = "\033[96m"
GRAY = "\033[90m"


def _c(text: str, code: str) -> str:
    return text if _PLAIN else f"{code}{text}{RESET}"


def _sep(width: int = 64) -> str:
    return "-" * width if _PLAIN else _c("─" * width, GRAY)


def _one_line(value: Any, limit: int = 220) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        s = value
    else:
        try:
            s = json.dumps(value, ensure_ascii=False)
        except Exception:
            s = str(value)
    s = " ".join(s.split())
    if len(s) > limit:
        s = s[: limit - 1] + "…"
    return s


class TerminalUI:
    """TraceRecorder 的 UI 适配器。"""

    def __init__(
        self,
        verbose_args: bool = True,
        show_reasoning: bool = True,
        plain: Optional[bool] = None,
    ):
        global _PLAIN
        if plain is not None:
            _PLAIN = plain
        self.plain = _PLAIN
        self.verbose_args = verbose_args
        self.show_reasoning = show_reasoning

    def rule(self, char: str = "═", width: int = 64) -> str:
        return "-" * width if self.plain else _c(char * width, GRAY)

    # ---- Recorder 回调 -------------------------------------------------
    def on_step_start(self, record: Dict[str, Any]) -> None:
        step = record.get("step", "?")
        role = record.get("role", "Agent")
        tool = record.get("tool", "?")
        role_tag = f"[{role}] " if role and role != "Agent" else ""
        args = record.get("args")
        reasoning = record.get("reasoning") or ""

        if self.plain:
            print(f"\n[step {step}] {role_tag}{tool}", flush=True)
            if self.verbose_args and args not in (None, "", {}):
                print(f"  args: {_one_line(args)}", flush=True)
            if self.show_reasoning and reasoning.strip():
                text = " ".join(reasoning.split())
                if len(text) > 600:
                    text = text[:599] + "…"
                for line in textwrap.wrap(text, width=100) or [text]:
                    print(f"  why : {line}", flush=True)
            return

        print(
            f"\n{_c('●', CYAN)} {_c(f'第 {step} 步', BOLD)}  "
            f"{_c(role_tag, BLUE)}{_c(tool, BOLD)}",
            flush=True,
        )
        if self.verbose_args and args not in (None, "", {}):
            print(f"  {_c('参数', GRAY)}  {_one_line(args)}", flush=True)
        if self.show_reasoning and reasoning.strip():
            text = " ".join(reasoning.split())
            if len(text) > 600:
                text = text[:599] + "…"
            for line in textwrap.wrap(text, width=100) or [text]:
                print(f"  {_c('理由', GRAY)}  {_c(line, DIM)}", flush=True)

    def on_step_end(self, record: Dict[str, Any]) -> None:
        status = record.get("status")
        duration = record.get("duration_s")
        summary = record.get("result_summary") or ""

        if self.plain:
            label = {"ok": "OK", "skipped": "SKIP"}.get(status, "FAIL")
            print(f"  {label:<4} {duration}s  {summary}", flush=True)
            error = record.get("error")
            if error:
                print(f"    {str(error)[:500]}", flush=True)
            return

        if status == "ok":
            mark = _c("✓", GREEN)
            label = _c("OK", GREEN)
        elif status == "skipped":
            mark = _c("−", YELLOW)
            label = _c("SKIP", YELLOW)
        else:
            mark = _c("✗", RED)
            label = _c("FAIL", RED)
        print(f"  {mark} {label}  {duration}s  {summary}", flush=True)
        error = record.get("error")
        if error:
            text = " ".join(str(error).split())
            print(f"    {_c(text[:500], RED)}", flush=True)

    def on_user_message(self, text: str) -> None:
        if self.plain:
            print("  (queued for next step)", flush=True)
        else:
            print(f"  {_c('↳ 已记录，将在下一步交给模型', GRAY)}", flush=True)

    # ---- 普通输出 ------------------------------------------------------
    def info(self, text: str) -> None:
        print(_c(text, GRAY), flush=True)

    def notice(self, text: str) -> None:
        print(f"[!] {text}" if self.plain else _c(text, YELLOW), flush=True)

    def error(self, text: str) -> None:
        print(f"[ERROR] {text}" if self.plain else _c(text, RED), flush=True)

    def model_reply(self, text: str) -> None:
        if not text:
            return
        if self.plain:
            print("\n[model]", flush=True)
        else:
            print(f"\n{_c('●', BLUE)} {_c('模型回复', BOLD)}", flush=True)
        for line in str(text).splitlines():
            print(f"  {line}", flush=True)

    def answer(self, text: str) -> None:
        """解释助手的回答（基于账本，不改变主 Agent）。"""
        if not text:
            return
        if self.plain:
            print("\n[explain]", flush=True)
        else:
            print(f"\n{_c('●', BLUE)} {_c('解释', BOLD)}", flush=True)
        for line in str(text).splitlines():
            print(f"  {line}", flush=True)

    def final_result(self, text: str) -> None:
        if not text:
            return
        if self.plain:
            print("\n[final result]", flush=True)
        else:
            print(f"\n{_c('●', GREEN)} {_c('最终结果', BOLD)}", flush=True)
        for line in str(text).splitlines():
            print(f"  {line}", flush=True)

    def summary(self, recorder: Any) -> None:
        manifest = recorder.manifest
        steps = recorder.load_steps()
        errors = [s for s in steps if s.get("status") == "error"]
        status = manifest.get("status", "?")
        print("\n" + _sep(64), flush=True)
        if self.plain:
            print(f"运行结束 [{status}]  {recorder.summary_line()}", flush=True)
            if errors:
                print("失败步骤: " + ", ".join(f"#{s['step']} {s['tool']}" for s in errors), flush=True)
            if recorder.artifacts:
                print(f"产物: {len(recorder.artifacts)} 个（/artifacts 查看血缘）", flush=True)
            print(f"报告: {recorder.report_path}", flush=True)
        else:
            color = GREEN if status == "ok" else (YELLOW if status == "aborted" else RED)
            print(
                f"{_c('运行结束', BOLD)}  {_c(status, color)}  "
                f"{_c('·', GRAY)} {recorder.summary_line()}",
                flush=True,
            )
            if errors:
                print(f"{_c('失败步骤', RED)}: " + ", ".join(
                    f"#{s['step']} {s['tool']}" for s in errors), flush=True)
            if recorder.artifacts:
                print(f"{_c('产物', GRAY)}: {len(recorder.artifacts)} 个（/artifacts 查看血缘）", flush=True)
            print(f"{_c('报告', GRAY)}: {recorder.report_path}", flush=True)
        print(_sep(64), flush=True)

    # ---- 命令输出 ------------------------------------------------------
    @staticmethod
    def steps_table(steps: List[Dict[str, Any]]) -> None:
        if not steps:
            print("（还没有步骤）", flush=True)
            return
        print(f"\n{'#':>3}  {'角色':<8} {'工具':<26} {'状态':<6} {'耗时':>7}  结果", flush=True)
        print(_sep(100), flush=True)
        for s in steps:
            status = s.get("status", "?")
            summary = _one_line(s.get("result_summary", ""), 60)
            if _PLAIN:
                print(
                    f"{s.get('step', '?'):>3}  {str(s.get('role', '')):<8} "
                    f"{str(s.get('tool', ''))[:26]:<26} {status.ljust(6)} "
                    f"{str(s.get('duration_s', '')):>6}s  {summary}",
                    flush=True,
                )
            else:
                color = GREEN if status == "ok" else RED
                print(
                    f"{s.get('step', '?'):>3}  {str(s.get('role', '')):<8} "
                    f"{str(s.get('tool', ''))[:26]:<26} {_c(status.ljust(6), color)} "
                    f"{str(s.get('duration_s', '')):>6}s  {summary}",
                    flush=True,
                )
        print(flush=True)

    @staticmethod
    def artifacts_table(artifacts: List[Dict[str, Any]], md5: bool = False) -> None:
        if not artifacts:
            print("（没有发现产物）", flush=True)
            return
        print(f"\n{'生成步骤':<8} {'工具':<24} {'大小':>10}  文件", flush=True)
        print(_sep(100), flush=True)
        from agent.trace import TraceRecorder
        for a in artifacts:
            step = f"#{a['step']}" if a.get("step") else "未追踪"
            size = TraceRecorder._human_size(a.get("size_bytes"))
            line = f"{step:<8} {str(a.get('tool', ''))[:24]:<24} {size:>10}  {a.get('path', '')}"
            print(line, flush=True)
            if md5:
                digest = TraceRecorder.artifact_md5(a.get("path", ""))
                if digest:
                    print(f"{'':<8} {'':<24} {'':>10}  md5 {digest}", flush=True)
        print(flush=True)

    @staticmethod
    def help_text() -> str:
        return (
            "命令：\n"
            "  /steps            查看全部步骤\n"
            "  /show N           展开第 N 步的完整参数与返回\n"
            "  /why N            解释第 N 步（读账本，不调模型）\n"
            "  /artifacts        查看产物由哪一步生成（/artifacts md5 带校验值）\n"
            "  /export           重新生成 report.md\n"
            "  /abort            中止当前运行\n"
            "  /apply            应用 Agent 登记的下一轮模式/场景/gate 切换\n"
            "  /discard          忽略切换请求\n"
            "  /gate on|off|all|review  交互模式：关键步骤前/每步前/每步后暂停\n"
            "  /ask <问题>       基于运行账本提问（不改变主 Agent）\n"
            "  /load <path>      加载 .las/.laz（也可直接把文件拖进终端）\n"
            "  /new              开始新任务（同一进程）\n"
            "  /quit             退出\n"
            "快捷键：ESC / Ctrl+P=暂停，Ctrl+R=切换 review，Ctrl+Q=退出\n"
            "直接输入文字：在运行中会排队，下一步交给模型；运行结束后作为新任务。"
        )
