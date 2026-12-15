"""
PC-Surveyor 交互终端
====================
像 Claude Code 一样：边跑边输出，随时可以插话。

用法：
    python chat.py --data data/raw/synthetic_urban.las --scenario S1
    python chat.py --data data/raw/xxx.las --task "做地面滤波并生成DEM"
    python chat.py --list-runs
    python chat.py --inspect S6_alameda_20261101_1430
    python chat.py --inspect <run> --why 3

默认走单 Agent 单步循环（可中途插话）；
--mode dual 走原来的 Planner-Worker 编排，第一版只记录、不插话。
旧的 launch_agent.py 完全不受影响。
"""

import argparse
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from agent.terminal import TerminalUI  # noqa: E402
from agent.trace import TraceRecorder  # noqa: E402
from config import clear_mode_request, load_config, read_mode_request  # noqa: E402
from tools.config_tools import CONFIG_TOOLS  # noqa: E402

KEY_GATE_TOOLS = {"ground_filter", "ground_filter_pdal", "generate_dem", "transform_crs"}

SCENARIOS = {
    "S1": "把这份LAS点云文件用las_info读取元数据，然后转换成LAZ压缩格式，最后验证输出文件。",
    "S2": "把这份LAS点云文件转换到WGS84经纬度坐标系（EPSG:4326）。请先用las_info读取原始CRS信息，再使用transform_crs转换，最后验证输出。",
    "S3": "对这份点云做地面滤波：先用las_info分析点云特性，然后用ground_filter_pdal（PDAL CSF工业级实现）选择合适的参数（resolution, threshold, rigidness）。输出地面点和非地面点两个LAS文件，用evaluate_ground_filter评估质量，验证结果。",
    "S4": "从这份点云生成DEM和DSM：先用las_info了解点云密度，做地面滤波（ground_filter_pdal），然后用地面点生成DEM，全部点生成DSM。根据密度选择合适分辨率，验证输出。",
    "S5": "对这份点云做抽稀：先用las_info分析当前密度，先用体素抽稀再用随机抽稀，达到目标密度约10 pts/m^2。验证输出。",
    "S6": "对这份LAS点云执行完整的测绘内业处理流程：1)用las_info了解数据 2)格式转换为LAZ 3)坐标系转换（如CRS已知）4)地面滤波（ground_filter_pdal，自适应参数）5)生成DEM 6)生成统计报告。每步验证，失败则调整重试。",
}


# ============================================================
# 配置加载
# ============================================================

def load_api_key() -> Tuple[str, str]:
    env = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env:
        return env, "环境变量 DEEPSEEK_API_KEY"
    keys_file = PROJECT_ROOT / "_keys.txt"
    if keys_file.exists():
        n = 0
        for line in keys_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            key = parts[0]
            if key.startswith("sk-"):
                n += 1
                label = parts[1] if len(parts) > 1 else f"密钥 {n}"
                return key, label
    return "", ""


def load_models() -> List[Dict[str, str]]:
    models = []
    models_file = PROJECT_ROOT / "_models.txt"
    if models_file.exists():
        for line in models_file.read_text(encoding="utf-8").splitlines():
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


def resolve_model(arg: str) -> Dict[str, str]:
    for m in load_models():
        if arg == m["id"] or arg.lower() in m["label"].lower():
            return m
    return {"label": arg, "id": arg, "url": "https://api.deepseek.com/v1"}


def discover_las_files() -> List[str]:
    data_dir = PROJECT_ROOT / "data" / "raw"
    if not data_dir.exists():
        return []
    files = sorted(data_dir.rglob("*.las")) + sorted(data_dir.rglob("*.laz"))
    return [str(f.relative_to(PROJECT_ROOT)) for f in files]


def _resolve_data_path(candidate: str) -> Optional[str]:
    s = candidate.strip().strip("'\"")
    if not s:
        return None
    p = Path(s).expanduser()
    if not p.is_absolute():
        for base in (PROJECT_ROOT, Path.cwd()):
            q = base / p
            if q.exists() and q.is_file() and q.suffix.lower() in (".las", ".laz"):
                return str(q.resolve())
        return None
    if p.exists() and p.is_file() and p.suffix.lower() in (".las", ".laz"):
        return str(p.resolve())
    return None


def extract_data_path(text: str) -> Tuple[Optional[str], str]:
    """从一行输入里提取 .las/.laz 路径。

    支持终端拖拽常见形式：
        "C:\\data\\a.las"
        "C:\\data\\with spaces\\a.las" 做地面滤波
        C:/data/a.las
    返回 (绝对路径或 None, 剩余文本)。
    """
    s = text.strip()
    if not s:
        return None, ""

    # 1) 引号包住的数据文件路径（最可靠；也支持路径后接任务）
    m = re.search(r'["\']([^"\']+\.(?:las|laz))["\']', s, re.IGNORECASE)
    if m:
        path = _resolve_data_path(m.group(1))
        if path:
            rest = (s[: m.start()] + s[m.end():]).strip()
            return path, rest

    # 2) 整行就是一个路径（兼容没有引号、路径里没有空格的情况）
    whole = s.strip("'\"")
    path = _resolve_data_path(whole)
    if path:
        return path, ""

    # 3) 按空白切分，找以 .las/.laz 结尾的 token（无空格的未加引号路径）
    for token in re.split(r"\s+", s):
        token = token.strip("'\"")
        if token.lower().endswith((".las", ".laz")):
            path = _resolve_data_path(token)
            if path:
                rest = s.replace(token, "", 1).strip()
                return path, rest
    return None, s


def resolve_task_choice(text: str) -> Tuple[str, str]:
    """把 'S3' 映射成场景任务；否则原样作为自然语言任务。"""
    t = text.strip()
    if t.upper() in SCENARIOS:
        sid = t.upper()
        return SCENARIOS[sid], sid
    return t, "chat"


def pick_data_file(preset: Optional[str]) -> str:
    if preset:
        return preset
    files = discover_las_files()
    if not files:
        raise SystemExit("data/raw/ 下没有 .las/.laz 文件，请用 --data 指定路径。")
    print("\n可用数据文件：")
    for i, f in enumerate(files, 1):
        print(f"  [{i}] {f}")
    while True:
        raw = input(f"选择 [1-{len(files)}]: ").strip()
        if not raw:
            raw = "1"
        try:
            idx = int(raw)
            if 1 <= idx <= len(files):
                return files[idx - 1]
        except ValueError:
            pass
        print("  输入无效，重试。")


def pick_task(
    preset_task: Optional[str],
    preset_scenario: Optional[str],
    default_scenario: str = "S1",
) -> Tuple[str, str]:
    if preset_task:
        return preset_task, (preset_scenario or "chat")
    if preset_scenario:
        sid = preset_scenario.upper()
        if sid not in SCENARIOS:
            raise SystemExit(f"未知场景 {preset_scenario}，可选: {', '.join(SCENARIOS)}")
        return SCENARIOS[sid], sid
    print("\n场景：")
    keys = list(SCENARIOS.keys())
    for i, sid in enumerate(keys, 1):
        first = SCENARIOS[sid].split("。")[0]
        print(f"  [{i}] {sid}  {first}")
    print("  [0] 自己输入任务")
    default_idx = keys.index(default_scenario) + 1 if default_scenario in keys else 1
    raw = input(f"选择 [1-{len(keys)}，默认 {default_idx}]: ").strip() or str(default_idx)
    if raw == "0":
        task = input("任务: ").strip()
        if not task:
            raise SystemExit("任务不能为空。")
        return task, "chat"
    try:
        sid = keys[int(raw) - 1]
    except (ValueError, IndexError):
        sid = keys[default_idx - 1]
    return SCENARIOS[sid], sid


def make_run_dir(
    scenario_id: str,
    data_file: str,
    preset: Optional[str],
    output_root: str = "data/runs",
) -> Path:
    if preset:
        run_dir = Path(preset)
        if not run_dir.is_absolute():
            run_dir = PROJECT_ROOT / run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    stem = Path(data_file).stem
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sid = scenario_id or "chat"
    return PROJECT_ROOT / output_root / f"{sid}_{stem}_{ts}"


# ============================================================
# 会话
# ============================================================

class ChatSession:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.config = load_config()
        model_arg = args.model or self.config.get("default_model", "deepseek-v4-flash")
        self.model_cfg = resolve_model(model_arg)
        self.model = self.model_cfg["id"]
        self.base_url = args.base_url or self.model_cfg["url"]
        self.api_key, self.key_label = load_api_key()
        if not self.api_key:
            raise SystemExit(
                "没有找到 DeepSeek API Key。\n"
                "请设置环境变量 DEEPSEEK_API_KEY，或在 _keys.txt 写入 sk- 开头的密钥。"
            )

        ui_style = self.config.get("ui_style", "plain")
        if os.environ.get("PCS_PLAIN", "").lower() in ("1", "true", "yes") or getattr(args, "plain", False):
            ui_plain = True
        elif getattr(args, "color", False) or ui_style == "color":
            ui_plain = False
        elif ui_style == "plain":
            ui_plain = True
        else:
            ui_plain = None  # auto-detect
        self.ui = TerminalUI(plain=ui_plain)
        self.recorder: Optional[TraceRecorder] = None
        self.thread: Optional[threading.Thread] = None
        self.run_done = threading.Event()
        self.abort_event = threading.Event()
        self.message_queue: "queue.Queue[str]" = queue.Queue()

        # 命令行显式值优先；否则读 config（Agent 可用 config 工具改，下次启动生效）
        self.args.mode = args.mode or self.config.get("default_mode", "single")
        if getattr(args, "cross_run_memory", None) is None:
            self.args.cross_run_memory = bool(self.config.get("cross_run_memory", False))
        self.gate_mode = args.gate if args.gate is not None else self.config.get("gate_mode", "none")
        if getattr(args, "no_interactive", False) or not sys.stdin.isatty():
            self.gate_mode = "none"
        self.gate_pending = threading.Event()
        self.gate_response: "queue.Queue[str]" = queue.Queue()
        self.review_pending = threading.Event()
        self.review_response: "queue.Queue[str]" = queue.Queue()
        self.pause_requested = threading.Event()
        self.discussant = None
        self.default_scenario = self.config.get("default_scenario", "S3")
        self.default_output_root = self.config.get("default_output_root", "data/runs")
        self.data_file: Optional[str] = None
        self.task: Optional[str] = None
        self.scenario_id: Optional[str] = None
        self.run_dir: Optional[Path] = None
        self.session: Any = None

    # ------------------------------------------------------------------
    def banner(self) -> None:
        mode = "单 Agent（可插话）" if self.args.mode == "single" else "Planner-Worker（第一版只记录）"
        self.ui.info("")
        print(self.ui.rule("═"), flush=True)
        print(f"  PC-Surveyor | 交互模式", flush=True)
        print(f"  模型: {self.model}  |  {self.key_label}", flush=True)
        print(f"  模式: {mode}", flush=True)
        gate_desc = {
            "none": "自动执行",
            "key": "关键步骤前暂停",
            "all": "每步前暂停",
            "review": "每步后暂停，可提问/给建议",
        }.get(self.gate_mode, self.gate_mode)
        print(f"  交互: {self.gate_mode}（{gate_desc}）", flush=True)
        print(f"  数据: {self.data_file or '(未选择)'}", flush=True)
        print(f"  任务: {self.task or '(未选择)'}", flush=True)
        print(self.ui.rule("═"), flush=True)
        self.ui.info("  输入 /help 查看命令；运行中直接打字可在下一步插话。")
        self.ui.info("  快捷键: ESC / Ctrl+P 暂停 | Ctrl+R 切换 review | Ctrl+Q 退出")
        self.ui.info("  也可以直接把 .las/.laz 文件拖进终端，再输入任务。")
        self.ui.info("")

    # ------------------------------------------------------------------
    def start_run(
        self,
        task_override: Optional[str] = None,
        data_override: Optional[str] = None,
    ) -> None:
        if self.thread is not None and self.thread.is_alive():
            self.ui.notice("当前还有运行未结束。先 /abort，或等它结束。")
            return

        self.data_file = data_override or self.data_file or pick_data_file(self.args.data)
        if task_override:
            task, sid = task_override, (self.scenario_id or "chat")
        elif self.task:
            task, sid = self.task, (self.scenario_id or "chat")
        else:
            task, sid = pick_task(self.args.task, self.args.scenario, self.default_scenario)
        self.task = task
        self.scenario_id = sid

        self.run_dir = make_run_dir(
            sid, self.data_file, self.args.output_dir, self.default_output_root
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.abort_event.clear()
        self.run_done.clear()
        # 每轮用新的队列，避免上一轮未处理的插话串到新一轮
        self.message_queue = queue.Queue()
        self.review_pending.clear()
        self.review_response = queue.Queue()
        self.pause_requested.clear()
        # KB 决策日志写入本次 run 的 _trace，不改变工具返回
        os.environ["PCS_KB_LOG"] = str(self.run_dir / "_trace" / "kb_decisions.jsonl")

        try:
            from agent.agent_core import SYSTEM_PROMPT
            prompt_text = SYSTEM_PROMPT
        except Exception:
            prompt_text = ""

        self.recorder = TraceRecorder(
            run_dir=str(self.run_dir),
            mode=self.args.mode,
            model=self.model,
            task=task,
            data_file=self.data_file,
            ui=self.ui,
            project_root=str(PROJECT_ROOT),
            prompt=prompt_text,
        )

        task_input = (
            f"{task}\n\n数据文件路径: {self.data_file}\n输出目录: {self.run_dir}"
        )

        try:
            from agent.discussant import Discussant
            self.discussant = Discussant(
                self.model, self.api_key, self.base_url, self.recorder, task
            )
        except Exception:
            self.discussant = None

        print(f"\nPC-Surveyor | run = {self.run_dir.name}", flush=True)
        self.ui.info(f"任务: {task}")
        self.ui.info(f"输出: {self.run_dir}")
        self.ui.info("")

        if self.args.mode == "single":
            self.thread = threading.Thread(
                target=self._run_single,
                args=(task_input,),
                name="pc-surveyor-run",
                daemon=True,
            )
        else:
            self.thread = threading.Thread(
                target=self._run_dual,
                args=(task,),
                name="pc-surveyor-dual",
                daemon=True,
            )
        self.thread.start()

    # ------------------------------------------------------------------
    # 人工确认（gate）
    # ------------------------------------------------------------------
    def gate_enabled_for(self, tool: str) -> bool:
        if self.gate_mode == "all":
            return True
        if self.gate_mode == "key":
            return tool in KEY_GATE_TOOLS
        return False

    def review_enabled(self) -> bool:
        return self.gate_mode == "review"

    @staticmethod
    def _looks_like_question(text: str) -> bool:
        t = text.strip()
        if not t:
            return False
        if t.endswith(("?", "？")):
            return True
        keys = ("为什么", "怎么", "哪", "是否", "能否", "解释", "什么意思", "why", "how", "what")
        return any(k in t.lower() for k in keys)

    def _answer_question(self, question: str, focus: str = "") -> None:
        if self.discussant is None:
            self.ui.notice("解释助手不可用（需要真实模型配置）")
            return
        print("  … 正在根据运行账本解释", flush=True)
        try:
            answer = self.discussant.answer(question, focus=focus)
        except Exception as exc:
            self.ui.error(f"解释失败: {exc}")
            return
        self.ui.answer(answer)

    def review_pause(self, record: Dict[str, Any], manual: bool = False) -> str:
        """review 模式 / 手动暂停：可继续/给建议/提问/看账本/中止。"""
        self.review_pending.clear()
        title = "手动暂停" if manual else "步骤后暂停 (review)"
        while True:
            print("\n" + self.ui.rule("─", 64), flush=True)
            mark = "[pause]" if self.ui.plain else "⏸"
            print(
                f"{mark} {title}  #{record.get('step')} "
                f"{record.get('tool')} [{record.get('status')}] "
                f"{record.get('duration_s')}s",
                flush=True,
            )
            summary = record.get("result_summary")
            if summary:
                print(f"   结果: {summary}", flush=True)
            reasoning = record.get("reasoning")
            if reasoning:
                print(f"   模型理由: {' '.join(str(reasoning).split())[:400]}", flush=True)
            print(
                "   回车=继续 | 输入=给下一步的建议 | 带?的问题=解释 | "
                "/why N=看账本 | abort=中止",
                flush=True,
            )
            self.review_pending.set()
            while not self.abort_event.is_set():
                try:
                    raw = self.review_response.get(timeout=0.5)
                except queue.Empty:
                    continue
                self.review_pending.clear()
                text = str(raw).strip()
                low = text.lower()
                if text in ("", "c", "continue", "继续", "y", "ok"):
                    return "continue"
                if low in ("abort", "stop", "停止", "中止"):
                    return "abort"
                if text.startswith("/gate"):
                    self.handle_command(text)
                    if not self.review_enabled():
                        return "continue"
                    break
                if text.startswith("/why"):
                    n_text = text[4:].strip()
                    try:
                        n = int(n_text) if n_text else int(record.get("step") or 0)
                    except ValueError:
                        n = int(record.get("step") or 0)
                    if self.recorder is not None and n:
                        print("\n" + self.recorder.explain_step(n) + "\n", flush=True)
                    break
                if self._looks_like_question(text):
                    self._answer_question(
                        text,
                        focus=f"上一步 #{record.get('step')} {record.get('tool')}",
                    )
                    break
                # 非问题的自然语言 → 作为下一步建议交给模型
                self.message_queue.put(text)
                print("   → 已把建议交给模型，继续下一步", flush=True)
                return "continue"
            if self.abort_event.is_set():
                return "abort"

    def request_pause(self) -> None:
        """ESC / Ctrl+P：在下一步模型决策前暂停。"""
        if self.thread is None or not self.thread.is_alive():
            self.ui.notice("当前没有运行中的任务。")
            return
        if self.review_pending.is_set() or self.gate_pending.is_set():
            self.ui.notice("已经在暂停中。")
            return
        self.pause_requested.set()
        self.ui.notice("已请求暂停；将在当前工具结束后的下一步前停下。")

    def take_pause_request(self) -> bool:
        if self.pause_requested.is_set():
            self.pause_requested.clear()
            return True
        return False

    def manual_pause(self, record: Dict[str, Any]) -> str:
        return self.review_pause(record, manual=True)

    def _gate_hint(self, tool: str, args: Any) -> List[str]:
        if self.recorder is None:
            return []
        rec = None
        for s in reversed(self.recorder.load_steps()):
            if s.get("tool") == "recommend_pipeline_params":
                rec = s
                break
        if rec is None:
            return ["账本里还没有参数推荐步骤（模型可能自行选参）"]
        result = rec.get("result_json") or {}
        lines = [f"KB 推荐来自第 {rec.get('step')} 步（{result.get('地形类型', '?')}）"]
        csf = (result.get("CSF地面滤波") or {}).get("推荐值")
        if csf and tool in ("ground_filter", "ground_filter_pdal"):
            lines.append("KB CSF 推荐: " + json.dumps(csf, ensure_ascii=False))
            actual = args if isinstance(args, dict) else {}
            mapping = {"cloth_resolution": ("resolution", "cloth_resolution"),
                       "class_threshold": ("threshold", "class_threshold"),
                       "rigidness": ("rigidness",)}
            for rec_key, actual_keys in mapping.items():
                actual_key = next((k for k in actual_keys if k in actual), None)
                if actual_key:
                    lines.append(
                        f"  实际 {actual_key}={actual[actual_key]}"
                        f"（推荐 {rec_key}={csf.get(rec_key)}）"
                    )
        dem = result.get("DEM生成") or {}
        if tool == "generate_dem" and dem.get("推荐分辨率_m") is not None:
            lines.append(f"KB DEM 推荐分辨率: {dem.get('推荐分辨率_m')} m")
            if isinstance(args, dict) and "resolution" in args:
                lines.append(f"  实际 resolution={args.get('resolution')}")
        return lines

    @staticmethod
    def _parse_gate_overrides(text: str, args: Any) -> Optional[Dict[str, Any]]:
        """把 'resolution=1.5, rigidness=2' 解析成参数字典；无有效键值返回 None。"""
        parsed: Dict[str, Any] = {}
        for part in re.split(r"[,;\s]+", text.strip()):
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            try:
                value = float(value) if "." in value else int(value)
            except ValueError:
                pass
            parsed[key] = value
        if not parsed:
            return None
        new_args = dict(args) if isinstance(args, dict) else {}
        new_args.update(parsed)
        return new_args

    def ask_gate(self, tool: str, args: Any, reasoning: str = "") -> Tuple[str, Any]:
        """阻塞等待人工确认；返回 (execute|skip|abort, 最终参数)。"""
        self.gate_pending.clear()
        while True:
            while not self.gate_response.empty():
                self.gate_response.get_nowait()
            print("\n" + self.ui.rule("─", 64), flush=True)
            mark = "[pause]" if self.ui.plain else "⏸"
            print(f"{mark}  人工确认 · {tool}", flush=True)
            if isinstance(args, dict) and args:
                print(f"   参数: {json.dumps(args, ensure_ascii=False)}", flush=True)
            if reasoning:
                text = " ".join(str(reasoning).split())
                print(f"   理由: {text[:400]}", flush=True)
            for line in self._gate_hint(tool, args):
                print(f"   {line}", flush=True)
            print("   回车=执行 | key=value,...=改参执行 | skip=跳过 | abort=中止 | /why=看账本", flush=True)
            self.gate_pending.set()

            while not self.abort_event.is_set():
                try:
                    raw = self.gate_response.get(timeout=0.5)
                except queue.Empty:
                    continue
                self.gate_pending.clear()
                text = str(raw).strip()
                low = text.lower()
                if text in ("", "y", "yes", "ok", "执行", "继续"):
                    print("   → 按原参数执行", flush=True)
                    return "execute", args
                if low in ("skip", "n", "no", "跳过"):
                    print("   → 跳过此步骤", flush=True)
                    return "skip", args
                if low in ("abort", "stop", "停止", "中止"):
                    print("   → 中止", flush=True)
                    return "abort", args
                if text == "/why":
                    rec = None
                    for s in reversed(self.recorder.load_steps() if self.recorder else []):
                        if s.get("tool") == "recommend_pipeline_params":
                            rec = s
                            break
                    if rec:
                        print("\n" + self.recorder.explain_step(rec["step"]) + "\n", flush=True)
                    else:
                        print("   没有参数推荐步骤可解释。", flush=True)
                    break  # 重新打印 gate 提示
                if text.startswith("/gate"):
                    self.handle_command(text)
                    break
                new_args = self._parse_gate_overrides(text, args)
                if new_args is not None:
                    changed = {k: v for k, v in new_args.items()
                               if not isinstance(args, dict) or args.get(k) != v}
                    print(f"   → 人工覆盖: {json.dumps(changed, ensure_ascii=False)}", flush=True)
                    return "execute", new_args
                if self._looks_like_question(text):
                    self._answer_question(text, focus=f"待执行 {tool} {args}")
                    break  # 回答后重新显示 gate
                # 非问题的自然语言：跳过该工具，把建议交给模型下一步
                self.message_queue.put(text)
                print("   → 跳过该步骤，把意见交给模型", flush=True)
                return "skip", args
            if self.abort_event.is_set():
                return "abort", args
        # unreachable

    # ------------------------------------------------------------------
    def _run_single(self, task_input: str) -> None:
        assert self.recorder is not None
        try:
            from agent.interactive import InteractiveRunner
            runner = InteractiveRunner(
                recorder=self.recorder,
                ui=self.ui,
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url,
                task_input=task_input,
                message_queue=self.message_queue,
                abort_event=self.abort_event,
                max_iterations=self.args.max_iterations,
                max_execution_time=self.args.max_time,
                compact_mode=not self.args.no_compact,
                enable_cross_run_memory=self.args.cross_run_memory,
                gate=self,
                extra_tools=CONFIG_TOOLS,
                system_suffix=(
                    "【交互模式】用中文简要说明下一步要做什么、为什么；"
                    "如果用户插话，先回答再继续。工具参数必须是合法 JSON。"
                ),
            )
            result = runner.run()
            status = result.get("status", "error")
            output = result.get("output", "")
            if status == "ok":
                self.recorder.finish_run("ok", output)
            elif status == "aborted":
                self.recorder.finish_run("aborted", output)
            else:
                self.recorder.finish_run("error", output, error=output)
            if output and status == "ok":
                self.ui.final_result(output)
        except Exception as exc:
            tb = traceback.format_exc()
            self.ui.error(f"运行异常: {exc}")
            print(tb, flush=True)
            self.recorder.finish_run("error", str(exc), error=tb)
        finally:
            self._after_run()

    def _run_dual(self, task: str) -> None:
        assert self.recorder is not None
        try:
            from langchain_openai import ChatOpenAI
            from agent.multi_agent import (
                DualAgentOrchestrator, create_planner, create_worker,
            )
            llm = ChatOpenAI(
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url,
                temperature=0,
                timeout=120,
                max_retries=2,
            )
            planner = create_planner(llm)
            worker = create_worker(llm)
            orch = DualAgentOrchestrator(
                planner=planner, worker=worker, output_dir=str(self.run_dir)
            )
            result = orch.run(task, self.data_file, callbacks=[self.recorder])
            ok = bool(result.get("success"))
            summary = result.get("summary", "")
            self.recorder.finish_run("ok" if ok else "error", summary)
            if summary:
                self.ui.model_reply(summary)
        except Exception as exc:
            tb = traceback.format_exc()
            self.ui.error(f"运行异常: {exc}")
            print(tb, flush=True)
            self.recorder.finish_run("error", str(exc), error=tb)
        finally:
            self._after_run()

    def _after_run(self) -> None:
        if self.recorder is not None:
            try:
                self.ui.summary(self.recorder)
            except Exception:
                pass
        req = read_mode_request()
        if req:
            parts = []
            if req.get("mode"):
                parts.append(f"mode={req['mode']}")
            if req.get("scenario"):
                parts.append(f"scenario={req['scenario']}")
            if req.get("gate"):
                parts.append(f"gate={req['gate']}")
            if parts:
                self.ui.notice("Agent 请求下一轮切换: " + ", ".join(parts))
                self.ui.notice("输入 /apply 应用，/discard 忽略。")
        self.run_done.set()

    # ------------------------------------------------------------------
    # 命令
    # ------------------------------------------------------------------
    def handle_command(self, line: str) -> bool:
        """返回 False 表示退出。"""
        parts = line.strip().split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("/quit", "/exit", "/q"):
            if self.thread is not None and self.thread.is_alive():
                self.ui.notice("中止当前运行…")
                self.abort_event.set()
                self.thread.join(timeout=3)
            return False

        if cmd == "/apply":
            req = read_mode_request()
            if not req:
                self.ui.notice("没有待应用的切换请求。")
            else:
                if req.get("mode"):
                    self.args.mode = req["mode"]
                if req.get("scenario"):
                    sid = req["scenario"]
                    self.scenario_id = sid
                    if sid in SCENARIOS:
                        self.task = SCENARIOS[sid]
                if req.get("gate"):
                    self.gate_mode = req["gate"]
                clear_mode_request()
                self.ui.notice(
                    f"已应用: mode={self.args.mode}, "
                    f"scenario={self.scenario_id or '-'}, gate={self.gate_mode}；下一轮生效。"
                )
            return True

        if cmd == "/discard":
            clear_mode_request()
            self.ui.notice("已忽略切换请求。")
            return True

        if cmd == "/gate":
            sub = args[0].lower() if args else "on"
            if sub in ("on", "key"):
                self.gate_mode = "key"
            elif sub == "all":
                self.gate_mode = "all"
            elif sub in ("review", "step"):
                self.gate_mode = "review"
            elif sub in ("off", "none"):
                self.gate_mode = "none"
            else:
                self.ui.notice("用法: /gate on|off|key|all|review")
                return True
            self.ui.notice(f"交互模式: {self.gate_mode}")
            return True

        if cmd == "/ask":
            q = line[len("/ask"):].strip()
            if not q:
                self.ui.notice("用法: /ask <问题>")
            else:
                self._answer_question(q)
            return True

        if cmd == "/load":
            raw = line[len("/load"):].strip()
            path, _ = extract_data_path(raw)
            if not path:
                self.ui.notice("用法: /load <path-to-.las/.laz>")
            elif self.thread is not None and self.thread.is_alive():
                self.ui.notice("当前运行中，先 /abort 或等结束。")
            else:
                self.data_file = path
                self.ui.notice(f"已加载数据文件: {path}")
                if self.task is None:
                    self._prompt_task_for_loaded_file()
            return True

        if self.recorder is None:
            self.ui.notice("还没有运行记录。先输入任务，或 /new。")
            return True

        if cmd == "/help":
            print(self.ui.help_text(), flush=True)
        elif cmd == "/steps":
            self.ui.steps_table(self.recorder.load_steps())
        elif cmd == "/show":
            n = self._parse_step(args)
            if n is not None:
                step = self.recorder.get_step(n)
                if step is None:
                    self.ui.notice(f"没有第 {n} 步。")
                else:
                    print(json.dumps(step, ensure_ascii=False, indent=2, default=str), flush=True)
        elif cmd == "/why":
            n = self._parse_step(args)
            if n is not None:
                print("\n" + self.recorder.explain_step(n) + "\n", flush=True)
        elif cmd == "/artifacts":
            self.recorder.finalize_artifacts()
            items = sorted(
                self.recorder.artifacts.values(),
                key=lambda x: (x.get("step") is None, x.get("step") or 0, x["path"]),
            )
            self.ui.artifacts_table(items, md5=("md5" in args))
        elif cmd == "/export":
            self.recorder.finalize_artifacts()
            path = self.recorder.write_report()
            self.ui.notice(f"报告已写入: {self.recorder.report_path}")
        elif cmd == "/abort":
            if self.thread is not None and self.thread.is_alive():
                self.abort_event.set()
                self.ui.notice("已请求中止；当前工具执行完后停止。")
            else:
                self.ui.notice("当前没有运行中的任务。")
        elif cmd == "/new":
            if self.thread is not None and self.thread.is_alive():
                self.ui.notice("当前运行未结束，先 /abort。")
            else:
                self._new_task()
        else:
            self.ui.notice(f"未知命令: {cmd}（/help 查看）")
        return True

    @staticmethod
    def _parse_step(args: List[str]) -> Optional[int]:
        if not args:
            print("用法: /show N 或 /why N", flush=True)
            return None
        try:
            return int(args[0])
        except ValueError:
            print("步骤号必须是整数。", flush=True)
            return None

    def _new_task(self) -> None:
        assert self.session is not None
        data = self.session.prompt(f"数据文件 [{self.data_file}]（回车沿用）: ").strip()
        data = data or self.data_file
        task = self.session.prompt("任务: ").strip()
        if not task:
            self.ui.notice("任务为空，取消。")
            return
        self.start_run(task_override=task, data_override=data)

    # ------------------------------------------------------------------
    # 输入循环
    # ------------------------------------------------------------------
    def _on_plain_text(self, text: str) -> None:
        running = self.thread is not None and self.thread.is_alive()

        # 终端拖拽文件：路径优先于"插话/任务"
        path, rest = extract_data_path(text)
        if path:
            if running:
                self.ui.notice("当前运行中，先 /abort 或等结束，再加载新文件。")
                return
            self.data_file = path
            self.ui.notice(f"已加载数据文件: {path}")
            if rest:
                task, sid = resolve_task_choice(rest)
                self.scenario_id = sid
                self.start_run(task_override=task, data_override=path)
            else:
                self._prompt_task_for_loaded_file()
            return

        # 跑完后直接问问题 → 基于账本回答，而不是重新开任务
        if (
            not running
            and self.recorder is not None
            and self.discussant is not None
            and self._looks_like_question(text)
        ):
            self._answer_question(text)
            return

        if running:
            if self.args.mode == "single":
                if text.lower() in {"停止", "停", "结束", "stop", "quit", "exit"}:
                    self.message_queue.put(text)
                    self.ui.notice("已请求停止。")
                else:
                    self.message_queue.put(text)
            else:
                self.ui.notice("双 Agent 模式第一版只记录轨迹，不支持中途插话。")
        else:
            self.ui.info("当前没有运行中的任务；把它作为新任务开始。")
            self.start_run(task_override=text)

    def _prompt_task_for_loaded_file(self) -> None:
        prompt = "任务（S1-S6 或自然语言）: "
        try:
            text = self.session.prompt(prompt).strip() if self.session is not None else input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            self.ui.notice("已取消；文件仍保持加载状态。")
            return
        if not text:
            self.ui.notice("任务为空，文件已加载；输入任务即可开始。")
            return
        task, sid = resolve_task_choice(text)
        self.scenario_id = sid
        self.start_run(task_override=task, data_override=self.data_file)

    def interactive_loop(self) -> None:
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.history import FileHistory
            from prompt_toolkit.key_binding import KeyBindings
            from prompt_toolkit.patch_stdout import patch_stdout

            kb = KeyBindings()

            @kb.add("escape")
            def _pause_esc(event):
                self.request_pause()

            @kb.add("c-p")
            def _pause_ctrl_p(event):
                self.request_pause()

            @kb.add("c-r")
            def _toggle_review(event):
                self.gate_mode = "none" if self.gate_mode == "review" else "review"
                print(f"\n[交互模式: {self.gate_mode}]", flush=True)
                event.app.invalidate()

            @kb.add("c-q")
            def _quit(event):
                event.app.exit(exception=EOFError)

            history_path = PROJECT_ROOT / ".chat_history"
            self.session = PromptSession(
                history=FileHistory(str(history_path)), key_bindings=kb
            )
        except Exception as exc:
            self.ui.error(f"prompt_toolkit 初始化失败: {exc}")
            self.ui.info("退回普通 input() 模式（不能中途插话）。")
            self.session = None

        if self.session is None:
            self._plain_input_loop()
            return

        with patch_stdout():
            while True:
                try:
                    line = self.session.prompt("> ").strip()
                except KeyboardInterrupt:
                    if self.review_pending.is_set():
                        self.review_response.put("abort")
                        self.review_pending.clear()
                        self.abort_event.set()
                        self.ui.notice("已在步骤后暂停处中止。")
                        continue
                    if self.gate_pending.is_set():
                        self.gate_response.put("abort")
                        self.gate_pending.clear()
                        self.abort_event.set()
                        self.ui.notice("已在人工确认处中止。")
                        continue
                    if self.thread is not None and self.thread.is_alive():
                        self.abort_event.set()
                        self.ui.notice("已请求中止；当前工具执行完后停止。")
                        continue
                    self.ui.info("再按 Ctrl+C 退出。")
                    try:
                        self.session.prompt("> ")
                    except (KeyboardInterrupt, EOFError):
                        break
                    continue
                except EOFError:
                    if self.review_pending.is_set():
                        self.review_response.put("abort")
                        self.review_pending.clear()
                        self.abort_event.set()
                    if self.gate_pending.is_set():
                        self.gate_response.put("abort")
                        self.gate_pending.clear()
                        self.abort_event.set()
                    break
                if self.review_pending.is_set():
                    # review 暂停：这一行交给 review，而不是当成命令/插话
                    self.review_response.put(line)
                    self.review_pending.clear()
                    continue
                if self.gate_pending.is_set():
                    # 人工确认模式下，这一行交给 gate，而不是当成命令/插话
                    self.gate_response.put(line)
                    self.gate_pending.clear()
                    continue
                if not line:
                    continue
                if line.startswith("/"):
                    if not self.handle_command(line):
                        break
                else:
                    self._on_plain_text(line)

    def _plain_input_loop(self) -> None:
        while True:
            try:
                line = input("> ")
            except (EOFError, KeyboardInterrupt):
                if self.review_pending.is_set():
                    self.review_response.put("abort")
                    self.review_pending.clear()
                    self.abort_event.set()
                if self.gate_pending.is_set():
                    self.gate_response.put("abort")
                    self.gate_pending.clear()
                    self.abort_event.set()
                break
            if self.review_pending.is_set():
                self.review_response.put(line)
                self.review_pending.clear()
                continue
            if self.gate_pending.is_set():
                self.gate_response.put(line)
                self.gate_pending.clear()
                continue
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                if not self.handle_command(line):
                    break
            else:
                self._on_plain_text(line)

    # ------------------------------------------------------------------
    @staticmethod
    def list_runs() -> None:
        runs_root = PROJECT_ROOT / "data" / "runs"
        rows = []
        if runs_root.exists():
            for manifest in sorted(runs_root.glob("*/_trace/manifest.json"), reverse=True):
                try:
                    data = json.loads(manifest.read_text(encoding="utf-8"))
                except Exception:
                    continue
                rows.append((data, manifest.parent.parent))
        if not rows:
            print("还没有带轨迹的运行记录。", flush=True)
            return
        print(f"\n{'Run ID':<38} {'状态':<8} {'步骤':>4} {'模型':<22} 开始", flush=True)
        print("─" * 110, flush=True)
        for data, run_dir in rows:
            print(
                f"{data.get('run_id', ''):<38} {data.get('status', ''):<8} "
                f"{data.get('n_steps', 0):>4} {data.get('model', ''):<22} "
                f"{data.get('started_at', '')}",
                flush=True,
            )
        print(flush=True)

    @staticmethod
    def inspect_run(run_id: str, why_step: Optional[int]) -> None:
        run_dir = PROJECT_ROOT / "data" / "runs" / run_id
        if not run_dir.exists():
            # 允许传路径
            p = Path(run_id)
            run_dir = p if p.is_absolute() else PROJECT_ROOT / p
        manifest_path = run_dir / "_trace" / "manifest.json"
        if not manifest_path.exists():
            raise SystemExit(f"找不到轨迹: {manifest_path}")
        recorder = TraceRecorder(
            run_dir=str(run_dir), mode="single", model="", task="", data_file="",
            read_only=True,
        )
        steps = recorder.load_steps()
        ui = TerminalUI()
        print(f"\nRun: {recorder.manifest.get('run_id')}")
        print(f"状态: {recorder.manifest.get('status')}  |  模型: {recorder.manifest.get('model')}")
        print(f"任务: {recorder.manifest.get('task')}")
        print(f"报告: {recorder.report_path}")
        ui.steps_table(steps)
        if why_step is not None:
            print(recorder.explain_step(why_step))


# ============================================================
# main
# ============================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PC-Surveyor 交互终端：实时看每一步、随时插话。"
    )
    p.add_argument("--data", help="LAS/LAZ 文件路径")
    p.add_argument("--task", help="自然语言任务")
    p.add_argument("--scenario", help="场景编号 S1-S6")
    p.add_argument("--mode", choices=["single", "dual"], default=None,
                   help="single=可插话；dual=Planner-Worker（默认读 config）")
    p.add_argument("--model", default=None, help="模型 id 或名称片段（默认读 config）")
    p.add_argument("--base-url", help="覆盖模型 API base_url")
    p.add_argument("--max-iterations", type=int, default=40)
    p.add_argument("--max-time", type=int, default=900, help="最大执行秒数")
    p.add_argument("--no-compact", action="store_true", help="关闭工具输出精简")
    p.add_argument("--plain", action="store_true",
                   help="禁用颜色/Unicode 装饰，使用纯文本（默认读 config，通常已是 plain）")
    p.add_argument("--color", action="store_true",
                   help="强制彩色输出（仅当终端支持 ANSI 时使用）")
    p.add_argument("--cross-run-memory", action="store_true", default=None,
                   help="启用跨运行记忆（默认读 config，实验口径为关闭）")
    p.add_argument("--no-cross-run-memory", action="store_false", dest="cross_run_memory",
                   help="强制关闭跨运行记忆")
    p.add_argument("--gate", choices=["none", "key", "all", "review"], default=None,
                   help="交互模式：none=自动；key=关键步骤前暂停；all=每步前暂停；review=每步后暂停讨论（默认读 config）")
    p.add_argument("--no-interactive", action="store_true",
                   help="不进入输入循环，跑完即退出（脚本/测试用）")
    p.add_argument("--output-dir", help="指定 run 输出目录")
    p.add_argument("--list-runs", action="store_true", help="列出带轨迹的运行")
    p.add_argument("--inspect", help="查看某个 run 的轨迹")
    p.add_argument("--why", type=int, help="配合 --inspect，解释第 N 步")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_runs:
        ChatSession.list_runs()
        return
    if args.inspect:
        ChatSession.inspect_run(args.inspect, args.why)
        return

    session = ChatSession(args)
    session.data_file = pick_data_file(args.data) if args.data else None
    if args.task or args.scenario:
        session.task, session.scenario_id = pick_task(args.task, args.scenario)

    session.banner()
    session.start_run()

    if args.no_interactive or not sys.stdin.isatty():
        # 非交互：等 worker 跑完
        while session.thread is not None and session.thread.is_alive():
            time.sleep(0.2)
        return

    session.interactive_loop()


if __name__ == "__main__":
    main()
