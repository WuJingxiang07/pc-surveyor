"""
PC-Surveyor 运行轨迹记录器
==========================
只旁听、不改变 Agent 行为。

每个 run 目录下写入：
  _trace/manifest.json     运行元信息（模型、任务、状态、耗时、token）
  _trace/steps.jsonl       每一步一行（角色、工具、参数、理由、结果、耗时）
  _trace/artifacts.json    产物血缘（哪个步骤生成了哪个文件）
  _trace/llm_calls.jsonl   LLM 调用与 token 用量
  _trace/report.md         人读的 Markdown 报告
  _trace/events.jsonl      用户插话等事件

用法（旁听 AgentExecutor）：
    recorder = TraceRecorder(run_dir, mode="single", model=..., task=..., data_file=...)
    executor.invoke(..., config={"callbacks": [recorder]})

用法（单步循环直接记录）：
    rec = recorder.start_step(tool="las_info", args={...}, reasoning="...")
    recorder.finish_step(rec, output="...")
"""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from langchain_core.callbacks import BaseCallbackHandler
except Exception:  # pragma: no cover - 允许在没有 langchain 时导入做静态检查
    class BaseCallbackHandler:  # type: ignore
        pass


# 与 agent/multi_agent.py 的工具分配保持一致（不 import，避免循环依赖）
PLANNER_TOOL_NAMES = {
    "las_info", "analyze_data_quality", "analyze_terrain_advanced",
    "estimate_point_spacing", "recommend_pipeline_params",
    "evaluate_ground_filter", "check_dem_quality", "generate_quality_report",
    "compute_stats", "compare_point_clouds", "record_failure",
    "check_previous_failures", "get_memory_summary", "validate_output",
}
WORKER_TOOL_NAMES = {
    "las_convert", "transform_crs", "ground_filter", "ground_filter_pdal",
    "generate_dem", "decimate_random", "decimate_voxel",
    "merge_point_clouds", "remove_outliers_sor", "validate_output", "compute_stats",
}

FILE_EXTENSIONS = {
    ".las", ".laz", ".tif", ".tiff", ".png", ".jpg", ".jpeg",
    ".pdf", ".json", ".csv", ".txt", ".md", ".svg", ".xml",
}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _jsonable(obj: Any) -> Any:
    """转成可 JSON 序列化的对象；不可序列化的转字符串。"""
    try:
        json.dumps(obj)
        return obj
    except Exception:
        if isinstance(obj, dict):
            return {str(k): _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, set)):
            return [_jsonable(v) for v in obj]
        return str(obj)


def _truncate(text: Any, limit: int = 4000) -> str:
    s = text if isinstance(text, str) else str(text)
    if len(s) <= limit:
        return s
    return s[:limit] + f"\n…（已截断，原长 {len(s)} 字符）"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _git_sha(cwd: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd), capture_output=True, text=True, timeout=3,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def _parse_json(text: Any) -> Optional[Any]:
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s or s[0] not in "[{":
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _iter_strings(obj: Any):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_strings(value)
    elif isinstance(obj, (list, tuple, set)):
        for value in obj:
            yield from _iter_strings(value)
    elif isinstance(obj, str):
        yield obj


class TraceRecorder(BaseCallbackHandler):
    """LangChain 回调 + 单步循环共用的轨迹记录器。"""

    def __init__(
        self,
        run_dir: str,
        mode: str = "single",
        model: str = "",
        task: str = "",
        data_file: str = "",
        ui: Any = None,
        project_root: Optional[str] = None,
        prompt: str = "",
        max_result_chars: int = 100_000,
        read_only: bool = False,
    ):
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trace_dir = self.run_dir / "_trace"
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.read_only = read_only

        self.mode = mode
        self.model = model
        self.task = task
        self.data_file = data_file
        self.ui = ui
        self.project_root = Path(project_root).resolve() if project_root else self.run_dir.parent.parent.parent
        self.max_result_chars = max_result_chars

        self.manifest_path = self.trace_dir / "manifest.json"
        self.steps_path = self.trace_dir / "steps.jsonl"
        self.events_path = self.trace_dir / "events.jsonl"
        self.llm_path = self.trace_dir / "llm_calls.jsonl"
        self.artifacts_path = self.trace_dir / "artifacts.json"
        self.report_path = self.trace_dir / "report.md"

        self.lock = threading.RLock()
        self.steps: List[Dict[str, Any]] = []
        self.artifacts: Dict[str, Dict[str, Any]] = {}
        self.llm_calls: List[Dict[str, Any]] = []
        self.final_output = ""
        self.status = "running"
        self.error = ""
        self.started_at = now_iso()
        self.started_monotonic = time.time()
        self.started_wall = time.time()
        self._input_abs = None
        if data_file:
            try:
                self._input_abs = str(Path(data_file).resolve())
            except OSError:
                self._input_abs = None

        self._seq = 0
        self._phase = "planning" if mode == "dual" else "single"
        # 双 Agent 编排显式告知阶段（planning / execution / review）；
        # 没有显式阶段时退回按工具名推断。
        self._phase_override: Optional[str] = None
        self._pending_by_thread: Dict[int, Dict[str, Any]] = {}
        self._active_by_run: Dict[str, Dict[str, Any]] = {}

        self.manifest: Dict[str, Any] = {
            "trace_version": "0.1",
            "run_id": self.run_dir.name,
            "mode": mode,
            "model": model,
            "temperature": 0,
            "task": task,
            "data_file": data_file,
            "output_dir": str(self.run_dir),
            "started_at": self.started_at,
            "finished_at": None,
            "status": "running",
            "n_steps": 0,
            "n_llm_calls": 0,
            "n_errors": 0,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "cwd": os.getcwd(),
            "python": sys.version.split()[0],
            "git_sha": _git_sha(self.project_root),
            "prompt_sha256_12": _sha256_text(prompt)[:12] if prompt else "",
        }
        if self.read_only:
            # 只读查看：读回已有 manifest / artifacts，绝不覆盖
            if self.manifest_path.exists():
                try:
                    self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
            self.steps = self.load_steps()
            if self.artifacts_path.exists():
                try:
                    for item in json.loads(self.artifacts_path.read_text(encoding="utf-8")):
                        self.artifacts[item["path"]] = item
                except Exception:
                    pass
        else:
            self._write_manifest()

    # ------------------------------------------------------------------
    # 基础写盘
    # ------------------------------------------------------------------
    def _write_manifest(self) -> None:
        if getattr(self, "read_only", False):
            return
        with self.lock:
            self.manifest["n_steps"] = len(self.steps)
            self.manifest["n_llm_calls"] = len(self.llm_calls)
            self.manifest["n_errors"] = sum(1 for s in self.steps if s.get("status") == "error")
            tmp = self.manifest_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2, default=str),
                           encoding="utf-8")
            os.replace(str(tmp), str(self.manifest_path))

    def _append_jsonl(self, path: Path, obj: Dict[str, Any]) -> None:
        with self.lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(_jsonable(obj), ensure_ascii=False, default=str) + "\n")
                f.flush()

    # ------------------------------------------------------------------
    # 步骤记录（单步循环直接调用）
    # ------------------------------------------------------------------
    def set_phase(self, phase: str) -> None:
        """双 Agent 编排在进入 Planner / Worker / 审核阶段时调用。"""
        if self.mode != "dual":
            return
        self._phase_override = phase
        self._phase = phase

    def _infer_role(self, tool: str) -> str:
        if self.mode != "dual":
            return "Agent"
        if self._phase_override:
            return {
                "planning": "Planner",
                "execution": "Worker",
                "review": "Review",
            }.get(self._phase_override, "Agent")
        if tool in WORKER_TOOL_NAMES and tool not in PLANNER_TOOL_NAMES:
            self._phase = "execution"
            return "Worker"
        if tool in PLANNER_TOOL_NAMES and tool not in WORKER_TOOL_NAMES:
            if self._phase == "execution":
                self._phase = "review"
            return "Planner" if self._phase != "review" else "Review"
        # 两边都有的工具（validate_output / compute_stats）
        if self._phase == "execution":
            return "Worker"
        if self._phase == "review":
            return "Review"
        return "Planner"

    def start_step(
        self,
        tool: str,
        args: Any = None,
        reasoning: str = "",
        role: Optional[str] = None,
        announce: bool = True,
    ) -> Dict[str, Any]:
        """开始一步，返回可传给 finish_step 的记录。"""
        with self.lock:
            self._seq += 1
            record = {
                "step": self._seq,
                "role": role or self._infer_role(tool),
                "tool": tool,
                "args": _jsonable(args),
                "reasoning": _truncate(reasoning, 8000),
                "status": "running",
                "duration_s": None,
                "result_text": "",
                "result_json": None,
                "result_summary": "",
                "error": "",
                "started_at": now_iso(),
                "ended_at": None,
                "thread": threading.get_ident(),
                "phase": self._phase_override or self._phase,
                "_t0": time.time(),
            }
        if announce and self.ui is not None:
            try:
                self.ui.on_step_start(record)
            except Exception:
                pass
        return record

    def finish_step(
        self,
        record: Dict[str, Any],
        output: Any,
        status: str = "ok",
        error: str = "",
    ) -> Dict[str, Any]:
        """结束一步：落盘、索引产物、通知 UI。"""
        now = time.time()
        with self.lock:
            record["status"] = status
            record["duration_s"] = round(now - record.get("_t0", now), 2)
            record["ended_at"] = now_iso()
            text = output if isinstance(output, str) else str(output)
            record["result_text"] = _truncate(text, self.max_result_chars)
            record["result_json"] = _parse_json(text)
            record["error"] = _truncate(error, 4000)
            record["result_summary"] = self._summarize_result(record["result_json"], text)
            record.pop("_t0", None)

            # 同一 run_id 的 active 记录移除
            rid = record.get("run_id")
            if rid:
                self._active_by_run.pop(rid, None)

            self.steps.append(record)
            self._append_jsonl(self.steps_path, self._public_record(record))
            self._index_artifacts(record)
            self._write_manifest()
        if self.ui is not None:
            try:
                self.ui.on_step_end(record)
            except Exception:
                pass
        return record

    @staticmethod
    def _public_record(record: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in record.items() if not k.startswith("_")}

    def log_event(self, event: str, **fields: Any) -> None:
        item = {"time": now_iso(), "event": event}
        item.update({k: _jsonable(v) for k, v in fields.items()})
        self._append_jsonl(self.events_path, item)

    def log_user_message(self, text: str, step: Optional[int] = None) -> None:
        self.log_event("user_message", text=text, step=step)
        if self.ui is not None:
            try:
                self.ui.on_user_message(text)
            except Exception:
                pass

    def log_llm_call(self, model: str, usage: Dict[str, Any], step: Optional[int] = None) -> None:
        prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        item = {
            "time": now_iso(),
            "model": model,
            "step": step,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        with self.lock:
            self.llm_calls.append(item)
            self.manifest["tokens"]["prompt_tokens"] += prompt_tokens
            self.manifest["tokens"]["completion_tokens"] += completion_tokens
            self.manifest["tokens"]["total_tokens"] += total_tokens
        self._append_jsonl(self.llm_path, item)
        self._write_manifest()

    # ------------------------------------------------------------------
    # LangChain 回调（旁听 AgentExecutor）
    # ------------------------------------------------------------------
    def on_agent_action(self, action: Any, **kwargs: Any) -> None:
        tool = getattr(action, "tool", "")
        args = getattr(action, "tool_input", None)
        reasoning = getattr(action, "log", "") or ""
        record = self.start_step(tool=tool, args=args, reasoning=reasoning)
        with self.lock:
            self._pending_by_thread[threading.get_ident()] = record

    def on_tool_start(self, serialized: Dict[str, Any], input_str: str, **kwargs: Any) -> None:
        tid = threading.get_ident()
        with self.lock:
            record = self._pending_by_thread.pop(tid, None)
        if record is None:
            tool = (serialized or {}).get("name", "?")
            record = self.start_step(tool=tool, args=input_str, reasoning="")
        record["run_id"] = kwargs.get("run_id", "")
        record["_t0"] = time.time()
        with self.lock:
            self._active_by_run[record["run_id"]] = record

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        rid = kwargs.get("run_id", "")
        with self.lock:
            record = self._active_by_run.pop(rid, None)
        if record is None:
            return
        self.finish_step(record, output, status="ok")

    def on_tool_error(self, error: Any, **kwargs: Any) -> None:
        rid = kwargs.get("run_id", "")
        with self.lock:
            record = self._active_by_run.pop(rid, None)
        if record is None:
            return
        self.finish_step(record, "", status="error", error=str(error))

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        usage: Dict[str, Any] = {}
        try:
            llm_output = getattr(response, "llm_output", None) or {}
            usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
            if not usage:
                generations = getattr(response, "generations", None) or []
                if generations and generations[0]:
                    gen = generations[0][0]
                    info = getattr(gen, "generation_info", {}) or {}
                    usage = info.get("token_usage") or info.get("usage") or {}
                    msg = getattr(gen, "message", None)
                    if not usage and msg is not None:
                        meta = getattr(msg, "response_metadata", {}) or {}
                        usage = meta.get("token_usage") or meta.get("usage") or {}
                        if not usage:
                            meta2 = getattr(msg, "usage_metadata", None) or {}
                            if meta2:
                                usage = {
                                    "prompt_tokens": meta2.get("input_tokens"),
                                    "completion_tokens": meta2.get("output_tokens"),
                                    "total_tokens": meta2.get("total_tokens"),
                                }
        except Exception:
            usage = {}
        if usage:
            self.log_llm_call(self.model, usage)

    def on_agent_finish(self, finish: Any, **kwargs: Any) -> None:
        try:
            self.final_output = (finish.return_values or {}).get("output", "") or ""
        except Exception:
            self.final_output = str(finish)

    # ------------------------------------------------------------------
    # 结果摘要
    # ------------------------------------------------------------------
    @staticmethod
    def _summarize_result(result: Any, text: str) -> str:
        if isinstance(result, dict):
            d = result
            status = d.get("状态") or d.get("status")
            parts = []
            if status:
                parts.append(str(status))
            if "地形类型" in d:
                parts.append(f"地形={d['地形类型']}")
            if "点云密度_pts_m2" in d:
                parts.append(f"密度={d['点云密度_pts_m2']} pts/m²")
            if "CSF地面滤波" in d and isinstance(d["CSF地面滤波"], dict):
                rec = d["CSF地面滤波"].get("推荐值") or {}
                if rec:
                    parts.append(
                        "CSF(" + ", ".join(f"{k}={v}" for k, v in rec.items()) + ")"
                    )
            if "点数" in d:
                parts.append(f"点数={d['点数']}")
            if "总点数" in d:
                parts.append(f"总点数={d['总点数']}")
            if "地面点数" in d:
                parts.append(f"地面点={d['地面点数']}")
            if "地面点比例" in d:
                parts.append(f"地面比例={d['地面点比例']}")
            if "输出文件" in d:
                out = d["输出文件"]
                if isinstance(out, dict):
                    parts.append("输出=" + ", ".join(str(v) for v in out.values()))
                else:
                    parts.append(f"输出={out}")
            for key in ("F1", "f1", "Precision", "Recall", "Kappa", "RMSE"):
                if key in d and len(parts) < 8:
                    parts.append(f"{key}={d[key]}")
            if "错误" in d:
                parts.append(f"错误={d['错误']}")
            if parts:
                return " · ".join(str(p) for p in parts[:9])
            # 没有命中字段：给前几个键
            keys = list(d.keys())[:5]
            return " · ".join(f"{k}={_truncate(d[k], 80)}" for k in keys)
        if isinstance(result, list):
            return f"列表 {len(result)} 项"
        return _truncate(text.replace("\n", " "), 240)

    # ------------------------------------------------------------------
    # 产物血缘
    # ------------------------------------------------------------------
    def _candidate_path(self, raw: str) -> Optional[str]:
        s = raw.strip().strip("'\"")
        if not s or "\n" in s or len(s) > 500:
            return None
        if s.startswith(("http://", "https://", "data:image")):
            return None
        suffix = Path(s).suffix.lower()
        looks_like_path = suffix in FILE_EXTENSIONS or ("/" in s or "\\" in s)
        if not looks_like_path:
            return None
        candidates = []
        p = Path(s)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.extend([
                Path.cwd() / p,
                self.run_dir / p,
                self.project_root / p,
            ])
        for c in candidates:
            try:
                if not (c.exists() and c.is_file()):
                    continue
                resolved = str(c.resolve())
                if self._input_abs and resolved == self._input_abs:
                    return None
                # run 目录内的一律算产物；目录外只收本次运行之后写出的文件，
                # 避免把输入 LAS、旧工具日志误记成“产物”。
                in_run = self.run_dir in Path(resolved).parents
                if not in_run:
                    try:
                        if os.path.getmtime(resolved) < self.started_wall - 5:
                            return None
                    except OSError:
                        return None
                return resolved
            except OSError:
                continue
        return None

    def _index_artifacts(self, record: Dict[str, Any]) -> None:
        if not record.get("result_json"):
            return
        for raw in _iter_strings(record["result_json"]):
            path = self._candidate_path(raw)
            if not path:
                continue
            if self.trace_dir in Path(path).parents:
                continue
            with self.lock:
                if path not in self.artifacts:
                    self.artifacts[path] = {
                        "path": path,
                        "step": record["step"],
                        "role": record["role"],
                        "tool": record["tool"],
                        "size_bytes": self._size(path),
                    }

    @staticmethod
    def _size(path: str) -> Optional[int]:
        try:
            return os.path.getsize(path)
        except OSError:
            return None

    def finalize_artifacts(self) -> None:
        """扫描 run 目录，补上没有被工具结果点名的产物。"""
        if self.run_dir.exists():
            for p in self.run_dir.rglob("*"):
                if not p.is_file():
                    continue
                if self.trace_dir in p.parents:
                    continue
                key = str(p.resolve())
                with self.lock:
                    if key not in self.artifacts:
                        self.artifacts[key] = {
                            "path": key,
                            "step": None,
                            "role": "",
                            "tool": "",
                            "size_bytes": self._size(key),
                        }
        with self.lock:
            items = sorted(
                self.artifacts.values(),
                key=lambda x: (x["step"] is None, x["step"] or 0, x["path"]),
            )
            tmp = self.artifacts_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2, default=str),
                           encoding="utf-8")
            os.replace(str(tmp), str(self.artifacts_path))

    @staticmethod
    def artifact_md5(path: str, chunk: int = 1024 * 1024) -> str:
        h = hashlib.md5()
        try:
            with open(path, "rb") as f:
                while True:
                    b = f.read(chunk)
                    if not b:
                        break
                    h.update(b)
            return h.hexdigest()
        except OSError:
            return ""

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def load_steps(self) -> List[Dict[str, Any]]:
        with self.lock:
            if self.steps:
                return list(self.steps)
        if not self.steps_path.exists():
            return []
        out = []
        with open(self.steps_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def get_step(self, n: int) -> Optional[Dict[str, Any]]:
        for s in self.load_steps():
            if int(s.get("step", -1)) == int(n):
                return s
        return None

    def _recommendation_before(self, step_no: int) -> Optional[Dict[str, Any]]:
        best = None
        for s in self.load_steps():
            if int(s.get("step", 0)) >= step_no:
                break
            if s.get("tool") == "recommend_pipeline_params" and s.get("result_json"):
                best = s
        return best

    @staticmethod
    def _compare_csf(rec: Dict[str, Any], actual: Dict[str, Any]) -> List[str]:
        csf = (rec.get("CSF地面滤波") or {}) if isinstance(rec, dict) else {}
        recommended = csf.get("推荐值") or {}
        mapping = {
            "cloth_resolution": ["resolution", "cloth_resolution"],
            "class_threshold": ["threshold", "class_threshold"],
            "rigidness": ["rigidness"],
        }
        lines = []
        for rec_key, actual_keys in mapping.items():
            if rec_key not in recommended:
                continue
            actual_val = None
            for k in actual_keys:
                if k in actual:
                    actual_val = actual[k]
                    break
            same = str(recommended.get(rec_key)) == str(actual_val)
            lines.append(
                f"  {rec_key:<18} 推荐={recommended.get(rec_key)!s:<8} "
                f"实际={actual_val if actual_val is not None else '未提供'!s:<8} "
                f"{'一致' if same else '[!] 不一致（Agent 覆盖）'}"
            )
        return lines

    def explain_step(self, n: int) -> str:
        """确定性的步骤解释：读账本，不调用 LLM。"""
        step = self.get_step(n)
        if step is None:
            return f"账本里没有第 {n} 步。用 /steps 查看全部步骤。"
        lines = []
        lines.append(f"第 {step['step']} 步 · {step.get('role', '?')} · {step.get('tool', '?')}")
        lines.append(f"状态: {step.get('status')}    耗时: {step.get('duration_s')}s")
        if step.get("reasoning"):
            lines.append("")
            lines.append("【模型自述理由】")
            lines.append(_truncate(step["reasoning"], 1200))
        if step.get("args") not in (None, "", {}):
            lines.append("")
            lines.append("【参数】")
            lines.append(json.dumps(step["args"], ensure_ascii=False, indent=2, default=str))
        result = step.get("result_json")
        if isinstance(result, dict):
            lines.append("")
            lines.append("【结果】")
            lines.append(self._explain_result(step, result))
        elif step.get("result_text"):
            lines.append("")
            lines.append("【返回】")
            lines.append(_truncate(step["result_text"], 1200))
        if step.get("error"):
            lines.append("")
            lines.append("【错误】")
            lines.append(_truncate(step["error"], 1000))
        produced = [
            a for a in self.artifacts.values()
            if a.get("step") == step["step"]
        ]
        if produced:
            lines.append("")
            lines.append("【本步产物】")
            for a in produced:
                lines.append(f"  {a['path']}  ({self._human_size(a.get('size_bytes'))})")
        return "\n".join(lines)

    def _load_kb_decisions(self) -> List[Dict[str, Any]]:
        path = self.trace_dir / "kb_decisions.jsonl"
        if not path.exists():
            return []
        out = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        out.append(json.loads(line))
        except (OSError, json.JSONDecodeError):
            return out
        return out

    def _kb_decision_for_step(self, step: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if step.get("tool") != "recommend_pipeline_params":
            return None
        decisions = [d for d in self._load_kb_decisions() if d.get("kind") == "csf"]
        rec_steps = [s for s in self.load_steps() if s.get("tool") == "recommend_pipeline_params"]
        for i, s in enumerate(rec_steps):
            if s.get("step") == step.get("step") and i < len(decisions):
                return decisions[i]
        target = ((step.get("result_json") or {}).get("CSF地面滤波") or {}).get("推荐值")
        for d in reversed(decisions):
            if d.get("params") == target:
                return d
        return None

    @staticmethod
    def _format_rule_chain(decision: Dict[str, Any]) -> List[str]:
        lines = ["", "【命中规则】"]
        rule_ids = decision.get("rule_ids") or []
        provenance = decision.get("provenance") or []
        rationales = decision.get("rationale") or []
        for i, rid in enumerate(rule_ids):
            lines.append(f"  {rid}")
            if i < len(rationales) and rationales[i]:
                lines.append(f"    理由: {rationales[i]}")
            if i < len(provenance) and provenance[i]:
                prov = provenance[i]
                src = prov.get("source", "")
                note = prov.get("note", "")
                if src or note:
                    lines.append(f"    来源: {src}{(' · ' + note) if note else ''}")
        if decision.get("kb_version"):
            lines.append(f"  KB 版本: {decision['kb_version']}")
        return lines

    def _explain_result(self, step: Dict[str, Any], result: Dict[str, Any]) -> str:
        tool = step.get("tool", "")
        lines = []
        if tool == "recommend_pipeline_params":
            lines.append(f"  地形类型: {result.get('地形类型', '?')}")
            lines.append(f"  密度: {result.get('点云密度_pts_m2', '?')} pts/m²")
            lines.append(f"  点间距: {result.get('估算点间距_m', '?')} m")
            csf = result.get("CSF地面滤波") or {}
            if csf:
                lines.append(f"  CSF 推荐值: {json.dumps(csf.get('推荐值', {}), ensure_ascii=False)}")
                if csf.get("选择理由"):
                    lines.append(f"  推荐理由: {csf['选择理由']}")
            dem = result.get("DEM生成") or {}
            if dem.get("推荐分辨率_m") is not None:
                lines.append(f"  DEM 推荐分辨率: {dem['推荐分辨率_m']} m（{dem.get('理由', '')}）")
            lines.append("  来源: 确定性推荐引擎（地形指纹 → 地形分类 → 参数基值表 → 修正规则）")
            decision = self._kb_decision_for_step(step)
            if decision:
                lines.extend(self._format_rule_chain(decision))
            return "\n".join(lines)

        if tool in ("ground_filter", "ground_filter_pdal"):
            rec = self._recommendation_before(step["step"])
            if rec and rec.get("result_json"):
                lines.append("  与最近一次参数推荐对比：")
                lines.extend(self._compare_csf(rec["result_json"], step.get("args") or {}))
                lines.append(f"  （推荐来自第 {rec['step']} 步）")
            else:
                lines.append("  账本里没有更早的 recommend_pipeline_params，参数由模型自行选择。")
            for key in ("地面点数", "非地面点数", "地面点比例", "输出文件"):
                if key in result:
                    lines.append(f"  {key}: {result[key]}")
            return "\n".join(lines)

        if tool == "generate_dem":
            rec = self._recommendation_before(step["step"])
            if rec and rec.get("result_json"):
                dem = rec["result_json"].get("DEM生成") or {}
                recommended = dem.get("推荐分辨率_m")
                actual = (step.get("args") or {}).get("resolution")
                if recommended is not None:
                    same = str(recommended) == str(actual)
                    lines.append(
                        f"  DEM 分辨率: 推荐={recommended}m 实际={actual}m "
                        f"{'一致' if same else '[!] 不一致（Agent 覆盖）'}"
                    )
                    lines.append(f"  （推荐来自第 {rec['step']} 步）")
            for key in ("输出文件", "分辨率", "有效像元比例", "高程范围_m"):
                if key in result:
                    lines.append(f"  {key}: {result[key]}")
            return "\n".join(lines)

        if tool == "evaluate_ground_filter":
            for key in ("Precision", "Recall", "F1", "Type I Error", "Type II Error",
                        "地面点比例", "Kappa", "总体精度"):
                if key in result:
                    lines.append(f"  {key}: {result[key]}")
            if not lines:
                lines.append(_truncate(json.dumps(result, ensure_ascii=False, indent=2), 1200))
            return "\n".join(lines)

        if tool == "validate_output":
            for key in ("有效", "valid", "错误", "error", "点数", "文件"):
                if key in result:
                    lines.append(f"  {key}: {result[key]}")
            if not lines:
                lines.append(_truncate(json.dumps(result, ensure_ascii=False, indent=2), 1200))
            return "\n".join(lines)

        # 通用：最多 20 行
        text = json.dumps(result, ensure_ascii=False, indent=2, default=str)
        return _truncate(text, 2000)

    @staticmethod
    def _human_size(n: Optional[int]) -> str:
        if not n:
            return "?"
        v = float(n)
        for unit in ("B", "KB", "MB", "GB"):
            if v < 1024 or unit == "GB":
                return f"{v:.1f} {unit}"
            v /= 1024
        return f"{v:.1f} GB"

    # ------------------------------------------------------------------
    # 报告
    # ------------------------------------------------------------------
    def finish_run(self, status: str, summary: str = "", error: str = "") -> None:
        self.status = status
        self.error = error
        self.final_output = summary or self.final_output
        self.manifest["finished_at"] = now_iso()
        self.manifest["status"] = status
        self.manifest["duration_s"] = round(time.time() - self.started_monotonic, 2)
        self.manifest["summary"] = _truncate(summary, 4000)
        if error:
            self.manifest["error"] = _truncate(error, 4000)
        self.finalize_artifacts()
        self._write_manifest()
        self.write_report()

    def write_report(self) -> str:
        steps = self.load_steps()
        lines = []
        lines.append(f"# PC-Surveyor 运行报告")
        lines.append("")
        lines.append(f"- **Run ID**: `{self.manifest.get('run_id')}`")
        lines.append(f"- **状态**: `{self.manifest.get('status')}`")
        lines.append(f"- **模式**: {self.manifest.get('mode')}")
        lines.append(f"- **模型**: `{self.manifest.get('model')}`")
        lines.append(f"- **任务**: {self.manifest.get('task')}")
        lines.append(f"- **数据**: `{self.manifest.get('data_file')}`")
        lines.append(f"- **开始**: {self.manifest.get('started_at')}")
        lines.append(f"- **结束**: {self.manifest.get('finished_at')}")
        lines.append(f"- **耗时**: {self.manifest.get('duration_s')} s")
        lines.append(f"- **步骤**: {len(steps)} 步；错误 {sum(1 for s in steps if s.get('status') == 'error')} 步")
        tokens = self.manifest.get("tokens") or {}
        if tokens.get("total_tokens"):
            lines.append(
                f"- **Token**: prompt {tokens.get('prompt_tokens', 0)} / "
                f"completion {tokens.get('completion_tokens', 0)} / total {tokens.get('total_tokens', 0)}"
            )
        lines.append("")

        lines.append("## 时间线")
        lines.append("")
        lines.append("| # | 角色 | 工具 | 状态 | 耗时 | 结果摘要 |")
        lines.append("|---:|:---|:---|:---:|:---:|:---|")
        for s in steps:
            summary = str(s.get("result_summary", "")).replace("|", "\\|")
            lines.append(
                f"| {s.get('step')} | {s.get('role')} | `{s.get('tool')}` | "
                f"{s.get('status')} | {s.get('duration_s')}s | {summary} |"
            )
        lines.append("")

        lines.append("## 参数决策")
        lines.append("")
        decisions = [s for s in steps if s.get("tool") == "recommend_pipeline_params"]
        if decisions:
            for s in decisions:
                lines.append(f"### 第 {s['step']} 步 · 参数推荐")
                lines.append("")
                lines.append(self._explain_result(s, s.get("result_json") or {}))
                lines.append("")
        else:
            lines.append("（本 run 没有调用 `recommend_pipeline_params`）")
            lines.append("")

        overrides = []
        for s in steps:
            if s.get("tool") in ("ground_filter", "ground_filter_pdal", "generate_dem"):
                rec = self._recommendation_before(int(s["step"]))
                if rec:
                    overrides.append(self._explain_result(s, s.get("result_json") or {}))
        if overrides:
            lines.append("## 推荐 vs 实际")
            lines.append("")
            for text in overrides:
                lines.append("```")
                lines.append(text)
                lines.append("```")
                lines.append("")

        lines.append("## 产物")
        lines.append("")
        if self.artifacts:
            lines.append("| 文件 | 大小 | 生成步骤 | 工具 |")
            lines.append("|:---|:---:|:---:|:---|")
            for a in sorted(self.artifacts.values(), key=lambda x: (x["step"] is None, x["step"] or 0, x["path"])):
                step_txt = f"第 {a['step']} 步" if a.get("step") else "未追踪"
                lines.append(
                    f"| `{a['path']}` | {self._human_size(a.get('size_bytes'))} | "
                    f"{step_txt} | `{a.get('tool', '')}` |"
                )
        else:
            lines.append("（没有发现产物）")
        lines.append("")

        errors = [s for s in steps if s.get("status") == "error"]
        if errors:
            lines.append("## 失败与错误")
            lines.append("")
            for s in errors:
                lines.append(f"### 第 {s['step']} 步 · `{s['tool']}`")
                lines.append("")
                lines.append("```")
                lines.append(_truncate(s.get("error", ""), 2000))
                lines.append("```")
                lines.append("")

        if self.final_output:
            lines.append("## 最终输出")
            lines.append("")
            lines.append(self.final_output)
            lines.append("")

        text = "\n".join(lines)
        self.report_path.write_text(text, encoding="utf-8")
        return text

    # ------------------------------------------------------------------
    # 终端摘要
    # ------------------------------------------------------------------
    def summary_line(self) -> str:
        steps = self.load_steps()
        errors = sum(1 for s in steps if s.get("status") == "error")
        duration = self.manifest.get("duration_s")
        return (
            f"{len(steps)} 步 · {errors} 错误 · {len(self.artifacts)} 个产物 · "
            f"{duration if duration is not None else round(time.time() - self.started_monotonic, 1)}s"
        )
