"""
单 Agent 单步循环（交互模式）
============================
与 create_agent() 使用完全相同的：
  - SYSTEM_PROMPT
  - ALL_AGENT_TOOLS（含 compact 模式）
  - ChatOpenAI 参数（temperature=0, timeout=120, max_retries=2）

区别只有一个：由我们自己逐步调用模型、执行工具，因此可以在步骤之间
插入 HumanMessage（用户插话），并实时把每一步交给 TraceRecorder。

默认的 AgentExecutor 路径（launch_agent.py / experiments）完全不受影响。
"""

import queue
import time
import traceback
from typing import Any, Dict, List, Optional

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

from agent.agent_core import ALL_AGENT_TOOLS, SYSTEM_PROMPT, strip_emoji
from agent.memory import get_memory, reset_memory
from tools.compact import apply_compact_to_tools, set_compact_mode


STOP_WORDS = {"停止", "停", "结束", "退出", "stop", "quit", "exit", "abort"}


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif "text" in item:
                    parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


class InteractiveRunner:
    """单 Agent 单步循环。"""

    def __init__(
        self,
        recorder: Any,
        ui: Any,
        model: str,
        api_key: str,
        base_url: str,
        task_input: str,
        message_queue: "queue.Queue[str]",
        abort_event: Any,
        max_iterations: int = 40,
        max_execution_time: int = 900,
        compact_mode: bool = True,
        enable_cross_run_memory: bool = False,
        memory_persist_path: Optional[str] = None,
        chain: Any = None,
        tools_by_name: Optional[Dict[str, Any]] = None,
        gate: Any = None,
        extra_tools: Optional[List[Any]] = None,
        system_suffix: str = "",
    ):
        self.recorder = recorder
        self.ui = ui
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.task_input = task_input
        self.message_queue = message_queue
        self.abort_event = abort_event
        self.max_iterations = max_iterations
        self.max_execution_time = max_execution_time
        self.compact_mode = compact_mode
        self.enable_cross_run_memory = enable_cross_run_memory
        self.memory_persist_path = memory_persist_path

        self.chain = chain
        self.tools_by_name = tools_by_name or {}
        self.gate = gate
        self.extra_tools = list(extra_tools or [])
        self.system_suffix = system_suffix

    # ------------------------------------------------------------------
    # 构建（与 create_agent 对齐）
    # ------------------------------------------------------------------
    def build(self) -> None:
        if not self.enable_cross_run_memory:
            try:
                from middleware.advisor_feedback import (
                    DEFAULT_CORRECTION_PATH, reset_correction_table,
                )
                import pathlib
                cp = pathlib.Path(DEFAULT_CORRECTION_PATH)
                if cp.exists():
                    cp.unlink()
                reset_correction_table()
            except Exception:
                pass

        reset_memory()
        get_memory(persist_path=self.memory_persist_path)

        llm = ChatOpenAI(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=0,
            timeout=120,
            max_retries=2,
        )

        tools = list(ALL_AGENT_TOOLS)
        if self.extra_tools:
            tools = tools + list(self.extra_tools)
        if self.compact_mode:
            # 完整工具结果写进本次 run 的 _trace/tool_logs，不污染产物血缘
            try:
                from pathlib import Path
                log_dir = str(Path(self.recorder.run_dir) / "_trace" / "tool_logs")
            except Exception:
                log_dir = None
            set_compact_mode(True, log_dir=log_dir)
            tools = apply_compact_to_tools(tools)

        self.tools_by_name = {t.name: t for t in tools}
        system_prompt = SYSTEM_PROMPT
        if self.system_suffix:
            system_prompt = system_prompt + "\n\n" + self.system_suffix
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        self.chain = prompt | llm.bind_tools(tools)

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        if self.chain is None:
            self.build()

        messages: List[Any] = []
        t0 = time.time()
        step_count = 0
        pending_user_turns = 0

        try:
            while True:
                if self.abort_event.is_set():
                    return {"status": "aborted", "output": "", "steps": step_count}

                elapsed = time.time() - t0
                if elapsed > self.max_execution_time:
                    return {
                        "status": "timeout",
                        "output": f"超过最大执行时间 {self.max_execution_time}s",
                        "steps": step_count,
                    }
                if step_count >= self.max_iterations:
                    return {
                        "status": "max_iterations",
                        "output": f"超过最大步数 {self.max_iterations}",
                        "steps": step_count,
                    }

                # 0) 手动暂停（ESC / Ctrl+P）：在下一步模型决策前停下
                if self.gate is not None:
                    take = getattr(self.gate, "take_pause_request", None)
                    if callable(take):
                        try:
                            if take():
                                steps = self.recorder.load_steps()
                                record = steps[-1] if steps else {
                                    "step": 0, "tool": "-", "status": "-",
                                    "duration_s": 0,
                                    "result_summary": "(no steps yet)",
                                    "reasoning": "",
                                }
                                action = self.gate.manual_pause(record)
                                if action == "abort":
                                    self.abort_event.set()
                                    return {"status": "aborted",
                                            "output": "用户在手动暂停处中止",
                                            "steps": step_count}
                        except Exception:
                            pass

                # 1) 把用户插话注入下一步的上下文
                injected = self._drain_user_messages(messages)
                if injected == "abort":
                    return {"status": "aborted", "output": "用户要求停止", "steps": step_count}
                pending_user_turns += injected

                # 2) 让模型做下一步决策
                if self.ui is not None:
                    try:
                        self.ui.info("  … 等待模型决策")
                    except Exception:
                        pass
                ai = self.chain.invoke({
                    "input": self.task_input,
                    "agent_scratchpad": messages,
                })

                usage = {}
                try:
                    meta = getattr(ai, "response_metadata", {}) or {}
                    usage = meta.get("token_usage") or meta.get("usage") or {}
                except Exception:
                    usage = {}
                if usage:
                    self.recorder.log_llm_call(self.model, usage, step=step_count + 1)

                content = _content_text(getattr(ai, "content", ""))
                tool_calls = getattr(ai, "tool_calls", None) or []

                # 3) 没有工具调用：要么任务结束，要么是在回答用户插话
                if not tool_calls:
                    if pending_user_turns > 0:
                        if content and self.ui is not None:
                            try:
                                self.ui.model_reply(content)
                            except Exception:
                                pass
                        pending_user_turns -= 1
                        messages.append(ai)
                        messages.append(HumanMessage(
                            content="继续执行原任务，除非用户明确要求停止。"
                        ))
                        continue
                    return {
                        "status": "ok",
                        "output": strip_emoji(content),
                        "steps": step_count,
                        "messages": messages,
                    }

                # 4) 有工具调用：模型的文字通常是在解释下一步动作，不算“回答完用户”。
                #    这段文字会由 on_step_start 作为“理由”显示，不在这里重复打印；
                #    也不扣 pending_user_turns，等模型给出无工具的正式回复再扣。
                messages.append(ai)

                for call in tool_calls:
                    if self.abort_event.is_set():
                        return {"status": "aborted", "output": "用户要求停止", "steps": step_count}

                    name = call.get("name") or "?"
                    args = call.get("args") or {}

                    # 人工确认：关键步骤前暂停，可批准 / 改参 / 跳过 / 中止
                    override_note = None
                    if self.gate is not None:
                        try:
                            enabled = bool(self.gate.gate_enabled_for(name))
                        except Exception:
                            enabled = False
                        if enabled:
                            action, final_args = self.gate.ask_gate(name, args, reasoning=content)
                            if action == "abort":
                                self.recorder.log_event(
                                    "human_gate", tool=name, proposed_args=args, decision="abort"
                                )
                                self.abort_event.set()
                                return {"status": "aborted", "output": "用户在人工确认处中止",
                                        "steps": step_count}
                            if action == "skip":
                                self.recorder.log_event(
                                    "human_gate", tool=name, proposed_args=args, decision="skip"
                                )
                                record = self.recorder.start_step(
                                    tool=name, args=args, reasoning=content, role="Agent"
                                )
                                observation = "用户跳过此步骤（human gate）"
                                self.recorder.finish_step(record, observation, status="skipped")
                                messages.append(ToolMessage(
                                    content=observation,
                                    tool_call_id=call.get("id") or name,
                                ))
                                step_count += 1
                                action = self._review_after_step(record)
                                if action == "abort":
                                    self.abort_event.set()
                                    return {"status": "aborted",
                                            "output": "用户在步骤后暂停处中止",
                                            "steps": step_count}
                                continue
                            if final_args != args:
                                self.recorder.log_event(
                                    "human_gate", tool=name, proposed_args=args,
                                    final_args=final_args, decision="override",
                                )
                                override_note = (
                                    f"【人工覆盖】{name} 的参数已由用户从 "
                                    f"{args} 改为 {final_args}；请基于新参数的结果继续原任务。"
                                )
                                args = final_args
                            else:
                                self.recorder.log_event(
                                    "human_gate", tool=name, proposed_args=args, decision="approve"
                                )

                    record = self.recorder.start_step(
                        tool=name, args=args, reasoning=content, role="Agent"
                    )
                    tool = self.tools_by_name.get(name)
                    if tool is None:
                        observation = f"错误：没有名为 {name} 的工具"
                        self.recorder.finish_step(
                            record, observation, status="error", error=observation
                        )
                    else:
                        try:
                            observation = tool.invoke(args)
                            self.recorder.finish_step(record, observation, status="ok")
                        except Exception as exc:
                            observation = f"工具执行失败: {exc}"
                            self.recorder.finish_step(
                                record, observation, status="error", error=str(exc)
                            )

                    messages.append(ToolMessage(
                        content=str(observation),
                        tool_call_id=call.get("id") or name,
                    ))
                    if override_note:
                        messages.append(HumanMessage(content=override_note))
                    step_count += 1

                    action = self._review_after_step(record)
                    if action == "abort":
                        self.abort_event.set()
                        return {"status": "aborted",
                                "output": "用户在步骤后暂停处中止",
                                "steps": step_count}

                    if step_count >= self.max_iterations:
                        return {
                            "status": "max_iterations",
                            "output": f"超过最大步数 {self.max_iterations}",
                            "steps": step_count,
                        }

        except KeyboardInterrupt:
            return {"status": "aborted", "output": "用户中断", "steps": step_count}
        except Exception as exc:
            tb = traceback.format_exc()
            return {
                "status": "error",
                "output": str(exc),
                "steps": step_count,
                "traceback": tb,
            }

    # ------------------------------------------------------------------
    def _review_after_step(self, record: Dict[str, Any]) -> Optional[str]:
        """review 模式下，每步结束后暂停，给用户讨论/建议的时间。"""
        if self.gate is None:
            return None
        fn = getattr(self.gate, "review_enabled", None)
        if not callable(fn):
            return None
        try:
            if not fn():
                return None
            return self.gate.review_pause(record)
        except Exception:
            return None

    def _drain_user_messages(self, messages: List[Any]) -> Any:
        """取出队列中的用户消息；返回注入条数，或 'abort'。"""
        count = 0
        while True:
            try:
                text = self.message_queue.get_nowait()
            except queue.Empty:
                break
            text = str(text).strip()
            if not text:
                continue
            if text.lower() in STOP_WORDS:
                self.recorder.log_user_message(text)
                self.abort_event.set()
                return "abort"
            messages.append(HumanMessage(content=(
                "【用户插话，不是任务变更】\n"
                f"{text}\n\n"
                "请先回答用户，然后继续原任务；如果用户要求停止，立即停止。"
            )))
            self.recorder.log_user_message(text)
            count += 1
        return count
