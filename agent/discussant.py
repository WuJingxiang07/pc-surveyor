"""
运行解释助手（Discussant）
==========================
只根据运行账本回答用户的问题；不调用工具，不改变主 Agent 的执行。
用于：
  - gate / review 暂停时的提问
  - 跑完后的 /ask 或自然语言追问
"""

import json
from typing import Any, Optional

from langchain_openai import ChatOpenAI


class Discussant:
    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        recorder: Any,
        task: str = "",
    ):
        self.model = model
        self.recorder = recorder
        self.task = task or getattr(recorder, "task", "") if recorder is not None else task
        self.llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=0,
            timeout=120,
            max_retries=2,
        )

    def _trace_text(self, max_steps: int = 12, max_chars: int = 6000) -> str:
        if self.recorder is None:
            return "(no trace)"
        steps = self.recorder.load_steps()[-max_steps:]
        lines = []
        for s in steps:
            line = (
                f"#{s.get('step')} {s.get('role')} {s.get('tool')} "
                f"[{s.get('status')}] {s.get('duration_s')}s"
            )
            if s.get("args"):
                line += " args=" + json.dumps(s["args"], ensure_ascii=False, default=str)[:300]
            if s.get("result_summary"):
                line += " result=" + str(s["result_summary"])[:300]
            if s.get("reasoning"):
                line += " why=" + " ".join(str(s["reasoning"]).split())[:300]
            if s.get("error"):
                line += " error=" + str(s["error"])[:200]
            lines.append(line)
        return "\n".join(lines)[:max_chars]

    def answer(self, question: str, focus: str = "") -> str:
        human = (
            f"任务: {self.task}\n\n"
            f"最近步骤:\n{self._trace_text()}\n\n"
            f"当前关注: {focus or '(none)'}\n"
            f"用户问题: {question}"
        )
        resp = self.llm.invoke([
            ("system", (
                "你是 PC-Surveyor 的解释助手。只根据运行账本回答，不要编造；"
                "账本没有依据就说不知道。用中文，简洁。不要调用工具。"
            )),
            ("human", human),
        ])
        content = resp.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
            return "".join(parts)
        return str(content)
