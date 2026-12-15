# 运行轨迹与交互终端

这份文档对应**投稿后的工程完善**，不改变论文实验路径。

## 1. 两条入口

| 入口 | 用途 | 是否改动 Agent 行为 |
|:---|:---|:---|
| `launch_agent.py` | 论文实验 / 原有批量运行 | ❌ 不变 |
| `chat.py` | 日常使用、观察每一步、中途插话 | ✅ 单 Agent 用单步循环，但系统提示词、工具集、temperature 与原版一致 |

`chat.py` 的默认单 Agent 路径是把 `AgentExecutor` 换成等价的单步循环，
目的只是能在步骤之间插入 `HumanMessage`。工具、提示词、默认参数都没有改。

## 2. 终端命令

```bash
python chat.py --data data/raw/sample.las --scenario S6
python chat.py --data data/raw/sample.las --task "做地面滤波并生成 DEM"
python chat.py --list-runs
python chat.py --inspect <run-id> --why 3
```

运行中直接输入文字 → 在下一步交给模型；以 `/` 开头的是命令。
也可以直接把 `.las`/`.laz` 文件拖进终端：粘贴进来的路径会被识别为数据文件，
下一行输入 `S1`–`S6` 或自然语言任务即可开始。

| 命令 | 作用 |
|:---|:---|
| `/steps` | 全部步骤摘要 |
| `/show N` | 第 N 步的完整参数与返回 |
| `/why N` | 从账本解释第 N 步（确定性，不调用 LLM） |
| `/artifacts` | 产物血缘；加 `md5` 计算校验值 |
| `/export` | 重写 `_trace/report.md` |
| `/abort` | 当前工具执行完后停止 |
| `/gate on\|off\|all` | 人工确认：`on`=滤波/DEM/坐标转换前暂停；`all`=每步暂停 |
| `/load <path>` | 显式加载 `.las`/`.laz`（拖拽会自动识别） |

### 每步后暂停（review，默认）

`gate_mode=review`（默认）会在**每一步结束后**暂停，显示上一步的结果和模型理由：

```
[pause] 步骤后暂停 (review)  #2 ground_filter_pdal [ok] 41.0s
   结果: 地面点=12345 · 输出=...
   模型理由: 按推荐值执行...
   回车=继续 | 输入=给下一步的建议 | 带?的问题=解释 | /why N=看账本 | abort=中止
```

- **回车**：继续下一步。
- **输入建议**（如“用细一点的参数”）：写入下一步的消息队列，模型会看到并调整。
- **带 `?` 的问题**：由 Discussant 基于运行账本回答；不改变主 Agent 的执行。
- `/why N`：看第 N 步的账本解释。
- `abort`：中止。
- `/gate off`：关闭暂停，后续自动执行。

跑完后也可以直接问问题（带 `?`）或用 `/ask <问题>`，基于本次账本回答。

### 快捷键

`prompt_toolkit` 模式下：

| 键 | 动作 |
|:---|:---|
| **ESC** / **Ctrl+P** | 请求暂停；在下一步模型决策前生效（正在执行的工具/模型调用不会被强行打断） |
| **Ctrl+R** | 切换 review / 自动执行 |
| **Ctrl+Q** | 退出 |

`--plain` 模式仍使用 `input()`，快捷键不可用，但所有 `/` 命令照常。

### 人工确认（gate，`key` / `all`）

启动时 `--gate key`（或运行中 `/gate on`）会在关键工具执行前暂停：

```
⏸ 人工确认 · ground_filter_pdal
   参数: {"resolution": 1.0, "threshold": 0.5}
   KB 推荐: {"cloth_resolution": 1.0, ...}
   回车=执行 | key=value,...=改参执行 | skip=跳过 | abort=中止 | /why=看账本
```

- 回车：按原参数执行。
- `resolution=1.5, rigidness=2`：人工覆盖后执行；写入 `events.jsonl` 的 `human_gate` 事件，
  step 记录的是最终参数。
- `skip`：跳过该工具，step 状态记为 `skipped`，模型会收到「用户跳过此步骤」并继续。
- `abort`：中止本次运行。
- `/why`：在 gate 里查看最近一次参数推荐的账本解释。
- **带 `?` 的问题**：Discussant 基于账本回答，然后重新显示 gate。
- **非问题的自然语言**（如“换成更细的布料”）：跳过当前工具，把建议交给模型重新规划。
| `/new` | 同进程开始新任务 |
| `/quit` | 退出 |

## 3. 轨迹文件

```
data/runs/<run-id>/
├── _trace/
│   ├── manifest.json     模型、任务、状态、耗时、token
│   ├── steps.jsonl       每步一行
│   ├── artifacts.json    产物由哪一步生成
│   ├── llm_calls.jsonl   每次 LLM 调用的 token
│   ├── kb_decisions.jsonl 参数推荐命中的知识库规则
│   ├── events.jsonl      用户插话等事件
│   └── report.md         人读报告
└── ...                   输出文件
```

`steps.jsonl` 的字段：

| 字段 | 含义 |
|:---|:---|
| `step` | 序号 |
| `role` | Agent / Planner / Worker / Review |
| `tool` | 工具名 |
| `args` | 模型实际传入的参数 |
| `reasoning` | 模型在调用工具前的自述 |
| `status` / `duration_s` | 成功或失败、耗时 |
| `result_json` / `result_text` | 工具返回（超长会截断） |
| `result_summary` | 一行摘要 |
| `error` | 失败原因 |

## 4. `/why` 为什么可信

`/why` 不调用 LLM，只读 `steps.jsonl` 和 `artifacts.json`：

- 参数推荐步骤：显示地形类型、密度、点间距、推荐值和推荐理由（来自确定性推荐引擎），
  并从 `kb_decisions.jsonl` 读取命中的规则链（如 `CSF-BASE-ROLLING → CSF-CORR-DENSITY-LOW`）
  以及每条规则的 `provenance` / `kb_version`。
- 地面滤波 / DEM 步骤：自动找最近一次参数推荐，逐项对比「推荐值 vs 实际值」，不一致标为 Agent 覆盖。
- 产物：列出该步骤实际写出的文件。
- 失败：显示错误原文。

因此它不会编造「模型当时怎么想」；模型的自述理由原样展示，两者分开。

## 5. 隐私与发布

- `_trace/` 可能包含本地绝对路径、输入文件名和模型输出；`data/runs/` 已在
  `.gitignore` 中忽略。
- 不要把 `_keys.txt`、`_models.txt`、`.env`、`data/raw/`、`data/runs/` 或 `_trace/` 提交到公开仓库。

## 6. 已知限制

- `--mode dual` 目前只做轨迹记录（Planner / Worker / Review），不支持中途插话。
- 单 Agent 的中途插话在**下一步模型调用前**生效；正在执行的单个工具无法被打断。
- 工具返回如果超过 100 KB，会截断后写入 `steps.jsonl`；完整内容仍在工具自己的日志里。
- `chat.py` 的 `--no-interactive` 适合脚本/CI；交互模式需要 TTY。
