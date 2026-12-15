"""
多Agent架构 (Planner + Worker)
==============================
对照 GeoJSON Agents (Planner-Worker模式, 97.14%准确率) 和
GISclaw (单/双Agent 1800次对照实验) 的设计，实现 Planner-Worker 双Agent系统。

Planner (决策者): 数据分析 → 制定计划 → 质量判断 → 调整策略
Worker  (执行者): 接收指令 → 调用工具 → 验证输出 → 回报结果

与单Agent的关键区别:
  - 单Agent: 边想边做，计划和执行混在一起
  - 双Agent: Planner专注"想"（分析+决策），Worker专注"做"（执行+验证）
  - Worker不受Planner的推理链干扰，执行更稳定
  - Planner不被Worker的执行细节干扰，决策更清晰
"""

import json
import os
import re
import time
from typing import Dict, List, Any, Optional

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

from tools.pointcloud_tools import ALL_TOOLS
from middleware import MIDDLEWARE_TOOLS
from agent.memory import get_memory, reset_memory
from agent.agent_core import (
    record_failure, check_previous_failures, get_memory_summary,
    strip_emoji, ALL_AGENT_TOOLS,
)


# ============================================================
# 工具分配：Planner vs Worker
# ============================================================

# Planner: 分析 + 规划 + 质量判断
PLANNER_TOOLS = [
    t for t in ALL_AGENT_TOOLS
    if t.name in {
        'las_info',                     # 数据探查
        'analyze_data_quality',         # 质量分析
        'analyze_terrain_advanced',     # 地形指纹
        'estimate_point_spacing',       # 点间距估算
        'recommend_pipeline_params',    # 参数推荐
        'evaluate_ground_filter',       # 滤波质量评估
        'check_dem_quality',            # DEM质量检查
        'generate_quality_report',      # 综合质量报告
        'compute_stats',                # 统计报告
        'compare_point_clouds',         # 变化检测
        'record_failure',               # 记录失败
        'check_previous_failures',      # 查询失败历史
        'get_memory_summary',           # 记忆摘要
        'validate_output',              # 文件验证（用于检查Worker输出）
    }
]

# Worker: 执行 + 验证
WORKER_TOOLS = [
    t for t in ALL_AGENT_TOOLS
    if t.name in {
        'las_convert',                  # 格式转换
        'transform_crs',                # 坐标系转换
        'ground_filter',                # 地面滤波（自研Python CSF）
        'ground_filter_pdal',           # 地面滤波（PDAL C++ 高精度）
        'generate_dem',                 # DEM/DSM生成
        'decimate_random',              # 随机抽稀
        'decimate_voxel',              # 体素抽稀
        'merge_point_clouds',          # 点云拼接
        'remove_outliers_sor',          # 离群去除
        'validate_output',              # 验证输出
        'compute_stats',                # 统计（执行后确认）
    }
]


# ============================================================
# Planner 系统提示词
# ============================================================

PLANNER_PROMPT = """你是一个测绘点云数据处理的**规划专家（Planner）**。

## 你的工具（仅分析/评估类）
你只能使用以下工具（用于分析数据、推荐参数、评估质量）：
- las_info, analyze_data_quality, analyze_terrain_advanced
- estimate_point_spacing, recommend_pipeline_params
- evaluate_ground_filter, check_dem_quality, generate_quality_report
- compute_stats, compare_point_clouds
- record_failure, check_previous_failures, get_memory_summary

## Worker 的工具（执行类——你不需要用，但你需要知道它们存在）
Worker 有以下工具供你调度：
- las_convert (格式转换, target_format=laz/las)
- transform_crs (坐标系转换, target_epsg=, source_epsg=——当数据CRS未定义时必须指定source_epsg)
- ground_filter (CSF地面滤波 自研Python版, cloth_resolution, class_threshold, rigidness)
- ground_filter_pdal (CSF地面滤波 PDAL C++高精度版, resolution, threshold, rigidness。精度优先选此)
- generate_dem (DEM/DSM生成, resolution, dem_type=DEM/DSM)
- decimate_random (随机抽稀, keep_ratio), decimate_voxel (体素抽稀, voxel_size)
- remove_outliers_sor (离群去除), merge_point_clouds (拼接)
- validate_output (验证), compute_stats (统计)

## 你的任务流程

**Phase 1：探查与规划**
1. 用 las_info 读取数据
2. 用 analyze_data_quality 检查质量
3. 用 analyze_terrain_advanced 分析地形
4. 用 recommend_pipeline_params 获取参数推荐
5. 制定处理计划——**只包含用户任务中明确要求的步骤**

**Phase 2：等待 Worker 执行**（Worker 会执行你制定的计划）

**Phase 3：审核 Worker 结果并生成最终报告**

## 计划制定规则（严格遵守！）

1. **只规划用户明确要求的操作**。不要擅自添加用户没提到的步骤。
   - 用户说"地面滤波"→ 只规划 ground_filter，不要加 transform_crs
   - 用户说"格式转换"→ 只规划 las_convert，不要加地面滤波
   - 用户说"DEM生成"→ 规划 ground_filter + generate_dem（DEM需要地面点）
2. **坐标系转换规则**：只有当用户**明确要求**坐标转换时才加 transform_crs。
   如果加了 transform_crs 但数据CRS未定义，必须在参数中指定 source_epsg（常用：美国加州=26910或32610，中国=4490或4547）。
3. **输出路径使用用户提供的 output_dir 拼接文件名**，不要硬编码长路径。
4. **参数使用 recommend_pipeline_params 的推荐值作为起点**。

## 计划格式（重要！）

===PLAN===
1. las_convert | target_format=laz | 压缩为LAZ节省存储
2. ground_filter | cloth_resolution=2.0, class_threshold=0.5, rigidness=2 | 中等地形参数
3. generate_dem | resolution=1.5, dem_type=DEM | 推荐分辨率
===END_PLAN===

## 测绘领域知识
- CSF: 平坦 rigidness=3, 起伏 rigidness=1-2, 陡峭山地 rigidness=1
- DEM分辨率 = 点间距的2-3倍
- 输出用中文"""



# ============================================================
# Worker 系统提示词
# ============================================================

WORKER_PROMPT = """你是一个测绘点云数据处理的**执行专家（Worker）**。你的职责是：

接收 Planner 分配的具体任务，精确调用工具执行，并回报结果。

## 工作规则

- **只执行，不规划**：你收到的任务已经包含了工具名和参数，直接调用即可
- **精确使用参数**：使用 Planner 指定的参数值，不要自己改
- **验证每步**：执行后立即用 validate_output 验证输出文件
- **如实回报**：成功就报告成功+关键指标；失败就报告失败+错误信息
- **用中文回复**：简洁明了地报告执行结果

## 输出格式

执行成功后：
```
[OK] 工具名
参数: [[工具使用的参数]]
结果: [[关键指标]]
输出文件: [[文件路径]]
```

执行失败后：
```
[FAIL] 工具名
参数: [[工具使用的参数]]
错误: [[错误信息]]
建议: [[如果知道原因的话]]
```

## 测绘领域知识
- LAS/LAZ 格式标准
- CSF 地面滤波参数含义：cloth_resolution(布料网格分辨率m), class_threshold(分类距离m), rigidness(1软/2中/3硬)
- DEM用中位数(median)抗噪，DSM用最大值(max)保留地物
- 坐标系转换用 pyproj"""


# ============================================================
# 双Agent构建
# ============================================================

def _make_llm(api_key: str = None, base_url: str = None):
    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    return ChatOpenAI(
        model="deepseek-chat",
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=120,
        max_retries=2,
    )


def create_planner(llm=None) -> AgentExecutor:
    """创建 Planner Agent（分析+规划+质量判断）"""
    if llm is None:
        llm = _make_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", PLANNER_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    agent = create_openai_tools_agent(llm, PLANNER_TOOLS, prompt)
    return AgentExecutor(
        agent=agent, tools=PLANNER_TOOLS, verbose=False,
        handle_parsing_errors=True, max_iterations=20,
        return_intermediate_steps=True,
    )


def create_worker(llm=None) -> AgentExecutor:
    """创建 Worker Agent（执行+验证）"""
    if llm is None:
        llm = _make_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", WORKER_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    agent = create_openai_tools_agent(llm, WORKER_TOOLS, prompt)
    return AgentExecutor(
        agent=agent, tools=WORKER_TOOLS, verbose=False,
        handle_parsing_errors=True, max_iterations=15,
        return_intermediate_steps=True,
    )


# ============================================================
# 双Agent编排器
# ============================================================

class DualAgentOrchestrator:
    """
    Planner-Worker 双Agent编排器 (v2 — 三阶段模式)。

    工作流:
      Phase 1: Planner 探查数据 → 分析质量 → 地形指纹 → 参数推荐 → 制定计划
      Phase 2: Worker 读取计划 → 按序执行所有步骤 → 内部处理失败重试
      Phase 3: Planner 审核 Worker 输出 → 质量评估 → 生成最终报告
    """

    def __init__(self, planner: AgentExecutor = None, worker: AgentExecutor = None,
                 output_dir: str = "data/processed/dual_agent"):
        self.planner = planner or create_planner()
        self.worker = worker or create_worker()
        self.output_dir = output_dir

    def run(self, user_task: str, data_file: str, callbacks: list = None) -> Dict[str, Any]:
        """
        执行双Agent处理管线。
        """
        t0 = time.time()
        reset_memory()
        output_dir = self.output_dir
        os.makedirs(output_dir, exist_ok=True)
        cfg = {"callbacks": callbacks} if callbacks else None
        self._set_trace_phase(callbacks, "planning")

        # === Phase 1: Planner 探查 + 规划 ===
        plan_prompt = (
            f"用户任务: {user_task}\n\n"
            f"数据文件: {data_file}\n"
            f"输出目录: {output_dir}\n\n"
            f"请按流程执行："
            f"1) 用 las_info 读取数据\n"
            f"2) 用 analyze_data_quality 检查质量\n"
            f"3) 用 analyze_terrain_advanced 分析地形\n"
            f"4) 用 recommend_pipeline_params 获取推荐参数\n"
            f"5) 制定完整处理计划（用 ===PLAN=== 格式）\n\n"
            f"注意：你只有分析工具。执行工具（las_convert/ground_filter/generate_dem等）由Worker负责。"
        )

        plan_result = self.planner.invoke({"input": plan_prompt}, cfg)
        plan_output = strip_emoji(plan_result.get("output", ""))
        plan_steps = self._parse_plan(plan_output)
        planner_plan_steps = len(plan_result.get("intermediate_steps", []))

        if not plan_steps:
            return {
                "success": False,
                "steps_completed": 0, "total_steps": 0,
                "elapsed": time.time() - t0,
                "summary": f"Planner 未生成可解析的计划。输出:\n{plan_output[:800]}",
                "planner_steps": planner_plan_steps,
            }

        # === Phase 2: Worker 执行（支持并行） ===
        # 将计划步骤分组：可并行的步骤放入同一stage，依赖步骤顺序执行
        parallel_groups = self._group_parallel_steps(plan_steps)
        worker_steps = 0
        worker_success = True
        worker_outputs = []

        from concurrent.futures import ThreadPoolExecutor, as_completed

        self._set_trace_phase(callbacks, "execution")
        for stage in parallel_groups:
            if len(stage) == 1:
                # 串行步骤
                step = stage[0]
                task = (
                    f"执行单个测绘处理步骤。\n"
                    f"数据文件: {data_file}\n输出目录: {output_dir}\n\n"
                    f"任务: {step['tool']}\n参数: {json.dumps(step['params'], ensure_ascii=False)}\n"
                    f"理由: {step['reason']}\n\n"
                    f"规则：只执行这一步骤。用 validate_output 验证。失败最多重试3次。用中文报告结果。"
                )
                try:
                    result = self.worker.invoke({"input": task}, cfg)
                    worker_outputs.append(strip_emoji(result.get("output", "")))
                    worker_steps += len(result.get("intermediate_steps", []))
                except Exception as e:
                    worker_outputs.append(f"[FAIL] {step['tool']}: {e}")
                    worker_success = False
            else:
                def _run_step(step):
                    task = (
                        f"执行单个测绘处理步骤。\n"
                        f"数据文件: {data_file}\n输出目录: {output_dir}\n\n"
                        f"任务: {step['tool']}\n参数: {json.dumps(step['params'], ensure_ascii=False)}\n"
                        f"理由: {step['reason']}\n\n"
                        f"规则：只执行这一步骤。用 validate_output 验证。失败最多重试3次。用中文报告结果。"
                    )
                    try:
                        result = self.worker.invoke({"input": task}, cfg)
                        return (True, strip_emoji(result.get("output", "")),
                                len(result.get("intermediate_steps", [])))
                    except Exception as e:
                        return (False, f"[FAIL] {step['tool']}: {e}", 0)

                with ThreadPoolExecutor(max_workers=len(stage)) as executor:
                    futures = {executor.submit(_run_step, s): s for s in stage}
                    for future in as_completed(futures):
                        ok, out, steps = future.result()
                        worker_outputs.append(out)
                        worker_steps += steps
                        if not ok:
                            worker_success = False

        worker_output = "\n---\n".join(worker_outputs)

        # === Phase 3: Planner 审核 + 最终报告 ===
        # 扫描输出目录，列出所有生成的文件
        existing_files = []
        if os.path.isdir(output_dir):
            for root, dirs, files in os.walk(output_dir):
                for f in files:
                    fpath = os.path.join(root, f)
                    existing_files.append(fpath)

        file_list = "\n".join(f"  - {f}" for f in existing_files) if existing_files else "  (未找到输出文件)"

        review_prompt = (
            f"Worker 已经执行完所有处理步骤。以下是 Worker 的完整输出。\n\n"
            f"=== Worker 输出 ===\n{worker_output[:3000]}\n=== 结束 ===\n\n"
            f"=== 输出目录中实际存在的文件 ===\n"
            f"输出目录: {output_dir}\n"
            f"{file_list}\n"
            f"=== 文件列表结束 ===\n\n"
            f"请做以下工作：\n"
            f"1) 用 validate_output 检查上面列出的关键输出文件是否正常（请使用完整的绝对路径）\n"
            f"2) 如果做了地面滤波，用 evaluate_ground_filter 评估质量\n"
            f"3) 如果生成了DEM，用 check_dem_quality 检查\n"
            f"4) 用 compute_stats 获取最终统计\n"
            f"5) 生成完整的中文处理总结（数据概况、执行步骤、参数理由、质量评估、输出文件）\n\n"
            f"注意: 请使用上面 [输出目录中实际存在的文件] 中列出的完整路径来调用验证工具。"
        )

        try:
            self._set_trace_phase(callbacks, "review")
            final_result = self.planner.invoke({"input": review_prompt}, cfg)
            final_summary = strip_emoji(final_result.get("output", ""))
            review_steps = len(final_result.get("intermediate_steps", []))
        except Exception as e:
            final_summary = f"Planner审核失败: {e}"
            review_steps = 0

        elapsed = time.time() - t0
        return {
            "success": worker_success,
            "steps_completed": len(plan_steps),
            "total_steps": len(plan_steps),
            "elapsed": round(elapsed, 2),
            "summary": final_summary,
            "plan": plan_steps,
            "worker_output": worker_output[:500],
            "planner_planning_steps": planner_plan_steps,
            "worker_execution_steps": worker_steps,
            "planner_review_steps": review_steps,
        }

    @staticmethod
    def _set_trace_phase(callbacks, phase: str) -> None:
        """通知轨迹记录器当前阶段；对普通 callback 无副作用。"""
        for cb in callbacks or []:
            fn = getattr(cb, "set_phase", None)
            if callable(fn):
                try:
                    fn(phase)
                except Exception:
                    pass

    # 已知的 Worker 工具名（必须与 WORKER_TOOLS 同步）
    _KNOWN_TOOLS = {
        'las_convert', 'transform_crs', 'ground_filter', 'ground_filter_pdal',
        'generate_dem', 'decimate_random', 'decimate_voxel', 'remove_outliers_sor',
        'merge_point_clouds', 'validate_output', 'compute_stats',
    }

    @staticmethod
    def _group_parallel_steps(plan_steps: List[Dict]) -> List[List[Dict]]:
        """
        将计划步骤分组：可并行的步骤放入同一stage。

        并行规则：
        - generate_dem DEM+DSM 可并行（两个独立输出文件）
        - decimate_random + decimate_voxel 可并行
        - 其余步骤串行
        """
        if len(plan_steps) <= 1:
            return [[s] for s in plan_steps]

        groups = []
        i = 0
        while i < len(plan_steps):
            step = plan_steps[i]
            # 检查接下来的步骤是否都是generate_dem（DEM+DSM对）
            if step['tool'] == 'generate_dem':
                dem_group = [step]
                j = i + 1
                while j < len(plan_steps) and plan_steps[j]['tool'] == 'generate_dem':
                    dem_group.append(plan_steps[j])
                    j += 1
                groups.append(dem_group)
                i = j
            # 检查连续抽稀步骤
            elif step['tool'] in ('decimate_random', 'decimate_voxel'):
                dec_group = [step]
                j = i + 1
                while j < len(plan_steps) and plan_steps[j]['tool'] in ('decimate_random', 'decimate_voxel'):
                    dec_group.append(plan_steps[j])
                    j += 1
                groups.append(dec_group)
                i = j
            else:
                groups.append([step])
                i += 1
        return groups

    def _parse_plan(self, output: str) -> List[Dict]:
        """从 Planner 输出中解析 ===PLAN=== 格式的计划"""
        # 找 ===PLAN=== ... ===END_PLAN=== 块（支持markdown代码块包裹）
        plan_match = re.search(
            r'(?:```\s*\n)?===PLAN===\s*\n(.*?)\n\s*===END_PLAN===(?:\s*\n```)?',
            output, re.DOTALL
        )
        if plan_match:
            plan_text = plan_match.group(1)
        else:
            # 尝试找编号列表（以 "数字. 工具名" 开头的行）
            numbered_lines = re.findall(
                r'^\d+[\.\)、]\s*(\w+)\s*[|—].*$',
                output, re.MULTILINE
            )
            if numbered_lines and any(t in self._KNOWN_TOOLS for t in numbered_lines):
                # 用整个输出作为 plan_text，但后面会按行过滤
                plan_text = output
            else:
                plan_text = output

        steps = []
        for line in plan_text.strip().split('\n'):
            line = line.strip()
            if not line:
                continue

            # 跳过markdown格式行
            if re.match(r'^#{1,6}\s', line):      # markdown headers
                continue
            if line in ('---', '***', '---', '```'):
                continue
            if re.match(r'^\*\*', line):           # bold text lines
                continue
            if re.match(r'^[-*]\s', line):         # bullet points
                continue

            # 去除前面的序号
            line_clean = re.sub(r'^\d+[\.\)、]\s*', '', line)

            # 格式: "tool_name | param1=val1, param2=val2 | reason"
            if '|' in line_clean:
                parts = [p.strip() for p in line_clean.split('|')]
                tool = parts[0] if len(parts) > 0 else ''
                params_str = parts[1] if len(parts) > 1 else ''
                reason = parts[2] if len(parts) > 2 else ''
            else:
                # 尝试解析其他格式: "tool_name key=value"
                tool_match = re.match(r'(\w+)', line_clean)
                tool = tool_match.group(1) if tool_match else ''
                params_str = ''
                reason = line_clean

            # 过滤：工具名必须是已知的Worker工具
            if tool not in self._KNOWN_TOOLS:
                continue

            # 解析参数
            params = {}
            if params_str:
                # 格式: "key=value, key2=value2"
                for pair in params_str.split(','):
                    pair = pair.strip()
                    if '=' in pair:
                        k, v = pair.split('=', 1)
                        k = k.strip()
                        v = v.strip()
                        try:
                            v = float(v) if '.' in v else int(v)
                        except ValueError:
                            v = v.strip('"').strip("'")
                        params[k] = v
                    elif ':' in pair:
                        k, v = pair.split(':', 1)
                        k = k.strip()
                        v = v.strip()
                        try:
                            v = float(v) if '.' in v else int(v)
                        except ValueError:
                            pass
                        params[k] = v

            steps.append({
                "tool": tool.strip(),
                "params": params,
                "reason": reason.strip()[:200],
            })

        # 如果解析失败，尝试从JSON中获取（旧格式兼容）
        if not steps:
            json_match = re.search(r'\{.*"steps"\s*:\s*\[.*\]\}', output, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group(0))
                    return data.get("steps", [])
                except json.JSONDecodeError:
                    pass

        return steps

    def _parse_retry_params(self, review_output: str) -> Optional[Dict]:
        """从 Planner 重试指令中解析新参数"""
        json_match = re.search(r'\{[^}]+}', review_output)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        return None


# ============================================================
# 便捷接口
# ============================================================

def run_dual_agent(task: str, data_file: str,
                   output_dir: str = "data/processed/dual_agent",
                   callbacks: list = None) -> Dict[str, Any]:
    """一键运行双Agent管线"""
    reset_memory()
    orch = DualAgentOrchestrator(output_dir=output_dir)
    return orch.run(task, data_file, callbacks=callbacks)
