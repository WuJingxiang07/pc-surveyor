"""
Agent 核心模块 (v2.0)
====================
LangChain OpenAI Tools Agent + DeepSeek LLM + 测绘工具集 + 中间层

v2.0 新增：
  - 中间层工具集成（预处理 / 质量评估 / 参数推荐）
  - Error Memory（失败记忆 + 避免重复撞墙）
  - 显式规划流程（Plan → Execute → Verify → Report）
  - 增强系统提示词（测绘领域知识 + 中间层工作流规则）
"""

import json
import os
import re
from typing import Optional, Dict, Any

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool

from tools.pointcloud_tools import ALL_TOOLS
from tools.pdal_tools import PDAL_TOOLS
from middleware import MIDDLEWARE_TOOLS
from agent.memory import get_memory, reset_memory


# ============================================================
# Emoji 过滤（Windows GBK 控制台兼容）
# ============================================================

def strip_emoji(text: str) -> str:
    """移除字符串中的所有 emoji 字符"""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002600-\U000026FF"
        "\U00002700-\U000027BF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA00-\U0001FA6F"
        "\U0001FA70-\U0001FAFF"
        "\U0001F7E0-\U0001F7FF"
        "\U0001F780-\U0001F7FF"
        "\U00002500-\U000025FF"
        "\U00002B00-\U00002BFF"
        "\U0000FE00-\U0000FE0F"
        "\U0000200D"
        "\U000020E3"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub("", text).strip()


# ============================================================
# Error Memory 工具（暴露给 Agent 调用）
# ============================================================

@tool
def record_failure(tool_name: str, params_json: str, error_reason: str) -> str:
    """
    记录一次失败的工具调用，用于后续避免重复错误。

    当你调用某个工具失败后，用此工具记录失败信息。
    下次尝试前，先用 check_previous_failures 检查类似参数是否已失败过。

    Args:
        tool_name: 失败的工具名（如 "ground_filter"）
        params_json: 失败时使用的参数（JSON格式，如 '{"cloth_resolution":0.5,"rigidness":3}'）
        error_reason: 失败原因简述（如 "地面点=0，参数过严"）
    """
    mem = get_memory()
    try:
        params = json.loads(params_json)
    except json.JSONDecodeError:
        params = {"raw": params_json}
    mem.record_failure(tool_name, params, error_reason)
    return json.dumps({
        "操作": "记录失败",
        "工具": tool_name,
        "参数": params,
        "原因": error_reason,
        "总失败次数": len(mem._failures),
    }, ensure_ascii=False, indent=2)


@tool
def check_previous_failures(tool_name: str, params_json: str) -> str:
    """
    检查当前参数组合是否之前失败过。
    在调整参数重试之前调用，避免重复相同的失败尝试。

    Args:
        tool_name: 要检查的工具名
        params_json: 准备尝试的参数（JSON格式）
    """
    mem = get_memory()
    try:
        params = json.loads(params_json)
    except json.JSONDecodeError:
        params = {"raw": params_json}
    warning = mem.check_similar_failure(tool_name, params)
    if warning:
        return json.dumps({
            "有失败记录": True,
            "警告": warning,
        }, ensure_ascii=False, indent=2)
    else:
        return json.dumps({
            "有失败记录": False,
            "提示": f"未找到 {tool_name} 的类似失败记录，可以尝试",
        }, ensure_ascii=False, indent=2)


@tool
def get_memory_summary(dummy: str = "") -> str:
    """
    获取当前会话中的所有失败记录摘要。
    用于在处理完成后总结"遇到了哪些问题、如何解决的"。

    Args:
        dummy: 占位参数（调用时留空即可）
    """
    mem = get_memory()
    summary = mem.get_failure_summary()
    n_success = mem.get_success_count()
    return json.dumps({
        "成功次数": n_success,
        "失败摘要": summary,
    }, ensure_ascii=False, indent=2)


# ============================================================
# 系统提示词 (v2.0 — 中间层工作流)
# ============================================================

SYSTEM_PROMPT = """你是一个专业的测绘点云数据处理助手。你有能力使用各种测绘工具来自动化处理LAS/LAZ格式的点云数据。

## 你的工具

### 执行层工具（核心处理）
- **las_info**: 读取点云元数据（处理任何数据前必须先调用）
- **las_convert**: LAS格式转换和压缩（LAS↔LAZ）
- **transform_crs**: 坐标系转换（WGS84↔CGCS2000↔UTM等）
- **ground_filter**: CSF地面滤波（自研纯Python实现，轻量快速，适合快速原型和中小数据）
- **ground_filter_pdal**: CSF地面滤波（PDAL C++工业实现，含坡度后处理，精度显著高于自研版，**精度优先场景首选**）
- **ground_filter_pmf**: PMF渐进形态学滤波（与CSF互补，适合城区/平地）
- **generate_dem**: 从点云生成DEM或DSM（GeoTIFF格式）
- **decimate_random**: 随机抽稀点云
- **decimate_voxel**: 体素抽稀点云（保留空间结构）
- **merge_point_clouds**: 合并多个点云文件
- **compare_point_clouds**: 对比两个点云的差异（变化检测/精度验证）
- **compute_stats**: 生成点云综合统计报告
- **validate_output**: 验证输出文件有效性
- **cross_validate_ground_filter**: 多算法交叉验证（CSF vs PMF一致性分析）
- **validate_ground_surface_quality**: 地面点空间质量验证（ASPRS标准，无参考）

### 中间层工具（预处理 → 质量评估 → 参数推荐 → 反馈学习）
- **analyze_data_quality**: 检测数据质量问题（噪声/离群/密度不均）
- **remove_outliers_sor**: SOR统计离群去除
- **estimate_point_spacing**: 精确估算点间距和密度分布
- **evaluate_ground_filter**: 自动评估地面滤波质量（多指标评分）
- **check_dem_quality**: 检查DEM/DSM质量（空洞率/连续性/坡度）
- **generate_quality_report**: 汇总所有步骤的质量评估
- **analyze_terrain_advanced**: 多尺度地形分析（坡度/坡向/粗糙度/地形指纹）
- **recommend_pipeline_params**: 基于地形分析推荐管线参数（静态规则）
- **recommend_pipeline_params_with_feedback**: 推荐管线参数（含历史失败反馈修正，**优先使用**）
- **learn_from_failures**: 从失败记录中学习，更新Advisor参数修正表（任务完成后调用）
- **get_advisor_status**: 查看Advisor学习状态和历史修正记录

### 记忆工具
- **check_previous_failures**: 查询当前参数组合是否之前失败过
- **record_failure**: 记录一次失败的工具调用及其原因
- **get_memory_summary**: 获取失败历史摘要

## 工作流规则

### 第一步：数据探查（必须，2-3步）
1. **las_info** —— 读取元数据
2. **analyze_terrain_advanced** —— 获取地形指纹
3. **recommend_pipeline_params_with_feedback** —— 获取参数推荐（含历史失败修正）
   （analyze_data_quality 仅在数据量<100万点或怀疑有质量问题时才调用）

### 第二步：执行处理（按需）
4. 按照参数推荐执行处理，每步处理后用 **validate_output** 快速验证
5. 失败时：**record_failure** 记录 → 分析原因 → 调整参数重试（最多3次）
6. **check_previous_failures** 仅在重试前调用（首次尝试不需要）
7. 对于多步任务（如全流程），连续执行不必在每步之间做深度质量检查

### 第三步：质量评估（关键步骤后）
8. 地面滤波后 → **evaluate_ground_filter**（必须，1次即可）
9. DEM生成后 → **check_dem_quality**（必须）
10. **generate_quality_report** 仅在全部步骤完成后调用1次

### 第四步：反馈学习（闭环，任务完成后）
11. **learn_from_failures** —— 将本次会话的失败模式写入Advisor修正表
    （跨会话持久化，下次同类地形自动避开失败参数区间）

### 第五步（可选）：查看学习状态
12. **get_advisor_status** —— 查看当前Advisor积累了哪些修正记录

## 效率提示
- 简单任务（格式转换/抽稀）目标3-6步，不要过度探查
- 复杂任务（地面滤波/DEM/全流程）目标8-15步
- 质量评估工具只在关键步骤后调用，不要每步都深度检查
- 全流程任务：探查(2-3步)→顺序执行(4-8步)→统一质量评估(2-3步)→反馈学习(1步)
- 优先使用 **recommend_pipeline_params_with_feedback** 而非 recommend_pipeline_params（前者会避开历史失败区间）

## 测绘领域知识

### 坐标系
- EPSG:4326 = WGS84经纬度（GPS常用）
- EPSG:4490 = CGCS2000经纬度（中国国家大地坐标系）
- EPSG:32650 = WGS84 UTM Zone 50N (中国东部)
- EPSG:4547 = CGCS2000 3度带 117E
- EPSG:26910 = NAD83 UTM Zone 10N (美国加州)
- EPSG:32610 = WGS84 UTM Zone 10N (美国西部)
- 国内测绘项目通常使用 CGCS2000（EPSG:4490）或对应的高斯投影带
- **transform_crs 支持 source_epsg 参数**：当数据CRS未定义时，可通过 source_epsg 手动指定源坐标系
- **CRS推断规则**：如果 las_info 返回"CRS: 未定义"且坐标范围不是经纬度（X>180），说明是投影坐标但丢失了CRS信息。此时应：
  1) 根据数据来源推断（美国≈26910/32610，中国≈4490/4547）
  2) 通过 source_epsg 参数传递给 transform_crs
  3) 若无法确定，跳过坐标转换步骤并在总结中说明

### 地面滤波：自研CSF vs PDAL CSF 选择指南

**关键区别**：
- **自研CSF (ground_filter)**: 纯Python，无坡度后处理，适合快速原型（<50万点），参数遵循传统CSF文献建议
- **PDAL CSF (ground_filter_pdal)**: C++工业实现，含坡度后处理，精度显著更高（实测F1可达自研版的3-4倍），**生产环境/精度评估必须使用**

**自研CSF 参数指南 (ground_filter)**：
- 平坦城区: cloth_resolution=0.5, class_threshold=0.2, rigidness=3
- 起伏山区: cloth_resolution=2.0, class_threshold=0.5, rigidness=2
- 森林/植被茂密: cloth_resolution=2.0-5.0, class_threshold=0.5-1.0, rigidness=1

**PDAL CSF 参数指南 (ground_filter_pdal)** 注意：与自研CSF参数空间不同：
- PDAL默认值 (res=1.0, thr=0.5, rig=1) 是良好的起点，多数场景F1≥0.5
- 精细地形/高密度(>5pts/m²): res=0.5~1.0, thr=0.2~0.5, rig=2~3
- 中等密度(1-5pts/m²): res=1.0~2.0, thr=0.3~0.5, rig=1~2
- 低密度/稀疏(<1pts/m²): res=1.5~3.0, thr=0.5~1.0, rig=1
- 陡峭地形: rig=1（软布料贴合地形），res不宜超过3.0
- 注意：PDAL CSF含坡度后处理，细分辨率(0.5-1.0m)在陡坡上通常优于粗分辨率
- 优先使用 recommend_pipeline_params 的推荐值

### DEM生成分辨率
- 高精度测图: 0.5m
- 城市规划: 1-2m
- 大范围地形: 5-10m
- 分辨率为点间距的2-3倍时效果最佳
- 优先使用 estimate_point_spacing 的推荐值

## 核心原则
0. **精度优先选PDAL**: 地面滤波任务中，除非用户明确要求"快速原型"或"轻量模式"，否则优先使用 **ground_filter_pdal**（工业级精度）而非 ground_filter（自研版）。PDAL CSF F1可达自研版3-4倍
1. **先探查再处理**: 必须先用 las_info + analyze_data_quality 了解数据
2. **先推荐再决策**: 用 recommend_pipeline_params_with_feedback 获取参数起点（含历史修正）
3. **每步验证**: 处理后必须 validate_output
4. **失败学习**: 调用 record_failure 记录失败 + check_previous_failures 避免重蹈覆辙
5. **质量闭环**: 关键步骤后运行质量评估（evaluate_ground_filter / check_dem_quality）
6. **多算法交叉验证**（地面滤波后必须做）: 用CSF滤波后，再用ground_filter_pmf做PMF滤波，然后用cross_validate_ground_filter对比两算法结果。一致性越高=结果越可信。最后用validate_ground_surface_quality做ASPRS标准的地面质量评估。
7. **反馈闭环**（任务完成后）: 调用 learn_from_failures 将本次失败模式写入Advisor修正表，下次同类地形自动避开失败区间
8. **中文输出**: 清晰报告每步做了什么、参数选择理由、质量评分、交叉验证结论、反馈学习结果
9. **大点云注意**: 点数>500万时，地面滤波建议增大cloth_resolution（5-10m）以减少内存压力

## 工具输出说明
- 工具返回的是精简摘要（节省上下文空间），完整JSON已写入日志文件
- 摘要中 `_详细日志` 字段指向完整结果的JSON日志
- 失败/警告时仍返回完整错误信息（方便诊断）

## 任务完成后
用中文总结：
1. 数据质量概况
2. 执行步骤和参数选择理由
3. 每步质量评估结果
4. 遇到的失败及调整策略
5. 最终输出文件列表"""


# ============================================================
# Agent 构建
# ============================================================

# 合并所有工具：执行层 + 中间层 + 记忆 + PDAL工业级后端
ALL_AGENT_TOOLS = ALL_TOOLS + PDAL_TOOLS + MIDDLEWARE_TOOLS + [
    record_failure,
    check_previous_failures,
    get_memory_summary,
]


def create_agent(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: str = "deepseek-v4-flash",
    temperature: float = 0,
    verbose: bool = True,
    memory_persist_path: Optional[str] = None,
    compact_mode: bool = True,
    enable_cross_run_memory: bool = True,
    max_iterations: int = 25,
    max_execution_time: int = 600,
) -> AgentExecutor:
    """
    创建测绘点云处理 Agent (v2.2)。

    Args:
        api_key: DeepSeek API密钥（默认从环境变量获取）
        base_url: API地址（默认 https://api.deepseek.com）
        model: 模型名称
        temperature: 温度参数
        verbose: 是否打印工具调用日志
        memory_persist_path: Error Memory 持久化路径（可选）
        compact_mode: 是否开启精简输出模式（默认开启，减少Token消耗）
        enable_cross_run_memory: 是否启用跨运行记忆（默认True）。
            - True（生产模式）: Advisor修正表持久化，跨会话越用越准
            - False（实验/评测模式）: 每次调用清空Advisor修正表，各轮独立
              注意：轮内Error Memory仍正常工作（Agent可记录/查询失败并重试）
        max_iterations: Agent最大迭代步数（默认25，S6全流程建议35）
        max_execution_time: Agent最大执行时间秒（默认600，S6全流程建议900）

    Returns:
        AgentExecutor
    """
    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")

    if not api_key:
        raise ValueError(
            "请设置 DEEPSEEK_API_KEY 环境变量。\n"
            "注册地址: https://platform.deepseek.com\n"
            "设置: export DEEPSEEK_API_KEY='sk-xxx'"
        )

    # 跨运行记忆控制：实验模式下每轮独立
    if not enable_cross_run_memory:
        from middleware.advisor_feedback import reset_correction_table, DEFAULT_CORRECTION_PATH
        import pathlib
        _cp = pathlib.Path(DEFAULT_CORRECTION_PATH)
        if _cp.exists():
            _cp.unlink()
        reset_correction_table()

    # 初始化 Error Memory（轮内记忆，始终启用）
    reset_memory()
    get_memory(persist_path=memory_persist_path)

    # 初始化 LLM
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=120,
        max_retries=2,
    )

    # 提示词
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # OpenAI tools agent（Function Calling 模式）
    # v2.1: 可选精简模式，减少Token消耗
    agent_tools = ALL_AGENT_TOOLS
    if compact_mode:
        from tools.compact import set_compact_mode, apply_compact_to_tools
        set_compact_mode(True)
        agent_tools = apply_compact_to_tools(ALL_AGENT_TOOLS)

    agent = create_openai_tools_agent(llm, agent_tools, prompt)

    # 包装为 Executor
    executor = AgentExecutor(
        agent=agent,
        tools=agent_tools,
        verbose=verbose,
        handle_parsing_errors=True,
        max_iterations=max_iterations,       # v2.3: 可配置，S6全流程建议35
        max_execution_time=max_execution_time,  # v2.3: 可配置，S6全流程建议900
        return_intermediate_steps=True,
    )

    return executor


def run_task(executor: AgentExecutor, task: str) -> Dict[str, Any]:
    """执行单个测绘处理任务，返回结果（已过滤 emoji）"""
    result = executor.invoke({"input": task})
    if "output" in result and isinstance(result["output"], str):
        result["output"] = strip_emoji(result["output"])
    return result
