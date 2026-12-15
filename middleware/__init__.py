"""
中间层 (Middleware Layer)
========================
在 LLM Agent（决策层）与测绘工具集（执行层）之间提供：
  - 数据预处理（质量分析、离群去除、去噪）
  - 自动质量评估（滤波/DEM 多指标验证）
  - 增强参数推荐（多尺度地形分析）

设计原则：纯 Python/NumPy/SciPy，不依赖 GPU 或深度学习模型，
确保在任意测绘工作站上可运行。每个模块以 LangChain @tool 暴露给 Agent，
同时保留普通函数接口供其他工具直接调用。
"""

from middleware.preprocessing import (
    analyze_data_quality,
    remove_outliers_sor,
    estimate_point_spacing,
)

from middleware.quality import (
    evaluate_ground_filter,
    check_dem_quality,
    generate_quality_report,
)

from middleware.advisor import (
    analyze_terrain_advanced,
    recommend_pipeline_params,
)

from middleware.advisor_feedback import (
    learn_from_failures,
    recommend_pipeline_params_with_feedback,
    get_advisor_status,
    ADVISOR_FEEDBACK_TOOLS,
    ADVISOR_FEEDBACK_DESCRIPTIONS,
)

# 新的中间层工具（注入到 Agent 工具列表）
MIDDLEWARE_TOOLS = [
    # 预处理
    analyze_data_quality,
    remove_outliers_sor,
    estimate_point_spacing,
    # 质量评估
    evaluate_ground_filter,
    check_dem_quality,
    generate_quality_report,
    # 参数推荐（静态规则）
    analyze_terrain_advanced,
    recommend_pipeline_params,
    # Advisor 反馈学习（记忆闭环）
    learn_from_failures,
    recommend_pipeline_params_with_feedback,
    get_advisor_status,
]

MIDDLEWARE_DESCRIPTIONS = {
    "analyze_data_quality": "分析点云数据质量（噪声/密度/异常检测）",
    "remove_outliers_sor": "SOR统计离群去除",
    "estimate_point_spacing": "估算平均点间距",
    "evaluate_ground_filter": "自动评估地面滤波质量（多指标）",
    "check_dem_quality": "检查DEM质量（空洞率/连续性）",
    "generate_quality_report": "生成综合质量评估报告",
    "analyze_terrain_advanced": "增强地形分析（坡度/坡向/粗糙度）",
    "recommend_pipeline_params": "推荐完整管线参数（静态规则）",
    "learn_from_failures": "从失败记录中学习，更新Advisor参数修正表",
    "recommend_pipeline_params_with_feedback": "推荐管线参数（含历史失败反馈修正）",
    "get_advisor_status": "查看Advisor学习状态和修正记录",
}
