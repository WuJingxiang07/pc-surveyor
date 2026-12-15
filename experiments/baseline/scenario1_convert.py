"""
场景1基线：固定格式转换脚本
传统做法：固定写死转换为LAZ，不读取分析元数据
"""
from utils import run_baseline, las_info, las_convert, validate_output

def convert(input_file, output_dir):
    info = las_info(input_file)
    print(f"[Baseline] 元数据: {info[:200]}...")
    out = f"{output_dir}/scenario1_converted.laz"
    result = las_convert(input_file, out, target_format="laz")
    validate_output(out)
    print(f"[Baseline] 转换完成: {result[:200]}...")

if __name__ == "__main__":
    import sys
    result = run_baseline("场景1-格式转换", sys.argv[1], sys.argv[2], convert)
    print(result)
