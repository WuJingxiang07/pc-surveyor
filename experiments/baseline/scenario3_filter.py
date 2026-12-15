"""场景3基线：固定参数地面滤波。传统做法：固定CSF参数不分析地形"""
from utils import run_baseline, ground_filter, validate_output

def filter_ground(input_file, output_dir):
    out_g = f"{output_dir}/scenario3_ground.las"
    out_ng = f"{output_dir}/scenario3_nonground.las"
    # 固定参数：城区默认值，不对数据做自适应
    result = ground_filter(input_file, out_g, out_ng,
        cloth_resolution=2.0, class_threshold=0.5, rigidness=3)
    validate_output(out_g)
    print(f"[Baseline] 滤波: {result[:200]}...")

if __name__ == "__main__":
    import sys
    r = run_baseline("场景3-地面滤波", sys.argv[1], sys.argv[2], filter_ground)
    print(r)
