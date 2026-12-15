"""场景5基线：固定抽稀。传统做法：固定10%比例"""
from utils import run_baseline, decimate_random, validate_output

def decimate(input_file, output_dir):
    out = f"{output_dir}/scenario5_decimated.las"
    result = decimate_random(input_file, out, keep_ratio=0.1)
    validate_output(out)
    print(f"[Baseline] 抽稀: {result[:200]}...")

if __name__ == "__main__":
    import sys
    r = run_baseline("场景5-点云抽稀", sys.argv[1], sys.argv[2], decimate)
    print(r)
