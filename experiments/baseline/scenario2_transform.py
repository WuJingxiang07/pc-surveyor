"""场景2基线：固定坐标系转换。传统做法：固定写死EPSG:4490"""
from utils import run_baseline, transform_crs, validate_output

def transform(input_file, output_dir):
    out = f"{output_dir}/scenario2_wgs84.las"
    # 传统脚本：固定EPSG，需知道源坐标系（已知数据为NAD83 UTM Zone 10N）
    result = transform_crs(input_file, out, target_epsg=4326, source_epsg=26910)
    validate_output(out)
    print(f"[Baseline] CRS转换: {result[:200]}...")

if __name__ == "__main__":
    import sys
    r = run_baseline("场景2-坐标转换", sys.argv[1], sys.argv[2], transform)
    print(r)
