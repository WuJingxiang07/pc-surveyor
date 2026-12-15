"""场景4基线：固定DEM生成。传统做法：固定分辨率不分析点云密度"""
from utils import run_baseline, generate_dem, validate_output

def dem_generate(input_file, output_dir):
    out_dem = f"{output_dir}/scenario4_dem.tif"
    out_dsm = f"{output_dir}/scenario4_dsm.tif"
    # 固定1m分辨率，不根据密度自适应
    result_dem = generate_dem(input_file, out_dem, resolution=1.0, dem_type="DEM")
    result_dsm = generate_dem(input_file, out_dsm, resolution=1.0, dem_type="DSM")
    validate_output(out_dem)
    print(f"[Baseline] DEM: {result_dem[:200]}...")

if __name__ == "__main__":
    import sys
    r = run_baseline("场景4-DEM生成", sys.argv[1], sys.argv[2], dem_generate)
    print(r)
