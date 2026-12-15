"""场景6基线：固定全流程管线。传统做法：串联所有步骤，出错即中断"""
from utils import run_baseline, las_info, las_convert, transform_crs, ground_filter, generate_dem, compute_stats

def pipeline(input_file, output_dir):
    # 步骤1：格式转换
    info = las_info(input_file)
    las1 = f"{output_dir}/scenario6_step1.laz"
    las_convert(input_file, las1)

    # 步骤2：地面滤波（固定参数，在原始UTM坐标系下执行，保证米制参数正确）
    las_g = f"{output_dir}/scenario6_step2_ground.las"
    las_ng = f"{output_dir}/scenario6_step2_nonground.las"
    ground_filter(input_file, las_g, las_ng, cloth_resolution=2.0, class_threshold=0.5, rigidness=2)

    # 步骤3：DEM生成（固定分辨率，在原始UTM坐标系下执行）
    dem = f"{output_dir}/scenario6_dem.tif"
    generate_dem(las_g, dem, resolution=1.0, dem_type="DEM")

    # 步骤4：坐标系转换（NAD83 UTM Zone 10N → WGS84经纬度，仅供归档）
    las_wgs84 = f"{output_dir}/scenario6_step4_wgs84.las"
    transform_crs(las_g, las_wgs84, target_epsg=4326, source_epsg=26910)

    # 步骤5：统计报告
    stats = compute_stats(las_g)
    print(f"[Baseline] 全流程完成，统计: {stats[:200]}...")
    # 出错即中断（无错误恢复机制）

if __name__ == "__main__":
    import sys
    r = run_baseline("场景6-全流程", sys.argv[1], sys.argv[2], pipeline)
    print(r)
