# -*- coding: utf-8 -*-
"""
PC-Surveyor 实验启动器
=====================
交互式菜单，一键运行论文各实验

用法:
  python launch_experiments.py
"""
import os, sys, time, subprocess, json
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GREEN = "\033[92m"; RED = "\033[91m"; YELLOW = "\033[93m"; BOLD = "\033[1m"; RESET = "\033[0m"

PYTHON = sys.executable

# PDAL 自动检测
from tools.pdal_config import find_pdal_python
PDAL_PYTHON = find_pdal_python()

# ESC 键输入支持（独立实现，不依赖 launch_agent）
if sys.platform == "win32":
    import msvcrt
    def input_esc(prompt=""):
        if prompt:
            print(prompt, end="", flush=True)
        chars = []
        while True:
            ch = msvcrt.getch()
            if ch == b"\x1b":
                print("ESC")
                return None
            elif ch == b"\r":
                print()
                return "".join(chars)
            elif ch == b"\x08":
                if chars:
                    chars.pop()
                    print("\b \b", end="", flush=True)
            elif ch == b"\xe0":
                msvcrt.getch()
            else:
                try:
                    c = ch.decode("utf-8")
                    chars.append(c)
                    print(c, end="", flush=True)
                except UnicodeDecodeError:
                    pass
else:
    input_esc = input


def log(msg, color=""):
    print(f"  {datetime.now().strftime('%H:%M:%S')}  {color}{msg}{RESET}")


def run_cmd(cmd, timeout=600, use_pdal=False):
    """运行命令，实时输出"""
    python = PDAL_PYTHON if use_pdal and PDAL_PYTHON else PYTHON
    if use_pdal and not PDAL_PYTHON:
        log("需要 PDAL 环境，但未检测到。设置 PDAL_PYTHON 环境变量。", RED)
        return False, 0
    t0 = time.time()
    log(f"执行: {python} {' '.join(cmd)}")
    try:
        r = subprocess.run(
            [python] + cmd,
            cwd=str(PROJECT_ROOT),
            timeout=timeout,
            env={**os.environ, "DEEPSEEK_API_KEY": os.environ.get("DEEPSEEK_API_KEY", "")},
        )
        elapsed = time.time() - t0
        return r.returncode == 0, elapsed
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        log(f"超时 ({elapsed:.0f}s)", RED)
        return False, elapsed
    except Exception as e:
        elapsed = time.time() - t0
        log(f"执行失败: {e}", RED)
        return False, elapsed


# ============================================================
# 实验菜单项
# ============================================================

def exp_s1_s6_quick():
    """S1-S6 快速验证（合成数据）"""
    log("S1-S6 快速验证（合成数据，单Agent）", BOLD)
    from launch_agent import run_single_agent
    scenarios = [
        ("S1", "格式转换", "用las_info读取元数据，转换成LAZ，验证输出。"),
        ("S2", "坐标转换", "用las_info读取CRS，如有则转换到EPSG:4326，无则跳过。验证输出。"),
        ("S3", "地面滤波", "对这份点云做地面滤波：las_info分析，ground_filter_pdal自适应选参，evaluate评估。"),
        ("S4", "DEM生成", "从点云生成DEM和DSM：las_info→地面滤波→生成DEM/DSM→验证。"),
        ("S5", "点云抽稀", "分析密度，体素+随机联合抽稀到~10pts/m²，验证输出。"),
        ("S6", "全流程", "完整处理：las_info→las_convert→坐标转换→ground_filter_pdal→generate_dem→质量报告。"),
    ]
    data = "data/raw/synthetic_urban.las"
    for sid, name, task in scenarios:
        log(f"{sid} {name}")
        r = run_single_agent(data, task, sid)
        ok, elapsed = r[1], r[2]
        status = f"{GREEN}OK{RESET}" if ok else f"{RED}FAIL{RESET}"
        print(f"      {status} ({elapsed:.0f}s)")


def exp_s1_s6_full():
    """S1-S6 完整验证"""
    log("S1-S6 完整验证（合成+Alameda，单+双Agent）", BOLD)
    log("此实验需较长时间（~30分钟），确认继续?", YELLOW)


def exp_ablation():
    """消融实验"""
    log("消融实验 — 组件贡献量化", BOLD)
    script = "experiments/ablation/ablation_runner.py"
    n = input_esc("  重复次数 [1]: ") or "1"
    n = n.strip() or "1"
    log(f"运行 n={n}（预计 {int(n)*10} 分钟）")
    ok, elapsed = run_cmd([script, "--repeat", n])
    status = f"{GREEN}OK{RESET}" if ok else f"{RED}FAIL{RESET}"
    log(f"消融实验: {status} ({elapsed:.0f}s)")


def exp_baseline():
    """基线对比"""
    log("B0 vs B1 vs Agent 基线对比", BOLD)
    if not os.path.exists(PDAL_PYTHON):
        log("需要 PDAL 环境，跳过", RED)
        return
    log("运行基线对比（预计 5 分钟）")
    ok, elapsed = run_cmd(["experiments/stronger_baselines.py"], use_pdal=True)
    status = f"{GREEN}OK{RESET}" if ok else f"{RED}FAIL{RESET}"
    log(f"基线对比: {status} ({elapsed:.0f}s)")


def exp_e7():
    """E7 编排消融"""
    log("E7 全流程编排消融", BOLD)
    script = "experiments/e7_run_batch.py"
    log("运行 E7（预计 10 分钟）")
    ok, elapsed = run_cmd([script, "Full", "Alameda"])
    status = f"{GREEN}OK{RESET}" if ok else f"{RED}FAIL{RESET}"
    log(f"E7: {status} ({elapsed:.0f}s)")


def exp_isprs():
    """ISPRS 基准"""
    log("ISPRS 基准验证（需 PDAL）", BOLD)
    if not os.path.exists(PDAL_PYTHON):
        log("需要 PDAL 环境，跳过", RED)
        return
    log("运行 ISPRS 评估（预计 3 分钟）")
    ok, elapsed = run_cmd(["experiments/isprs_benchmark_eval.py"])
    status = f"{GREEN}OK{RESET}" if ok else f"{RED}FAIL{RESET}"
    log(f"ISPRS: {status} ({elapsed:.0f}s)")


def exp_pdal_tune():
    """PDAL 参数扫描"""
    log("PDAL CSF 参数扫描", BOLD)
    if not os.path.exists(PDAL_PYTHON):
        log("需要 PDAL 环境，跳过", RED)
        return
    log("运行参数扫描（预计 5 分钟）")
    ok, elapsed = run_cmd(["experiments/pdal_tune.py"], use_pdal=True)
    status = f"{GREEN}OK{RESET}" if ok else f"{RED}FAIL{RESET}"
    log(f"参数扫描: {status} ({elapsed:.0f}s)")


def exp_b1_sensitivity():
    """B1 敏感性分析"""
    log("B1 敏感性分析 — fine/coarse 变体对比", BOLD)
    if not os.path.exists(PDAL_PYTHON):
        log("需要 PDAL 环境，跳过", RED)
        return
    log("运行 B1 敏感性分析（预计 5 分钟）")
    ok, elapsed = run_cmd(["experiments/b1_sensitivity.py"], use_pdal=True)
    log(f"B1敏感性: {GREEN if ok else RED}{'OK' if ok else 'FAIL'}{RESET} ({elapsed:.0f}s)")


def exp_xgboost():
    """XGBoost 基线"""
    log("XGBoost 基线 — ML能否突破信息瓶颈", BOLD)
    if not os.path.exists(PDAL_PYTHON):
        log("需要 PDAL 环境，跳过", RED)
        return
    log("运行 XGBoost 基线（预计 10 分钟）")
    ok, elapsed = run_cmd(["experiments/xgboost_phase2_cv.py"])
    log(f"XGBoost: {GREEN if ok else RED}{'OK' if ok else 'FAIL'}{RESET} ({elapsed:.0f}s)")


def exp_cross_vendor():
    """跨厂商对比"""
    log("跨厂商对比 — 2×2 矩阵", BOLD)
    log("需配置多个API Key（_keys.txt）", YELLOW)
    log("运行跨厂商对比（预计 15 分钟）")
    ok, elapsed = run_cmd(["experiments/ablation/ablation_runner.py", "--repeat", "1", "--cross-vendor"])
    log(f"跨厂商: {GREEN if ok else RED}{'OK' if ok else 'FAIL'}{RESET} ({elapsed:.0f}s)")


def exp_multi_site():
    """多站点泛化"""
    log("多站点泛化 — 10数据集 × 6场景", BOLD)
    log("运行多站点泛化（预计 20 分钟）")
    ok, elapsed = run_cmd(["experiments/multi_site_runner.py"])
    log(f"多站点: {GREEN if ok else RED}{'OK' if ok else 'FAIL'}{RESET} ({elapsed:.0f}s)")


def exp_voting():
    """三算法投票"""
    log("三算法投票 — CSF+PMF+PTD", BOLD)
    if not os.path.exists(PDAL_PYTHON):
        log("需要 PDAL 环境，跳过", RED)
        return
    log("运行 CSF+PMF（需PDAL）")
    ok1, _ = run_cmd(["experiments/b1_csf_pmf.py"], use_pdal=True)
    log("运行 PTD + 投票")
    ok2, elapsed = run_cmd(["experiments/b1_ptd_voting.py"])
    ok = ok1 and ok2
    log(f"三算法投票: {GREEN if ok else RED}{'OK' if ok else 'FAIL'}{RESET} ({elapsed:.0f}s)")


def exp_srtm():
    """SRTM 验证"""
    log("SRTM 卫星高程独立验证", BOLD)
    log("运行 SRTM 验证（预计 3 分钟）")
    ok, elapsed = run_cmd(["experiments/srtm_validation.py"])
    log(f"SRTM: {GREEN if ok else RED}{'OK' if ok else 'FAIL'}{RESET} ({elapsed:.0f}s)")


# ============================================================
# 主菜单
# ============================================================

EXPERIMENTS = [
    ("S1-S6 快速验证",  "6场景 × 合成数据，单Agent ~4分钟", exp_s1_s6_quick),
    ("消融实验",        "组件贡献量化 n可调 × 2数据集", exp_ablation),
    ("基线对比",        "B0 vs B1 vs Agent 基线（需PDAL）", exp_baseline),
    ("B1 敏感性分析",   "B1变体 fine/coarse 对比（需PDAL）", exp_b1_sensitivity),
    ("E7 编排消融",     "S6全流程编排能力消融", exp_e7),
    ("XGBoost 基线",    "ML基线对比（需PDAL）", exp_xgboost),
    ("跨厂商对比",      "DeepSeek/千问 × Flash/Pro 2×2", exp_cross_vendor),
    ("多站点泛化",      "10数据集 × 6场景泛化验证", exp_multi_site),
    ("三算法投票",      "CSF+PMF+PTD 投票融合（需PDAL）", exp_voting),
    ("SRTM 验证",       "卫星高程独立验证", exp_srtm),
    ("ISPRS 基准",      "人工标注基准验证（需PDAL）", exp_isprs),
    ("PDAL 参数扫描",   "CSF网格搜索最优参数（需PDAL）", exp_pdal_tune),
]


def main():
    while True:
        print("\n")
        print("  ╔══════════════════════════════════════════════╗")
        print("  ║   PC-Surveyor — 实验验证                      ║")
        print("  ╚══════════════════════════════════════════════╝")
        print()
        for i, (name, desc, _) in enumerate(EXPERIMENTS, 1):
            print(f"  [{i}] {name}")
            print(f"      {desc}")
        print()
        print(f"  [A] 全部（不含完整验证）    [ESC] 返回")
        print(f"  {'─' * 48}")

        c = input_esc("  选择: ")
        if c is None:
            return
        c = c.strip().upper()
        if c == "A":
            skip = {exp_s1_s6_full, exp_multi_site, exp_cross_vendor}  # 跳过长耗时实验
            t0 = time.time()
            for i, (name, _, func) in enumerate(EXPERIMENTS):
                if func in skip:
                    log(f"跳过 {name}（耗时较长）", YELLOW)
                    continue
                log(f"--- {name} ---")
                func()
            log(f"全部完成 ({time.time()-t0:.0f}s)", GREEN)
        else:
            try:
                idx = int(c) - 1
                if 0 <= idx < len(EXPERIMENTS):
                    try:
                        EXPERIMENTS[idx][2]()
                    except Exception as e:
                        log(f"运行失败: {e}", RED)
                        import traceback; traceback.print_exc()
            except ValueError:
                pass

        input("\n  按回车继续...")


def _check_deps():
    """检查核心依赖"""
    missing = []
    for mod in ["langchain", "langchain_openai", "laspy", "numpy", "scipy"]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print(f"\n  {RED}缺少依赖: {', '.join(missing)}{RESET}")
        print(f"  请运行: pip install -r requirements.txt")
        return False
    return True


if __name__ == "__main__":
    if not _check_deps():
        input("  按回车退出...")
        sys.exit(1)
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n  退出")
    except Exception as e:
        print(f"\n  程序异常: {e}")
        import traceback; traceback.print_exc()
        input("  按回车退出...")
