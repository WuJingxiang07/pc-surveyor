# -*- coding: utf-8 -*-
"""
PC-Surveyor 一键启动器 v3
=======================
交互式菜单：自动发现数据 → 多选文件（批量跑）→ 选场景 → 选模式 → 运行
支持并行（多密钥时同时跑多个文件）
"""
import argparse, os, sys, time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# ESC 键输入支持
if sys.platform == "win32":
    import msvcrt
    def input_esc(prompt=""):
        """input() 的替代，按 ESC 返回 None"""
        if prompt:
            print(prompt, end="", flush=True)
        chars = []
        while True:
            ch = msvcrt.getch()
            if ch == b"\x1b":  # ESC
                print("ESC")
                return None
            elif ch == b"\r":  # Enter
                print()
                return "".join(chars)
            elif ch == b"\x08":  # Backspace
                if chars:
                    chars.pop()
                    print("\b \b", end="", flush=True)
            elif ch == b"\xe0":  # Arrow key prefix, skip next
                msvcrt.getch()
            else:
                try:
                    c = ch.decode("utf-8")
                    chars.append(c)
                    print(c, end="", flush=True)
                except UnicodeDecodeError:
                    pass
else:
    def input_esc(prompt=""):
        return input(prompt)

# ANSI 颜色
GREEN = "\033[92m"; RED = "\033[91m"; YELLOW = "\033[93m"; BOLD = "\033[1m"; RESET = "\033[0m"

# LangChain 进度回调
try:
    from langchain.callbacks.base import BaseCallbackHandler
    class _ProgressCallback(BaseCallbackHandler):
        def __init__(self):
            self.t0 = time.time()
            self.count = 0
            self.current_tool = ""
        def on_tool_start(self, serialized, input_str, **kwargs):
            self.count += 1
            self.current_tool = serialized.get("name", "?")
            e = time.time() - self.t0
            print(f"  [{self.count}步 · {e:.0f}s] {self.current_tool} ...", end="", flush=True)
        def on_tool_end(self, output, **kwargs):
            e = time.time() - self.t0
            print(f"\r  [{self.count}步 · {e:.0f}s] {GREEN}OK{RESET} — {self.current_tool}")
        def on_tool_error(self, error, **kwargs):
            e = time.time() - self.t0
            print(f"\r  [{self.count}步 · {e:.0f}s] {RED}FAIL{RESET} — {self.current_tool}")
    _HAS_CALLBACK = True
except ImportError:
    _HAS_CALLBACK = False

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

SCENARIOS = {
    "1": {"id": "S1", "name": "格式转换 (LAS<->LAZ)", "task": "把这份LAS点云文件用las_info读取元数据，然后转换成LAZ压缩格式，最后验证输出文件。"},
    "2": {"id": "S2", "name": "坐标系转换", "task": "把这份LAS点云文件转换到WGS84经纬度坐标系（EPSG:4326）。请先用las_info读取原始CRS信息，再使用transform_crs转换，最后验证输出。"},
    "3": {"id": "S3", "name": "地面滤波 (CSF自适应参数)", "task": "对这份点云做地面滤波：先用las_info分析点云特性，然后用ground_filter_pdal（PDAL CSF工业级实现）选择合适的参数（resolution, threshold, rigidness）。输出地面点和非地面点两个LAS文件，用evaluate_ground_filter评估质量，验证结果。"},
    "4": {"id": "S4", "name": "DEM+DSM生成", "task": "从这份点云生成DEM和DSM：先用las_info了解点云密度，做地面滤波（ground_filter_pdal），然后用地面点生成DEM，全部点生成DSM。根据密度选择合适分辨率，验证输出。"},
    "5": {"id": "S5", "name": "点云抽稀", "task": "对这份点云做抽稀：先用las_info分析当前密度，先用体素抽稀再用随机抽稀，达到目标密度约10 pts/m^2。验证输出。"},
    "6": {"id": "S6", "name": "全流程 (分析-压缩-滤波-DEM-报告)", "task": "对这份LAS点云执行完整的测绘内业处理流程：1)用las_info了解数据 2)格式转换为LAZ 3)坐标系转换（如CRS已知）4)地面滤波（ground_filter_pdal，自适应参数）5)生成DEM 6)生成统计报告。每步验证，失败则调整重试。"},
}


def discover_las_files():
    """自动发现 data/raw/ 下所有 .las/.laz 文件"""
    data_dir = PROJECT_ROOT / "data" / "raw"
    if not data_dir.exists():
        return []
    files = sorted(data_dir.rglob("*.las")) + sorted(data_dir.rglob("*.laz"))
    return [str(f.relative_to(PROJECT_ROOT)) for f in files]


def pick_files(files):
    """多选文件，空格分隔，all=全选"""
    if not files:
        print("\n  [提示] data/raw/ 下没有找到 .las 文件")
        custom = input("  请输入文件路径: ").strip()
        return [custom] if custom else []

    print("\n  可用数据文件（可多选，空格分隔）:")
    print(f"  {'─' * 55}")
    for i, f in enumerate(files, 1):
        full_path = PROJECT_ROOT / f
        if full_path.exists():
            size_mb = full_path.stat().st_size / (1024 * 1024)
            pts = "?"; z_range = ""; crs = ""
            try:
                import laspy
                with laspy.open(str(full_path)) as lf:
                    pts = f"{lf.header.point_count:,}"
                    z_min, z_max = lf.header.min_z, lf.header.max_z
                    z_range = f"  Z: {z_min:.0f}–{z_max:.0f}m"
                    try:
                        for v in lf.header.crs:
                            if v: crs = f"  EPSG:{v}"; break
                    except Exception: pass
            except Exception: pass
            print(f"  [{i}] {Path(f).name}  {size_mb:.1f}MB  {pts}点{z_range}{crs}")
        else:
            print(f"  [{i}] {Path(f).name}")
    print(f"  [0] 自己输入路径    [B] 返回    [all] 全选")
    print(f"  {'─' * 55}")
    print(f"  可多选，空格分隔")

    while True:
        choice = input_esc("  选择文件 [1]: ")
        if choice is None:  # ESC
            return None
        choice = choice.strip() or "1"
        if choice.upper() == "B":
            return None
        if choice == "0":
            p = input("  输入LAS文件路径: ").strip()
            return [p] if p else []

        # "all" = 全选
        if choice.lower() == "all":
            return list(files)

        # 解析: "1 3 5" 或 "1,3,5"
        selected = []
        for part in choice.replace(",", " ").split():
            try:
                idx = int(part) - 1
                if 0 <= idx < len(files):
                    selected.append(files[idx])
            except ValueError:
                pass

        if selected:
            return selected
        print("  无效选择，重试")


def pick_scenario():
    """选场景"""
    print(f"\n  场景:")
    print(f"  {'─' * 45}")
    for key, s in SCENARIOS.items():
        print(f"  [{key}] {s['name']}")
    print(f"  [0] 自己输入任务    [B] 返回")
    print(f"  {'─' * 45}")

    while True:
        choice = input_esc("  选择场景 [3]: ")
        if choice is None:
            return None
        choice = choice.strip() or "3"
        if choice.upper() == "B":
            return None
        if choice == "0":
            task = input("  输入中文任务描述: ").strip()
            return {"id": "custom", "name": "自定义", "task": task} if task else None
        if choice in SCENARIOS:
            return SCENARIOS[choice]
        print("  无效选择，重试")


def pick_mode():
    """选模式"""
    print(f"\n  模式: [1] 单Agent  [2] 双Agent(Planner-Worker)  [ESC] 返回")
    choice = input_esc("  选择模式 [1]: ")
    if choice is None or choice.strip().upper() == "B":
        return None
    choice = choice.strip() or "1"
    return "dual" if choice == "2" else "single"


def load_keys():
    """从 _keys.txt 加载密钥。格式: 密钥 | 备注"""
    keys = []
    keys_file = PROJECT_ROOT / "_keys.txt"
    if keys_file.exists():
        for line in keys_file.read_text(encoding="utf-8").strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            k = parts[0]
            label = parts[1] if len(parts) > 1 else k[:10] + "****" + k[-4:]
            if k.startswith("sk-"):
                keys.append({"key": k, "label": label})
    # 兜底：环境变量
    if not keys:
        env_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if env_key:
            keys.append({"key": env_key, "label": "环境变量"})
    return keys


def _log_run(data_file, scenario, model_label, model_id, base_url, success, elapsed, output_dir, error=""):
    """追加运行记录到 _history.log"""
    log_file = PROJECT_ROOT / "_history.log"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status = "OK" if success else "FAIL"
    line = f"[{ts}] {status} | {scenario} | {data_file} | {model_label} | {model_id} | {base_url} | {elapsed:.0f}s | {output_dir}"
    if error:
        line += f" | {error[:100]}"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_single_agent(data_file: str, task: str, scenario_id: str, api_key: str = None, model: str = "deepseek-v4-flash", base_url: str = None):
    """单Agent模式，返回 (data_file, success, elapsed, steps, output_dir, error_msg)"""
    from agent.agent_core import create_agent, strip_emoji

    fname = Path(data_file).stem
    output_dir = PROJECT_ROOT / "data" / "runs" / f"{scenario_id}_{fname}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # api_key 可以是字符串或 {"key": ..., "label": ...}
    if isinstance(api_key, dict):
        os.environ["DEEPSEEK_API_KEY"] = api_key["key"]
    elif api_key:
        os.environ["DEEPSEEK_API_KEY"] = api_key
    if base_url:
        os.environ["DEEPSEEK_BASE_URL"] = base_url

    agent = create_agent(
        model=model, temperature=0, verbose=False,
        enable_cross_run_memory=False, max_iterations=40, max_execution_time=900,
        base_url=base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    )

    print(f"  [{Path(data_file).name}]")

    t0 = time.time()
    try:
        callbacks = [_ProgressCallback()] if _HAS_CALLBACK else None
        result = agent.invoke(
            {"input": f"{task}\n\n数据文件路径: {data_file}\n输出目录: {output_dir}"},
            config={"callbacks": callbacks} if callbacks else None,
        )
        steps = len(result.get("intermediate_steps", []))
        elapsed = time.time() - t0
        out_files = list(output_dir.glob("*"))
        las_files = [f.name for f in out_files if f.suffix in (".las", ".laz")]
        tif_files = [f.name for f in out_files if f.suffix == ".tif"]
        print(f"\r  [{Path(data_file).name}] {GREEN}OK{RESET} {elapsed:.0f}s")
        for f in las_files + tif_files:
            print(f"    → {f}")
        if not las_files and not tif_files:
            print(f"    输出: {output_dir}")
        return (data_file, True, elapsed, steps, output_dir, "")
    except (KeyboardInterrupt, SystemExit):
        elapsed = time.time() - t0
        # 吞掉后续异常输出
        try:
            sys.stderr.flush()
            import io; sys.stderr = io.StringIO()
        except Exception:
            pass
        print(f"\r  [{Path(data_file).name}] {YELLOW}中断{RESET} {elapsed:.0f}s")
        return (data_file, False, elapsed, 0, output_dir, "用户中断")
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\r  [{Path(data_file).name}] {RED}FAIL{RESET}: {e} ({elapsed:.0f}s)")
        return (data_file, False, elapsed, 0, output_dir, str(e))


def run_batch(data_files, scenario, mode, configs):
    """批量运行：多个文件 × 同一场景。configs = [{"model_id":..., "keys":[...], "base_url":..., "label":...}, ...]"""
    n_files = len(data_files)
    all_keys = [k for c in configs for k in c["keys"]]
    n_keys = len(all_keys)

    # 并行度
    parallel = 1
    if n_keys > 1 and n_files > 1:
        max_p = min(n_keys, n_files)
        print(f"\n  共 {n_files} 个文件, {n_keys} 个密钥, {len(configs)} 个模型")
        print(f"  [1] 串行（逐个处理）")
        print(f"  [2] 并行（最多 {max_p} 个并发）")
        c = input(f"  选择 [2]: ").strip()
        if c != "1":
            parallel = max_p
            print(f"  [并行模式] {parallel} 并发")
        else:
            print(f"  [串行模式] 依次处理")
    elif n_files > 1:
        print(f"\n  [串行模式] {n_files} 个文件依次处理")

    results = []

    if parallel > 1:
        def worker(file_path, config):
            fname = Path(file_path).name
            key_dict = config["keys"][0]  # 并行模式每config取第一个key
            print(f"  [启动] {fname} ← {config['label']} / {key_dict['label']}")
            if mode == "single":
                return run_single_agent(file_path, scenario["task"], scenario["id"],
                    api_key=key_dict, model=config["model_id"], base_url=config["base_url"])
            else:
                return (file_path, False, 0, 0, None, "dual not supported in parallel")

        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = {}
            for i, f in enumerate(data_files):
                cfg = configs[i % len(configs)]
                fut = pool.submit(worker, f, cfg)
                futures[fut] = f

            for fut in as_completed(futures):
                r = fut.result()
                results.append(r)
                data_file, success, elapsed, steps, out_dir, err = r
                fname = Path(data_file).name
                status = f"{GREEN}OK{RESET}" if success else f"{RED}FAIL{RESET}"
                print(f"  [{len(results)}/{n_files}] {fname}: {status} ({elapsed:.0f}s)")

    else:
        for i, data_file in enumerate(data_files, 1):
            fname = Path(data_file).name
            cfg = configs[i % len(configs)]
            key_dict = cfg["keys"][0]
            print(f"\n  [{i}/{n_files}] {fname}")
            print(f"  [模型] {cfg['label']} | [密钥] {key_dict['label']}")
            print(f"  {'─' * 45}")

            if mode == "dual":
                out_dir, err = _run_dual(data_file, scenario["task"], scenario["id"])
                results.append((data_file, out_dir is not None, 0, 0, out_dir, err))
            else:
                r = run_single_agent(data_file, scenario["task"], scenario["id"],
                    api_key=key_dict, model=cfg["model_id"], base_url=cfg["base_url"])
                results.append(r)

    # 汇总
    ok = sum(1 for r in results if r[1])
    total_time = sum(r[2] for r in results)
    print(f"\n  {'═' * 55}")
    color = GREEN if ok == n_files else YELLOW if ok > 0 else RED
    print(f"  {color}{BOLD}{ok}/{n_files} 成功{RESET}  |  总耗时: {total_time:.0f}s")
    for r in results:
        fname = Path(r[0]).name
        _, success, elapsed, steps, out_dir, err = r
        if success and out_dir:
            print(f"    → {out_dir}")
        elif not success and err:
            print(f"    {RED}{fname}: {err[:120]}{RESET}")
    return results


def _run_dual(data_file: str, task: str, scenario_id: str):
    """双Agent模式，返回 (output_dir, error_msg)"""
    from agent.multi_agent import run_dual_agent as _real_dual

    output_dir = PROJECT_ROOT / "data" / "runs" / f"{scenario_id}_dual_{Path(data_file).stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"  [双Agent] 启动 Planner + Worker...")

    t0 = time.time()
    try:
        cb = [_ProgressCallback()] if _HAS_CALLBACK else None
        result = _real_dual(task=task, data_file=data_file, output_dir=str(output_dir), callbacks=cb)
        elapsed = time.time() - t0
        print(f"\r  [{Path(data_file).name}] {GREEN}OK{RESET} {elapsed:.0f}s")
        out_files = list(output_dir.glob("*"))
        for f in out_files:
            if f.suffix in (".las", ".laz", ".tif"):
                print(f"    → {f.name}")
        return (output_dir, "")
    except (KeyboardInterrupt, SystemExit):
        elapsed = time.time() - t0
        try:
            sys.stderr.flush()
            import io; sys.stderr = io.StringIO()
        except Exception:
            pass
        print(f"\r  [{Path(data_file).name}] {YELLOW}中断{RESET} {elapsed:.0f}s")
        return (None, "用户中断")
    except Exception as e:
        elapsed = time.time() - t0
        err_msg = str(e)
        print(f"  [{Path(data_file).name}] {RED}FAIL{RESET}: {err_msg} ({elapsed:.0f}s)")
        return (None, err_msg)


def load_models():
    """从 _models.txt 读取模型配置。格式: 显示名 | model_id | base_url | 备注"""
    models = []
    models_file = PROJECT_ROOT / "_models.txt"
    if models_file.exists():
        for line in models_file.read_text(encoding="utf-8").strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 3:
                models.append({"label": parts[0], "id": parts[1], "url": parts[2]})
    # 兜底
    if not models:
        models = [
            {"label": "DeepSeek V4-Flash (均衡)", "id": "deepseek-v4-flash", "url": "https://api.deepseek.com/v1"},
            {"label": "DeepSeek V4-Pro (旗舰)", "id": "deepseek-v4-pro", "url": "https://api.deepseek.com/v1"},
        ]
    return models


def save_models(models):
    """将模型列表写回 _models.txt"""
    models_file = PROJECT_ROOT / "_models.txt"
    lines = ["# PC-Surveyor 模型配置", "# 格式: 显示名 | model_id | base_url | 备注", ""]
    for m in models:
        lines.append(f"{m['label']} | {m['id']} | {m['url']} |")
    models_file.write_text("\n".join(lines), encoding="utf-8")


def save_keys(keys):
    """将密钥列表写回 _keys.txt"""
    keys_file = PROJECT_ROOT / "_keys.txt"
    lines = ["# PC-Surveyor 密钥配置", "# 格式: 密钥 | 备注（哪个模型/用途）"]
    for k in keys:
        lines.append(f"{k['key']} | {k['label']}")
    keys_file.write_text("\n".join(lines), encoding="utf-8")


def add_model_menu(models):
    """添加模型"""
    print("\n  [添加模型]")
    label = input("  显示名 (如: DeepSeek V4-Flash): ").strip()
    if not label:
        print("  取消。")
        return models
    mid = input("  model_id (如: deepseek-v4-flash): ").strip()
    url = input("  base_url (如: https://api.deepseek.com/v1): ").strip()
    if label and mid and url:
        models.append({"label": label, "id": mid, "url": url})
        save_models(models)
        print(f"  已添加: {label}")
    else:
        print("  信息不完整，取消。")
    return models


def remove_model_menu(models):
    """删除模型"""
    if len(models) <= 1:
        print("  至少保留一个模型。")
        return models
    print("\n  [删除模型]")
    for i, m in enumerate(models, 1):
        print(f"    [{i}] {m['label']}")
    choice = input("  删除哪个? [取消=回车]: ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(models):
            removed = models.pop(idx)
            save_models(models)
            print(f"  已删除: {removed['label']}")
    except (ValueError, IndexError):
        pass
    return models


def add_key_menu(keys):
    """添加密钥"""
    print("\n  [添加密钥]")
    print(f"  获取: https://platform.deepseek.com  |  https://dashscope.aliyun.com")
    key = input("  密钥 (sk-...): ").strip()
    if not key or not key.startswith("sk-"):
        print("  格式不正确（应以 sk- 开头），取消。")
        return keys

    # 快速选择模型标签
    models = load_models()
    print("  对应模型:")
    for i, m in enumerate(models, 1):
        print(f"    [{i}] {m['label']}")
    print(f"    [0] 自己输入备注")
    c = input("  选择: ").strip()
    try:
        label = models[int(c) - 1]["label"] if c != "0" else input("  备注: ").strip()
    except (ValueError, IndexError):
        label = input("  备注: ").strip()

    if not label:
        label = key[:10] + "****" + key[-4:]

    # 去重
    if any(k["key"] == key for k in keys):
        print("  该密钥已存在。")
    else:
        keys.append({"key": key, "label": label})
        save_keys(keys)
        print(f"  已添加: {label} ({key[:10]}****)")
    return keys


def remove_key_menu(keys):
    """删除密钥"""
    if not keys:
        print("  没有密钥可删。")
        return keys
    print("\n  [删除密钥]")
    for i, k in enumerate(keys, 1):
        print(f"    [{i}] {k['label']} — {k['key'][:10]}****")
    choice = input("  删除哪个? [取消=回车]: ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(keys):
            removed = keys.pop(idx)
            save_keys(keys)
            print(f"  已删除: {removed['label']}")
    except (ValueError, IndexError):
        pass
    return keys


def setup_menu():
    """启动时的配置界面：管理模型 + 密钥 + 选择当前使用哪个"""
    keys = load_keys()
    models = load_models()

    chosen_model_indices = {0}  # 选中的模型索引
    chosen_key_indices = None   # None = 全部兼容

    def compatible_keys(model_label):
        keywords = model_label.lower().split()
        vendor_words = [w for w in keywords if w in ("deepseek", "千问", "qwen")]
        if not vendor_words:
            return list(range(len(keys)))
        return [i for i, k in enumerate(keys) if any(v in k["label"].lower() for v in vendor_words)]

    def all_compatible():
        """所有选中模型兼容的密钥索引并集"""
        result = set()
        for idx in chosen_model_indices:
            if idx < len(models):
                result.update(compatible_keys(models[idx]["label"]))
        return result

    while True:
        print("\n")
        print("  ╔══════════════════════════════════════════════╗")
        print("  ║   PC-Surveyor — 配置                          ║")
        print("  ╚══════════════════════════════════════════════╝")
        print()

        # 当前模型
        if len(chosen_model_indices) == 1:
            model_label = models[list(chosen_model_indices)[0]]["label"]
        else:
            model_label = f"已选 {len(chosen_model_indices)} 个模型"
        filtered = all_compatible()

        print(f"  [模型] 当前: {model_label}")
        print(f"    [1] 切换模型    [2] 添加模型    [3] 删除模型")
        print()

        # 密钥状态：按模型分组显示
        if keys:
            key_by_model = {}
            for m in models:
                comp = compatible_keys(m["label"])
                if comp:
                    key_by_model[m["label"]] = len(comp)
            if key_by_model:
                parts = [f"{label}: {n}个" for label, n in key_by_model.items()]
                key_label = " | ".join(parts)
            else:
                key_label = "无兼容密钥"
        else:
            key_label = "未配置"
        print(f"  [密钥] 当前: {key_label}")
        print(f"    [4] 切换密钥    [5] 添加密钥    [6] 删除密钥")
        print(f"    [7] 查看运行历史")
        print(f"    [8] 清理输出文件")
        print()

        print(f"  [Enter] 进入主菜单    [Q] 退出")
        print(f"  {'─' * 48}")

        choice = input_esc("  选择: ")
        if choice is None:
            return None
        choice = choice.strip().upper()

        if choice == "":
            if not filtered:
                print(f"\n  [注意] 当前模型没有兼容的密钥！")
                print(f"  请添加密钥（选[5]）或切换模型（选[1]）。")
                input("  按回车继续...")
                continue

            # 构建返回：每个模型 → 它的兼容密钥
            configs = []
            for idx in sorted(chosen_model_indices):
                m = models[idx]
                comp = compatible_keys(m["label"])
                comp_keys = [keys[i] for i in comp if i < len(keys)] if comp else [keys[0]] if keys else []
                if comp_keys:
                    configs.append({"model_id": m["id"], "keys": comp_keys, "base_url": m["url"], "label": m["label"]})

            if not configs:
                print(f"\n  [注意] 没有可用的模型+密钥组合！")
                input("  按回车继续...")
                continue

            os.environ["DEEPSEEK_API_KEY"] = configs[0]["keys"][0]["key"]
            os.environ["DEEPSEEK_BASE_URL"] = configs[0]["base_url"]
            labels = ", ".join(c["label"] for c in configs)
            n_keys = sum(len(c["keys"]) for c in configs)
            print(f"\n  [配置] {labels} | {n_keys} 个密钥")
            return configs

        elif choice == "Q":
            return None

        elif choice == "1":
            print("\n  [切换模型] 可多选，空格分隔  A=全选  ESC=返回")
            for i, m in enumerate(models, 1):
                mark = " ←" if i - 1 in chosen_model_indices else ""
                print(f"    [{i}] {m['label']}{mark}")
            print(f"    [A] 全选")
            c = input_esc("  选择: ")
            if c is None:  # ESC
                pass
            elif c.strip().upper() == "A":
                chosen_model_indices = set(range(len(models)))
                chosen_key_indices = None
            elif c.strip():
                try:
                    idxs = set(int(x) - 1 for x in c.replace(",", " ").split() if 0 <= int(x) - 1 < len(models))
                    if idxs:
                        chosen_model_indices = idxs
                        chosen_key_indices = None
                except ValueError:
                    pass

        elif choice == "2":
            models = add_model_menu(models)

        elif choice == "3":
            models = remove_model_menu(models)
            chosen_model_indices = {i for i in chosen_model_indices if i < len(models)}
            if not chosen_model_indices:
                chosen_model_indices = {0}

        elif choice == "4":
            if not keys:
                print("  没有密钥，请先添加！")
                continue
            print("\n  [切换密钥] 可多选，空格分隔  A=全选(兼容)  ESC=返回")
            for i, k in enumerate(keys, 1):
                compat = "OK" if i - 1 in filtered else "FAIL"
                mark = " ←" if (chosen_key_indices is None and i - 1 in filtered) or (chosen_key_indices is not None and i - 1 in chosen_key_indices) else ""
                print(f"    [{i}] [{compat}] {k['label']}{mark}")
            print(f"    [A] 全选兼容密钥")
            c = input_esc("  选择: ")
            if c is None:
                pass
            elif c.strip().upper() == "A":
                chosen_key_indices = set(filtered) if filtered else None
            elif c.strip():
                try:
                    idxs = set(int(x) - 1 for x in c.replace(",", " ").split() if 0 <= int(x) - 1 < len(keys))
                    if idxs:
                        chosen_key_indices = idxs
                except ValueError:
                    pass

        elif choice == "5":
            keys = add_key_menu(keys)

        elif choice == "6":
            keys = remove_key_menu(keys)
            if chosen_key_indices is not None:
                chosen_key_indices = {i for i in chosen_key_indices if i < len(keys)}
            if not keys:
                chosen_key_indices = None

        elif choice == "7":
            _show_history()

        elif choice == "8":
            _clean_output()


def _show_history():
    """显示运行历史，可选择重跑"""
    log_file = PROJECT_ROOT / "_history.log"
    while True:
        print("\n  [运行历史]")
        print(f"  {'─' * 70}")
        if not log_file.exists():
            print("  暂无记录。")
            input("  按回车返回...")
            return
        lines = log_file.read_text(encoding="utf-8").strip().split("\n")
        recent = lines[-20:]
        for i, line in enumerate(recent, 1):
            # [ts] STATUS | scenario | file | label | model_id | base_url | elapsed | output
            color = GREEN if "| OK |" in line else RED
            parts = line.split("|")
            if len(parts) >= 7:
                ts = parts[0].strip("[] ")
                status = "OK" if "OK" in parts[1] else "FAIL"
                scenario = parts[1].replace("OK","").replace("FAIL","").strip()
                fname = Path(parts[2].strip()).name
                label = parts[3].strip()
                elapsed = parts[6].strip()
                out = parts[7].strip() if len(parts) > 7 else ""
                print(f"  [{i}] {color}{status}{RESET}  {ts}  {scenario}  {fname}  {label}  {elapsed}")
            else:
                print(f"  {line}")
        print(f"\n  共 {len(lines)} 条，显示最近 {len(recent)} 条。")
        print(f"  [数字] 重跑该任务    [D] 清空日志    [ESC] 返回")
        c = input_esc("  ")
        if c is None:
            return
        c = c.strip().upper()
        if c == "D":
            log_file.unlink()
            print("  日志已清空。")
            return
        try:
            idx = int(c) - 1
            if 0 <= idx < len(recent):
                parts = recent[idx].split("|")
                if len(parts) >= 7:
                    data_file = parts[2].strip()
                    scenario_id = parts[1].replace("OK","").replace("FAIL","").strip()
                    model_id = parts[4].strip()
                    base_url = parts[5].strip()
                    print(f"\n  重跑: {Path(data_file).name}  {scenario_id}  {parts[3].strip()}")
                    confirm = input_esc("  确认? [Y/N]: ")
                    if confirm and confirm.strip().upper() != 'N':
                        task = SCENARIOS.get(scenario_id[1], {}).get("task", scenario_id)
                        r = run_single_agent(data_file, task, scenario_id, model=model_id, base_url=base_url)
                        _log_run(data_file, scenario_id, parts[3].strip(), model_id, base_url,
                            r[1], r[2], str(r[4]), r[5] if len(r) > 5 else "")
        except (ValueError, IndexError):
            pass


def _clean_output():
    """清理 data/runs/ 下的输出文件，可选择删除"""
    import shutil
    out_dir = PROJECT_ROOT / "data" / "runs"
    if not out_dir.exists():
        print("  输出目录不存在。")
        input("  按回车返回...")
        return
    dirs = sorted([d for d in out_dir.iterdir() if d.is_dir()], key=lambda d: d.name, reverse=True)
    if not dirs:
        print("  没有可清理的输出。")
        input("  按回车返回...")
        return

    print(f"\n  [清理输出]  {out_dir}")
    print(f"  {'─' * 65}")
    for i, d in enumerate(dirs, 1):
        files = list(d.rglob("*"))
        total = sum(f.stat().st_size for f in files if f.is_file())
        las = [f.name for f in files if f.suffix in (".las", ".laz")]
        tif = [f.name for f in files if f.suffix == ".tif"]
        # 提取场景和文件名
        parts = d.name.split("_")
        tag = parts[0] if parts else "?"
        fnames = ", ".join((las + tif)[:3])
        if len(las) + len(tif) > 3:
            fnames += f" (+{len(las)+len(tif)-3}个)"
        print(f"  [{i}] {YELLOW}{d.name}{RESET}")
        print(f"      {total/1024/1024:.1f}MB  [{tag}]  {fnames}")

    total_all = sum(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) for d in dirs)
    print(f"  {'─' * 65}")
    print(f"  共 {len(dirs)} 个目录, {total_all/1024/1024:.1f} MB")
    print(f"  可多选（空格分隔）  [A] 全选  [ESC] 返回")

    c = input_esc("  选择要删除的: ")
    if c is None:
        return
    c = c.strip().upper()
    if c == "A":
        targets = dirs
    else:
        try:
            idxs = [int(x)-1 for x in c.replace(",", " ").split() if 0 <= int(x)-1 < len(dirs)]
            targets = [dirs[i] for i in idxs]
        except ValueError:
            print("  无效选择。")
            input("  按回车返回...")
            return

    if not targets:
        return

    target_size = sum(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) for d in targets)
    confirm = input_esc(f"  删除 {len(targets)} 个目录 ({target_size/1024/1024:.0f}MB)? [Y/N]: ")
    if confirm and confirm.strip().upper() != 'N':
        for d in targets:
            shutil.rmtree(str(d), ignore_errors=True)
        print(f"  已删除 {len(targets)} 个目录。")
    else:
        print("  取消。")
    input("  按回车返回...")


def interactive_menu():
    """主菜单"""
    while True:
        configs = setup_menu()
        if configs is None:
            return
        files = discover_las_files()
        _menu_loop(configs, files)


def _menu_loop(configs, files):
    while True:
        try:
            print("\n")
            print("  ╔══════════════════════════════════════════════╗")
            print("  ║   PC-Surveyor — 测绘点云 Agent 处理系统      ║")
            print("  ╚══════════════════════════════════════════════╝")

            selected = pick_files(files)
            if selected is None:
                return  # ESC → 回到配置中心
            if not selected:
                return

            scenario = pick_scenario()
            if scenario is None:
                continue
            if not scenario or not scenario.get("task"):
                return

            mode = pick_mode()
            if mode is None:
                continue

            missing = []
            if not selected:
                missing.append("数据文件")
            if not configs:
                missing.append("模型+密钥")
            if missing:
                print(f"\n  [注意] 未配置: {', '.join(missing)}，无法执行。")
                print(f"  请按 Enter 返回配置中心。")
                input()
                continue

            all_keys = [k for c in configs for k in c["keys"]]
            print(f"\n  {'═' * 55}")
            print(f"  文件: {len(selected)} 个")
            for f in selected:
                print(f"    — {Path(f).name}")
            print(f"  场景: {scenario['name']}")
            print(f"  模式: {'双Agent' if mode == 'dual' else '单Agent'}")
            print(f"  模型: {', '.join(c['label'] for c in configs)}")
            print(f"  密钥: {len(all_keys)} 个")
            if len(all_keys) > 1 and len(selected) > 1:
                print(f"  并行: 最多 {min(len(all_keys), len(selected))} 并发可开启")

            confirm = input_esc(f"\n  确认执行? [Y/N]: ")
            if confirm is None or confirm.strip().upper() == 'N':
                print("  取消。")
                continue

            batch_results = run_batch(selected, scenario, mode, configs)

            # 写入运行日志（每个文件记录实际使用的模型+密钥配置）
            for i, r in enumerate(batch_results):
                cfg = configs[i % len(configs)] if configs else {}
                _log_run(r[0], scenario['id'],
                    cfg.get('label', ''), cfg.get('model_id', ''), cfg.get('base_url', ''),
                    r[1], r[2], r[4], r[5] if len(r) > 5 else "")

            print(f"\n  [N] 重新选文件    [ESC] 回到配置    [Q] 退出")
            again = input_esc("  ")
            if again is None:
                return
            again = again.strip().upper()
            if again == 'N':
                continue
            if again == 'Q':
                print("  再见!")
                sys.exit(0)
            # 回车或其他 → 回到配置
            return

        except KeyboardInterrupt:
            print(f"\n  {YELLOW}中断{RESET}")
            continue


def main():
    parser = argparse.ArgumentParser(description="PC-Surveyor v3")
    parser.add_argument("--data", nargs="*", help="LAS文件路径（可多个）")
    parser.add_argument("--scenario", choices=["S1","S2","S3","S4","S5","S6"])
    parser.add_argument("--mode", choices=["single","dual"], default="single")
    parser.add_argument("--task", help="自定义任务描述")
    parser.add_argument("--parallel", type=int, default=1, help="并行数（默认1=串行）")
    args = parser.parse_args()

    if not args.data:
        interactive_menu()
        return

    # 命令行模式
    if args.task:
        scenario = {"id": "custom", "name": "自定义", "task": args.task}
    elif args.scenario:
        key = args.scenario[1]
        scenario = SCENARIOS.get(key)
        if not scenario:
            print(f"未知场景: {args.scenario}")
            return
    else:
        print("请指定 --scenario 或 --task")
        return

    keys = load_keys()
    if not keys:
        print("未找到 API Key")
        return

    # 命令行模式用第一个模型+所有密钥
    models = load_models()
    configs = [{"model_id": models[0]["id"], "keys": keys, "base_url": models[0]["url"], "label": models[0]["label"]}]
    run_batch(args.data, scenario, args.mode, configs)


if __name__ == "__main__":
    interactive_menu()
