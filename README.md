# PC-Surveyor

Code and experiment scripts for the manuscript *Data Contracts Before Knowledge: Reliability Boundaries of a Large Language Model Agent in Point Cloud Ground Filtering*.

> This repository accompanies the manuscript *Data Contracts Before Knowledge: Reliability Boundaries of a Large Language Model Agent in Point Cloud Ground Filtering* (submitted to *International Journal of Digital Earth*). The evaluated 29-tool path is `launch_agent.py`; `chat.py` is an interactive terminal built on the same agent.

PC-Surveyor is an LLM-agent system that automates multi-step 3D point cloud surveying pipelines. It accepts natural-language instructions and autonomously performs the complete workflow — data inspection, format conversion, CRS reprojection, CSF/PMF ground filtering with adaptive parameters, DEM/DSM generation, decimation, quality verification, and report generation — without human intervention, while leaving the underlying processing algorithms (PDAL CSF, etc.) untouched.

The agent does not replace surveying algorithms. It replaces the cognitive labor of a technician: switching among 3–5 software packages, deciding parameters, judging results, and recovering from failures.

## Architecture

PC-Surveyor adopts a four-layer architecture:

- **Execution Layer** — 15 surveying tools (las_info, las_convert, transform_crs, ground_filter_pdal, generate_dem, decimate_voxel, cross_validate_ground_filter, validate_output, ...) built on laspy, PDAL, pyproj, rasterio, scipy, and numpy.
- **Middleware Layer** — 8 tools for preprocessing (noise/outlier removal, point-spacing estimation), reference-free quality gating (evaluate_ground_filter, check_dem_quality, generate_quality_report), and a multi-scale terrain fingerprint for parameter recommendation (analyze_terrain_advanced, recommend_pipeline_params).
- **Decision Layer** — LLM agent core (LangChain + Function Calling), supporting both single-agent and Planner–Worker dual-agent modes.
- **Memory Layer** — 6 tools for within-session Experience Memory (record_failure, check_previous_failures) and cross-session learning (learn_from_failures, recommend_pipeline_params_with_feedback).

The agent forms a closed loop: explore → plan → execute → verify → report → learn.

## Quick Start

```bash
# 0. Diagnose first if anything fails (no API key content is printed)
python doctor.py

# 1. Install dependencies (Python 3.9)
pip install -r requirements.txt

# 2. Set API keys (never hardcode them)
# DeepSeek (default backend)
export DEEPSEEK_API_KEY="sk-..."
# Optional: Alibaba Qwen (DashScope)
export DASHSCOPE_API_KEY="sk-..."

# 3. Launch the interactive terminal (recommended for daily use)
python chat.py --data path/to/your.las --scenario S3 --mode single

# 4. Frozen experimental entry point (unchanged defaults)
python launch_agent.py --data path/to/your.las --scenario S3 --mode single
python launch_agent.py --interactive
```

On Windows, double-click **`chat.bat`** (ASCII name) to launch `chat.py`; you
can also drag a `.las`/`.laz` file onto it. `启动对话.bat` is the Chinese-named
equivalent. Do **not** double-click `chat.py` itself — a console script closes
its window when it exits or errors.

## Interactive Terminal

`chat.py` adds a terminal view on top of the same agent, tools, prompt, and
`temperature=0` policy. It does **not** change the default experimental path in
`launch_agent.py`.

```bash
python chat.py --data data/raw/sample.las --scenario S6
python chat.py --data data/raw/sample.las --task "filter ground points and generate a DEM"
python chat.py --data data/raw/sample.las --scenario S3 --gate review
python chat.py --list-runs
python chat.py --inspect <run-id> --why 3
```

Interaction modes (default `review`, stored in `gate_mode`):

| Mode | Behavior |
|:---|:---|
| `none` | fully automatic |
| `key` | pause **before** ground filtering, DEM generation, and CRS transformation |
| `all` | pause **before** every tool |
| `review` | pause **after** every step so you can question or steer the next decision |

In `key`/`all`, press Enter to approve, type `key=value,...` to override
parameters, `skip` to skip the step, or `abort` to stop. In `review`, press
Enter to continue, type a suggestion/constraint for the next step (it is
injected as a user turn), type a question (with `?`) to get a trace-grounded
explanation, `/why N` for the ledger, or `abort` to stop. `/gate off` disables
the pause for fast runs.

Keyboard shortcuts (prompt_toolkit mode): **ESC / Ctrl+P** request a pause at
the next step boundary, **Ctrl+R** toggle review, **Ctrl+Q** quit. A tool or
model call already in flight cannot be interrupted; the pause happens after it
returns.

While a run is in progress, type a message and press Enter. The message is
injected as a user turn before the next model decision, so the model can see it
and adjust. You can also **drag a `.las`/`.laz` file into the terminal**; the
pasted path is recognized as the input file, and the next line can be `S1`–`S6`
or a natural-language task. Commands:

| Command | Purpose |
|:---|:---|
| `/steps` | list all steps |
| `/show N` | show full arguments and result of step N |
| `/why N` | deterministic explanation from the trace (no LLM call) |
| `/artifacts` | show which step produced which file (`/artifacts md5` adds checksums) |
| `/export` | rewrite `_trace/report.md` |
| `/abort` | stop after the current tool call |
| `/gate on\|off\|all\|review` | switch interaction mode (`on` = key tools) |
| `/ask <question>` | ask about the current run using the trace (separate explainer) |
| `/apply` / `/discard` | apply/ignore an agent-requested mode/scenario/gate change |
| `/load <path>` | load a `.las`/`.laz` file explicitly |
| `/new` | start another task in the same process |
| `/quit` | exit |

Each run writes a trace next to its outputs:

```
data/runs/<run-id>/
├── _trace/
│   ├── manifest.json      model, task, status, duration, token usage
│   ├── steps.jsonl        one line per step: role, tool, args, reasoning, result
│   ├── artifacts.json     which step produced which file
│   ├── llm_calls.jsonl    token usage per model call
│   ├── events.jsonl       user messages and interventions
│   └── report.md          human-readable run report
└── ...                    LAS/LAZ/TIF outputs
```

`--mode dual` traces the Planner → Worker → Review phases; mid-run chat is
currently supported only in single-agent mode.

## Product-only Config and Mode Tools

`chat.py` single-agent mode adds four tools on top of the paper's toolset:
`get_agent_config`, `update_agent_config`, `get_available_modes`, and
`request_mode_change`. They write a whitelisted local config
(`config/agent_config.json`, no API keys) and can request a mode/scenario/gate
change for the **next** run; the user confirms with `/apply`. `launch_agent.py`
and `experiments/` do not load these tools. See
[`docs/CONFIG.md`](docs/CONFIG.md) for fields, validation, and the mode-request
workflow.

> **Tool-count note:** the manuscript reports 29 tools (15 execution + 8
> middleware + 6 memory). The code's `ALL_AGENT_TOOLS` contains 30 because
> `remove_isolated_patches` is an internal auxiliary PDAL tool not counted in
> the paper. The four config/mode tools above are product-only and are also not
> part of the 29.

## Knowledge Base

`knowledge/` makes the CSF/DEM parameter knowledge explicit as versioned YAML
rules (`id` / `when` / `then` / `provenance` / `rationale`). The existing
`recommend_pipeline_params` tool now reads these rules with **bit-for-bit
parity** against the legacy hard-coded logic; run `python -m knowledge._parity_check`
after any change. `chat.py` writes each recommendation decision to
`_trace/kb_decisions.jsonl`, and `/why` shows the hit rule chain. See
[`knowledge/README.md`](knowledge/README.md).

### Scenarios

- S1: format conversion (LAS/LAZ)
- S2: coordinate transformation (CRS reprojection)
- S3: ground filtering with adaptive CSF parameters
- S4: DEM/DSM generation
- S5: point cloud decimation
- S6: full pipeline with autonomous error recovery

## Supported Models

Model IDs and endpoints can be set in a local `_models.txt` (not included; built-in defaults are used if absent):

- DeepSeek V4-Flash (balanced, recommended) — `deepseek-v4-flash`
- DeepSeek V4-Pro (flagship) — `deepseek-v4-pro`
- Qwen-Plus (balanced) — `qwen-plus` (DashScope)
- Qwen-Max (flagship) — `qwen-max` (DashScope)

## Key Experimental Findings

- Feasibility: 100% success across 6 scenarios × 10 datasets (24/24 runs, single- and dual-agent).
- Safety: mean ground-filtering F1 of 0.9388 on 19 USGS 3DEP tiles vs. the PDAL factory default 0.9697 (Δ = −0.031), within an acceptable engineering margin.
- Fixed-rule automation (B1) causes systematic reverse harm on complex terrain (5/20 tiles; worst case F1 0.979 → 0.732), which the agent narrows to a 5.0% degradation.
- Memory accumulation is the prerequisite for surpassing the industrial default on real data (+0.096 F1, paired t-test p = 0.026).
- Statistical perception blind spots under low point density (<1 pts/m²) motivate future integration of Geo-Foundation Models.

## Experiments & Data

- Experiment archives: `experiments/results/` (12 JSON files covering S1–S6, ablation, baselines, ISPRS benchmark, SRTM validation).
- Datasets: USGS 3DEP (public), ISPRS WG III/3 benchmark (public), synthetic data (generated).

## Troubleshooting

Run the standalone doctor first:

```bash
python doctor.py
```

On Windows, double-click **`doctor.bat`** (ASCII name, safest) instead of
`doctor.py`: it runs the doctor, writes `doctor_report.txt`, and pauses so the
window does not close. `诊断.bat` is the Chinese-named equivalent.

It checks Python, dependencies, required files, API-key presence (without
printing the key), config validity, KB parity, DEM quality rules, the frozen
`launch_agent.py` import, and `chat.py --help`. A FAIL line includes the
traceback tail; fix dependencies with `python -m pip install -r requirements.txt`.

If only the interactive UI fails, `chat.py` falls back to plain `input()` when
`prompt_toolkit` is unavailable. If the KB/PyYAML is unavailable, the
recommender falls back to the legacy hard-coded CSF/DEM logic (same outputs).

The default `ui_style` is `plain`: it never emits ANSI codes, so a console that
would show `?[90m` gets clean `[step N]` / `OK` / `FAIL` / `SKIP` output. To use
colors in a terminal that supports ANSI (e.g., Windows Terminal), run
`python chat.py --color` or `chat.bat --color`, or set `ui_style` to `color`
(or `auto` for detection).

## Data and reproduction

- **Public data**: USGS 3DEP (National Map Downloader) and the ISPRS WG III/3 benchmark; links are given in the manuscript's data availability statement and in `data/README.md`.
- **Synthetic data**: `python data/generate_test_data.py` and `python data/generate_multi_terrain.py`.
- **Archived results**: analysis scripts expect archived JSONs in `experiments/archive/` (a few key files are included).
- Run experiment scripts from the repository root; all data paths are relative to it.
- **PDAL**: install via conda (`conda install -c conda-forge pdal python-pdal`) and ensure `pdal` is on `PATH`, or configure `tools/pdal_config.py`.
- **API keys**: copy `.env.example` to `.env` (or export `DEEPSEEK_API_KEY`); never commit real keys.

## Citation

If you use PC-Surveyor in your research, please cite:

> Wu, J., and X. Tang. 2026. "Data Contracts Before Knowledge: Reliability Boundaries of a Large Language Model Agent in Point Cloud Ground Filtering." Manuscript submitted to *Engineering Applications of Artificial Intelligence*.

## License

MIT License. See [LICENSE](LICENSE).
