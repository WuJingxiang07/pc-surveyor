# Agent Configuration and Mode Requests

This document covers the **product-only** configuration tools used by
`chat.py`. They are not loaded by `launch_agent.py` or `experiments/`, so the
paper's 29-tool experimental setup is unchanged.

## Config file

`config/agent_config.json` (local, gitignored). A committed example is
`config/agent_config.example.json`.

| Field | Default | Allowed |
|:---|:---|:---|
| `default_model` | `deepseek-v4-flash` | any model ID in `_models.txt` |
| `default_base_url` | `https://api.deepseek.com/v1` | HTTP(S) URL or empty |
| `default_mode` | `single` | `single` / `dual` |
| `default_scenario` | `S3` | `S1`–`S6` / `chat` |
| `gate_mode` | `review` | `none` / `key` / `all` / `review` |
| `cross_run_memory` | `false` | boolean |
| `default_output_root` | `data/runs` | `data/runs` or a subdirectory |
| `ui_style` | `plain` | `plain` / `color` / `auto` |

`ui_style=plain` (default) avoids ANSI escape codes in consoles that show them
as `?[90m`. Use `color` only in a terminal that renders ANSI (e.g., Windows
Terminal), or `auto` for detection. The `--plain` / `--color` CLI flags override
the config for the current process.

**API keys are never stored here.** `_keys.txt` and environment variables remain
the only key sources.

## Tools (single-agent product mode only)

| Tool | Purpose |
|:---|:---|
| `get_agent_config` | read config + available models/modes/scenarios + KB version |
| `update_agent_config` | update persistent config; takes effect on the **next launch** |
| `get_available_modes` | list modes/scenarios/gate modes/models |
| `request_mode_change` | register a mode/scenario/gate change for the **next run** |

Example requests to the agent:

- “Read the current config.” → `get_agent_config`
- “Set the default gate mode to key.” → `update_agent_config({"gate_mode": "key"})`
- `gate_mode=review` pauses after every step; type a suggestion to steer the next step or a question to get a trace-grounded explanation.
- “For the next run, use dual mode and S3.” → `request_mode_change(mode="dual", scenario="S3")`

## Mode request workflow

1. The agent calls `request_mode_change(...)`; this writes
   `data/config/mode_request.json`. The current run is **not** changed.
2. After the run, the terminal prints the pending request.
3. The user types `/apply` to apply it to the next run, or `/discard` to ignore it.
4. `/apply` can change `mode`, `scenario`, and `gate_mode`; the next `/new` or
   task starts with those values.

`/apply` does **not** change the model or the config file; use
`update_agent_config` (and restart) for persistent model changes.

## CLI precedence

Explicit CLI flags override config for the current process:

```bash
python chat.py --model deepseek-v4-pro --mode single --gate key --scenario S3
```

If a flag is omitted, the config default is used.

## Tool-count note

The manuscript reports **29** tools (15 execution + 8 middleware + 6 memory).
`ALL_AGENT_TOOLS` contains **30** because `remove_isolated_patches` is an
internal auxiliary PDAL tool that is not counted in the paper. The four
config/mode tools above are product-only and are also not part of the 29.

If the code is released, keep this distinction explicit: the paper's 29-tool
table is the evaluated system; the product terminal has four additional tools.
