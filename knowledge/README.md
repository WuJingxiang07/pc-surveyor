# PC-Surveyor Knowledge Base v0.1

This package makes the parameter knowledge that was hard-coded in
`middleware/advisor.py` explicit: **condition → action + provenance + rationale**.
It is not a full KG/ontology; it is a small, readable, versioned rule base.

## Files

| File | Purpose |
|:---|:---|
| `csf_rules.yaml` | CSF terrain base values + density/roughness/relief corrections |
| `dem_rules.yaml` | DEM resolution and range rules |
| `tools.yaml` | Tool registry (documentation) |
| `quality_rules.yaml` | DEM quality-gate thresholds, used by `check_dem_quality` |
| `base.py` | `KnowledgeBase`: load, match, apply, explain, decision log |
| `_parity_check.py` | Bit-for-bit comparison against the pre-refactor logic |
| `_quality_check.py` | Synthetic GeoTIFF checks for the DEM quality thresholds |

## Rule format

```yaml
- id: CSF-CORR-DENSITY-LOW
  when: {density_gte: 0.5, density_lt: 1.0}
  then:
    multiply: {cloth_resolution: 1.3, class_threshold: 1.1}
  provenance: {source: "PDAL CSF calibration; ISPRS rural low-density cases"}
  rationale: "稀疏点云：适度增大布料网格与阈值"
  rationale_en: "Sparse point cloud (0.5–1 pts/m²): moderately coarser cloth and larger threshold."
```

- `when` supports `terrain_type` / `terrain_type_in` / `*_lt` / `*_lte` / `*_gt` / `*_gte`.
- `then` supports `multiply` / `decrement` / `floor` / `set`, applied in that order.
- Every rule must have `id`, `provenance`, and `rationale`; add `rationale_en` and
  `terrain_name_en` for paper/report use. Bump the version when rules change.

**Language convention:** runtime values (`terrain_type`, parameter names, tool
outputs) stay in Chinese to preserve the existing pipeline and LLM behavior.
English fields (`rationale_en`, `terrain_name_en`, `description_en`,
`dem_type_en`) are for the manuscript, reports, and international readers.

## Hard constraint

`KnowledgeBase.recommend_csf(...)["params"]` and `recommend_dem(...)["params"]`
must be **bit-for-bit identical** to the pre-refactor
`_csf_recommendation` / `_dem_recommendation`. Run this after any rule change:

```bash
python -m knowledge._parity_check
python -m knowledge._quality_check
```

A snapshot of real-data recommendation outputs is kept in
`_fixtures/real_recommend_baseline.json` for manual regression when the source
LAS files are present. `_fixtures/dem_quality_baseline.json` holds real DEM
quality outputs.

## Decision log

If `PCS_KB_LOG=<path>` is set, every recommendation appends one JSONL line:

```json
{"kind":"csf","inputs":{...},"params":{...},"rule_ids":[...],"provenance":[...],"kb_version":"0.1.0"}
```

`chat.py` sets this to `<run>/_trace/kb_decisions.jsonl`, so `/why` can show the
rule chain. When unset, logging is silent and tool outputs are unchanged.

## Versions

- **0.1.0**: CSF/DEM rules made explicit; DEM quality-gate thresholds integrated
  into `check_dem_quality`; outputs identical to the legacy code.
- Next: tool-selection rules, failure modes, formal KG.

---

## 中文说明

- 运行时值（`terrain_type`、参数名、工具返回）保持中文，避免改变现有流程和模型行为。
- `rationale_en` / `terrain_name_en` / `description_en` / `dem_type_en` 供论文、报告和英文读者使用。
- 改规则后必须跑 `python -m knowledge._parity_check`，输出必须与重构前逐位一致。
- `chat.py` 会把 `PCS_KB_LOG` 指向本次 run 的 `_trace/kb_decisions.jsonl`，`/why` 据此显示规则链。
