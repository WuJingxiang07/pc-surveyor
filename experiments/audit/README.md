# PC-Surveyor 确定性审计工具

> 这些脚本全部不调用 LLM；用于复现/审计论文中的参数选择与单位敏感性问题。
> 运行环境：`python`（pdal 3.5.3 / laspy 2.7.0）。

| 脚本 | 作用 | 关键结果 |
|:---|:---|:---|
| `_unit_scan_25.py` | 25 数据集单位扫描（元数据） | 20 USGS：5 ftUS + 15 metre；Alameda/Chicago/Kansas/Colorado/synthetic_urban：无声明 CRS |
| `../_b0_phys.py` | AK1/Cameron 的 B0 物理一致化（1 m/0.5 m vs 原生 ft） | AK1 0.9121→0.9340（+0.0219）；Cameron 0.9245→0.9871（+0.0626） |
| `../_b0_phys_ak2_fl.py` | AK2/FL 的 B0 物理一致化 | AK2 0.9621→0.9655（+0.0034）；FL 0.9994→0.9998（+0.0004） |
| `../_unit_counterfactual_fast.py` | AK1 的 KB 2×2（raw/norm 特征 × raw/norm 执行） | raw/raw 0.7147；raw/norm 0.7249；norm/raw 0.8622；norm/norm 0.8262 |
| `../_unit_counterfactual_cameron.py` | Cameron 的 KB 2×2 | raw/raw 0.8152；raw/norm 0.5321；norm/raw 0.9032；norm/norm 0.7844 |
| `../_check_table8_references.py` | 复现 Table 8 的 4 个参考值 | Kansas 0.9917@0.5/0.3/1；0.9806@1.0/0.5/2；Colorado 0.7638@0.5/0.5/1；0.2660@1.5/0.5/1 |
| `../_path_a_applicability.py` | 19 瓦片六项安全指标与特征关联（探索性） | 均值 −3.09、中位 −0.47、最差 −19.74 pp；z_std_raw ρ=−0.759/AUC 0.950；coverage ρ=−0.422/AUC 0.558；density ρ=−0.084 |
| `PREDICTIONS.md` | AK2/FL 与单位扫描的先写预测 | AK2/FL 预测命中 |

## 注意

- 2×2 的“米制 KB 推荐”（1.8/0.5/1）是按 KB 规则推算的；原始 KB 推荐（3.2/0.8/1、2.3/0.7/1）与 Agent 实际参数逐位一致。
- “norm 特征 → raw 数据”胜出是**偶然补偿**（1.8 ft ≈ 0.55 m），不能写成“保留原始单位执行”的原则。
- n=19、4 个正例，AUC/ρ 均为探索性，需 permutation/bootstrap 与空间块 CV 才能用于主张。
- 这些脚本是 Path B 的审计仪器；不要把一次性的分析结果直接写成新主张。
