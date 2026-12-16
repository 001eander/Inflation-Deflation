# S01 · 图表

[实验报告](../README.md) · [训练记录](../records/) · [结果表](../results/)

| 原图 | 读图说明 |
| --- | --- |
| [四组 KS](ks_vs_seed_midpoint.png) | 按种子比较 12 个模型 |
| [稀疏处加厚](model_panel_midpoint.png) | 目标密度、Sparse 的模型估计与正式 KS |
| [固定强度](model_panel_fixed_midpoint.png) | 同一种子的 Fixed 对照 |
| [密集处加厚](model_panel_dense2_midpoint.png) | 同一种子的 Dense 对照 |
| [随机分配](model_panel_mix2_midpoint.png) | 同一种子的 Random 对照 |
| [位置与噪声强度](spatial_panel_midpoint.png) | 两种空间分配规则的标准差 σ(x) 与正式 KS |
| [还原公式检查](deflation_check_midpoint.png) | 误用固定厚度和使用正确换算系数的差异，取自[解析检查](../records/precheck.csv) |

四幅模型三联图均用第一个正式种子 3 的末步模型举例。左、中两图在同一幅图内使用相同色标。KS 取自[全精度训练结果](../results/models.csv)。横轴 u₁ 为方位角 φ，纵轴 u₂ 为极角 θ。解析检查与正式模型评估分开。
