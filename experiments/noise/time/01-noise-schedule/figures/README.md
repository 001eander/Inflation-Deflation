# T01 · 图表

[实验报告](../README.md) · [训练记录](../records/) · [结果表](../results/)

| 原图 | 读图说明 |
| --- | --- |
| [中点网格三联图](temporal_panel_midpoint.png) | 目标角度密度、递减组三个最终模型的平均密度、三组 KS |
| [三种方案的密度对照](density_comparison_midpoint.png) | 从左至右为固定、递减、打乱，各自按三个种子逐点平均 |
| [KS 全部评估点](time_ks.png) | 第 25,000 步起的 4 个评估点 |
| [KS 后三个评估点](ks_vs_step_late_midpoint.png) | 放大观察切换到小噪声后的组间差异 |
| [固定与递减配对图](paired_metrics.png) | 每条横线连接同一种子下的两个模型 |
| [目标密度](target_latent_density_midpoint.png) | sphere / correlated 的真实角度密度 |
| [递减组最终密度](annealed_nid_density_midpoint.png) | 后半程噪声方差为 0.001 |

图幅和配色参照 [PR #6](https://github.com/001eander/Inflation-Deflation/pull/6)。KS 曲线阴影取均值上下各一个总体标准差（ddof=0），描述三个种子间的离散程度。密度图沿用各自色阶，跨图比较时以数值表为准。
