# T01 · 实验结果

[实验报告](../README.md) · [训练记录](../records/) · [图表](../figures/)

| 文件 | 行数 | 内容 |
| --- | ---: | --- |
| [groups.csv](groups.csv) | 3 | 按逐模型全精度数据计算的均值和样本标准差 |
| [models.csv](models.csv) | 9 | 每个模型的最终评估，沿用原始 final.csv |
| [curve.csv](curve.csv) | 36 | 同一模型 4 个评估时点的原始记录 |
| [paired.csv](paired.csv) | 36 | 同一步数、同一种子的 B−A、B−C、C−A，沿用原始 pairs.csv |
| [cpu_check.csv](cpu_check.csv) | 9 | 逐模型权重哈希、GPU 与 CPU 结果、绝对偏差和归一化诊断 |

A = Fixed，B = Annealed，C = Shuffled。主指标为末步 `ks`，越低越好。`l1` 为逐点密度绝对误差的积分，`mass_error` 为密度积分与 1 的绝对差。后缀 `_sd` 代表样本标准差。配对差为左侧减右侧，负值表示左侧误差更低。

`diagnostic_ks_normalized` 是事后将各自总概率归一化得到的诊断，仅用于分析总量偏差。
