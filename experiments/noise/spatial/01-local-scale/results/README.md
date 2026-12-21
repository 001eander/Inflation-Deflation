# S01 · 实验结果

[实验报告](../README.md) · [训练记录](../records/) · [图表](../figures/)

| 文件 | 内容 |
| --- | --- |
| [groups.csv](groups.csv) | 4 种方法的均值与样本标准差 |
| [models.csv](models.csv) | 12 个正式模型的全精度指标、计时、平均噪声强度和输入校验值 |
| [paired.csv](paired.csv) | 四种策略在同一种子内两两比较，6 对 × 3 个种子，共 18 条差值 |
| [cpu_check.csv](cpu_check.csv) | 12 个最终模型逐一复核的 KS、密度积分与权重哈希 |

`fixed` 为固定，`sparse2` 为稀疏处加厚，`dense2` 为密集处加厚，`mix2` 为随机分配。配对表按 `left` 减 `right` 计算，KS 差值为负表示左侧组在该种子上更好。

`ks` 为四方向累计概率最大绝对差，`mass_error` 为密度积分与 1 的绝对差。`dense_rel_l1`、`mid_rel_l1`、`sparse_rel_l1` 为三个分区的逐点绝对误差积分除以对应区域的真实概率。后缀 `_sd` 代表样本标准差。
