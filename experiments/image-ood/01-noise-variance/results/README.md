# I01 · 结果表与复核

[实验报告](../README.md) · [训练记录](../records/README.md) · [配图](../figures/README.md)

五张表保留原始分析结果的精度。方差单位为原始 8 位像素单位的平方。宏平均对九个负类等权，合并 AUROC 按负类样本数加权。NLL 使用自然对数，按 3,072 个像素通道分量平均。

| 文件 | 行数 | 内容 |
|---|---:|---|
| [runs.csv](runs.csv) | 27 | 每模型指标与同种子基线差，seconds 为程序计时，rank_corr_vs_none 为测试分数的秩相关 |
| [classes.csv](classes.csv) | 243 | 每个模型分别对九个负类的 AUROC 和相对无噪声变化 |
| [conditions.csv](conditions.csv) | 9 | 条件均值、样本标准差、逐种子结果、配对差与改善次数 |
| [class_changes.csv](class_changes.csv) | 81 | 按负类和条件汇总配对差，s0、s1、s2 表示训练种子 |
| [gaussian_minus_uniform.csv](gaussian_minus_uniform.csv) | 4 | 方差 0.1 下，高斯减均匀的宏平均 AUROC 和验证 NLL |

从仓库根目录执行以下命令，只需 Python 3.10 及以上版本，无需网络或 GPU。

```bash
python -B -X utf8 experiments/image-ood/01-noise-variance/results/check.py
```

脚本核对清单、划分散列、逐轮验证最小值、九类宏平均、配对差及样本标准差，并逐条检查高斯方差 0.1 到 100 的汽车类曲线。合并 AUROC 使用逐模型表给出的数值做汇总。由原始分数重算排序及逐图相关系数需要另存的结果包。
