# I02 · 加密网格结果

[本轮报告](../README.md) · [本轮记录](../records/README.md) · [复核脚本](../../check.py)

| 文件 | 行数 | 内容 |
|---|---:|---|
| [runs.csv](runs.csv) | 90 | I01 的 27 个模型和新增的 63 个模型 |
| [conditions.csv](conditions.csv) | 30 | 每个任务 13 个高斯档位、无噪声及一个均匀噪声对照 |
| [classes.csv](classes.csv) | 810 | 每模型九个负类的 AUROC |
| [class_changes.csv](class_changes.csv) | 270 | 同种子配对后按负类汇总 |
| [paired.csv](paired.csv) | 52 | 方差减 reference_variance 的配对差、标准误及近似区间 |

前四表字段沿用 [I01](../../01-noise-variance/results/README.md)。最后一表对每个任务列出 13 个高斯档位对无噪声、12 个相邻正方差比较及一个均匀噪声对无噪声。区间仅反映固定模型下的测试样本波动，不含训练和超参数搜索的不确定性。
