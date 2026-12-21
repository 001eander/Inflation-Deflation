# D05 · 实验五结果表

[实验报告](../README.md) · [实验记录](../records/README.md) · [图表](../figures/) · [详细报告](../details.md)

先在[汇总表](summary.csv)筛选 `split=test`、`method=angle`、`threshold=20`。看四档合计选 `size=0`，复查 500 个参考点的场景选 `size=500`。本批只检查方向误差，不含训练或 KS 结果。

| 文件 | 数据行 | 如何使用 |
| --- | ---: | --- |
| [summary.csv](summary.csv) | 140 | 按校准集、测试集分别列出四档参考点数量及合计。每档 14 种方案。 |
| [calibration.csv](calibration.csv) | 2,800 | 200 份参考库，200 万次查询，用于选择分歧阈值。 |
| [test.csv](test.csv) | 8,400 | 600 份新参考库，600 万次查询，用于评价筛查和切换效果。 |
| [banks.csv](banks.csv) | 11,200 | 合并上面两份逐库表。每行记录一份参考库和一种方案，含参考点与查询点的随机种子。 |
| [intervals.csv](intervals.csv) | 156 | 20° 和 30° 下的点估计与 95% 区间。按规模分层，整份参考库配对重抽 2,000 次。`usable` 为有效抽样次数。 |
| [bank_comparisons.csv](bank_comparisons.csv) | 88 | 同一份测试库中，分歧法相对各对照更好、持平、更差的库数。找到的严重错误越多越好，最终严重错误和平均角度误差越小越好。 |

## 如何区分筛查和切换

每份库的 14 种方案共用 10,000 个查询点。固定 k = 8、12、20 和自适应方法记作 `threshold=0`。其余为分歧法 `angle` 和等量距离法 `distance` 各五档，距离法的阈值列指对应的分歧角度。

- **筛查**　`base_severe` 是 k = 20 方向误差至少 45° 的次数。`flags` 次提醒中有 `tp` 次找到严重错误，另有 `fp` 次误报。`recall = tp / base_severe`，`precision = tp / flags`。汇总表用 0 到 1 的比例，区间表的 `_pct` 用百分数，`_pp` 用百分点。
- **切换**　两种筛查方法均在标记处改用 k = 8。最终严重错误数 `severe = base_severe − fixed + induced`，即扣掉纠正的，再加上新引入的。`mean_deg` 为平均角度误差，`p99_mean_deg` 为各库第 99 百分位数的平均值。
- **空白**　指标不适用或分母为零。例如 1,000 和 2,000 点组的测试集均未观察到 k = 20 的严重错误，因此召回率留空。
