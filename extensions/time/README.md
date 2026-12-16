# 时间维度 · 什么时候加噪？

[返回实验首页](../README.md)

固定球面法向，只改变训练过程中噪声强度的安排。使用不同方差时，先比较终点相同的方案，再用打乱顺序的对照检查变化次序。

| 编号 | 日期 | 方案 | 正式模型 | 状态 |
| --- | --- | --- | ---: | --- |
| [T01](01-noise-schedule/) | 2026-12-16 | 固定、平滑递减、打乱前半程 | 9 | 初步报告 |

三轮平均下来，**全程固定的最终 KS 最低**（0.004976），平滑递减的最终 L1 最低（0.037437）。递减组在三轮中的最终 KS 都低于打乱组。[查看四个训练时点的结果](01-noise-schedule/results/curve.csv)

[读报告](01-noise-schedule/) · [详细分析](01-noise-schedule/details.md) · [查训练记录](01-noise-schedule/records/) · [查实验结果](01-noise-schedule/results/) · [下载图片](01-noise-schedule/figures/)
