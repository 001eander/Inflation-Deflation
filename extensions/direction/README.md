# 方向维度 · 沿什么方向加噪？

[返回实验首页](../README.md)

先沿已知的球面垂线加噪，逐档增加贴着球面移动的分量，再固定总噪声量重复比较。随后只用附近的参考点来估计垂线，检查参考点数量和邻居数如何影响结果。

| 编号 | 日期 | 方案 | 正式模型 | 状态 |
| --- | --- | --- | ---: | --- |
| [D01](01-noise-direction/) | 2026-12-15 至 16 日 | 五档方向、总量对照、局部 PCA、固定与自适应邻居数 | 45 | 初步报告 |
| [D05](02-normal-disagreement/) | 2026-12-16 | 方向分歧筛查、等量距离对照与邻居数切换 | 0 | 800 万次几何检查 |

## 实验一至四 · 方向与密度估计

固定总噪声量后，随着切向噪声增强，三轮的 KS 都逐档上升。用 500 个参考点估计垂线时，**固定 12 个邻居的平均原始 KS 最低**（0.003592），自适应选取邻居数的平均归一化 KS 最低（0.002199）。[查看四种邻居选择方法的逐轮结果](01-noise-direction/results/neighborhood.csv)

[读报告](01-noise-direction/) · [查训练记录](01-noise-direction/records/) · [查实验结果](01-noise-direction/results/) · [下载图片](01-noise-direction/figures/) · [看几何检查](01-noise-direction/diagnostics/)

## 实验五 · 能提前发现估偏的垂线吗？

承接实验三中 500 个参考点的异常，用两种邻域估出的垂线夹角筛查风险。在 500 点组的 150 万次测试中，方向分歧法标记了 13,635 个点，覆盖全部 1,841 次严重错误，同样数量的距离筛查漏了 177 次。改用 8 个邻居后，两者分别剩 12 次和 188 次严重错误。四档合计的平均角误差以固定 8 个邻居最低。本轮只考察几何误差，不比较 KS。

[读报告](02-normal-disagreement/) · [查实验记录](02-normal-disagreement/records/) · [查实验结果](02-normal-disagreement/results/) · [下载图片](02-normal-disagreement/figures/) · [核对阈值与配对差](02-normal-disagreement/details.md)
