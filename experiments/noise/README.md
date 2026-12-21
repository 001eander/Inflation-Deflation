# Inflation-Deflation 加噪拓展实验

[项目首页](../../README.zh.md) · [原论文](https://jmlr.org/papers/v24/21-0235.html) · [球面复现基线 PR #6](https://github.com/001eander/Inflation-Deflation/pull/6)

我们在同一个球面密度估计任务上，分别考察**什么时候加、在哪里加、沿什么方向加**。目前收录三份训练报告和一份几何实验报告，共 66 次正式训练、800 万次方向分歧检查和 25 张图。

## 期末报告参考

**完整实验报告**　[在线阅读 PDF](noise-experiments.pdf) · [离线版 HTML](noise-experiments.html)

报告涵盖时间实验、空间实验和五项方向实验，逐项说明设置、结果与发现，共 10 页、9 幅图、19 张表。HTML 已内嵌图表，点击文件页的 **Download raw file** 下载后即可用浏览器离线打开。

| 研究主线与创新点 | 适合在报告中讨论的问题 | 关键证据 |
| --- | --- | --- |
| [时间 · 改变强度的先后顺序](time/research-summary.md) | 递减优于打乱，为什么固定组的平均 KS 仍最低？ | 同一批方差的重排对照、切换时的总概率、四个时点的配对结果 |
| [空间 · 按疏密分配噪声](spatial/research-summary.md) | 稀疏处加厚后，整体 KS 降低，稀疏区本身受益了吗？ | 正向、反向与随机分配，密度还原检查和分区误差 |
| [方向 · 从五档对照到训练前筛查](direction/research-summary.md) | 总量相同时方向有多重要？垂线估偏时如何发现风险？ | 同总量对照、异常峰与邻域大小、留出参考库的筛查结果 |

每篇均附三张关键图、逐项数据出处、结论边界和报告小结。三个维度分别训练固定对照，百分比变化只与各自同批结果比较。

## 实验导航

| 维度 | 研究问题 | 进度 | 报告 | 记录和结果 |
| --- | --- | --- | --- | --- |
| [时间](time/) | 先加大噪声再逐步减小，能学得更准吗？ | 初步报告 · 9 次 | [固定、递减与打乱](time/01-noise-schedule/) | [训练记录](time/01-noise-schedule/records/) · [结果表](time/01-noise-schedule/results/) · [图表](time/01-noise-schedule/figures/) |
| [空间](spatial/) | 同样的平均方差，应该分给稀疏处还是密集处？ | 初步报告 · 12 次 | [按局部疏密分配强度](spatial/01-local-scale/) | [训练记录](spatial/01-local-scale/records/) · [结果表](spatial/01-local-scale/results/) · [图表](spatial/01-local-scale/figures/) |
| [方向](direction/) | 总量相同时，沿什么方向加噪？不知道垂线时怎么办？ | 初步报告 · 45 次 | [方向对照与局部 PCA](direction/01-noise-direction/) | [训练记录](direction/01-noise-direction/records/) · [结果表](direction/01-noise-direction/results/) · [图表](direction/01-noise-direction/figures/) |
| [方向 · 实验五](direction/02-normal-disagreement/) | 两次估出的垂线差得远，能提示哪里会出错吗？ | 几何检查 · 800 万次 | [局部 PCA 方向分歧](direction/02-normal-disagreement/) | [实验记录](direction/02-normal-disagreement/records/) · [结果表](direction/02-normal-disagreement/results/) · [图表](direction/02-normal-disagreement/figures/) |

### 时间维度

固定组的平均 KS 最低（**0.004976**）。递减组为 0.006548，打乱组为 0.014088。递减在三轮中都优于打乱，和固定组相比只赢了一轮。另一个指标 L1 上，递减组在三轮中都更低。

[![时间实验中点网格三联图](time/01-noise-schedule/figures/temporal_panel_midpoint.png)](time/01-noise-schedule/)

### 空间维度

稀疏处加厚的平均 KS 最低（**0.004478**），比同批固定组的 0.004661 低 3.9%，三个种子中赢了两次。稀疏区自身的相对 L1 却高了 8.9%，说明整体改善与局部改善可以不同步。

[![空间实验中点网格三联图](spatial/01-local-scale/figures/model_panel_midpoint.png)](spatial/01-local-scale/)

### 方向维度

固定总噪声量后，沿球面垂线加噪的平均 KS 为 **0.004661**，向各个方向等强度加噪为 0.021914。用 500 个参考点估计垂线时，第二轮取 20 个邻居出现了异常峰。取 12 个邻居后，这一轮的 KS 从 0.103653 降到 0.005251。

[![方向实验中点网格三联图](direction/01-noise-direction/figures/direction_panel_midpoint.png)](direction/01-noise-direction/)

### 方向维度 · 实验五

把 8 个邻居和 20 个邻居估出的垂线作比较，夹角超过 20° 就标记。在 600 万次留出测试中，分歧法找到了 **99.20%** 的严重错误，标记数量相同时，距离法找到 96.10%。标记后改用 8 个邻居，平均角误差仍高于始终用 8 个邻居。这里衡量的是垂线估计误差，未训练新模型。[查看 500 点组与四档对照](direction/02-normal-disagreement/)

[![实验五的方向分歧与等量距离筛查](direction/02-normal-disagreement/figures/detection.png)](direction/02-normal-disagreement/)

## 如何比较

三份训练报告都用 sphere / correlated、BNAF、随机种子 3、4、5，每个模型更新 49,999 次，在 500 × 500 中点网格上评估末步模型。实验五另抽 800 份参考库，200 份选阈值，600 份测试，单独报告角度和错误次数。

**KS 和 L1 都越小越好。** KS 看各个区域里累计概率相差最多有多少，L1 把每一格概率的绝对误差加起来。例如，同一区域里一格多估 0.01、另一格少估 0.01，计算该区域总概率时两项抵消，计算 L1 时仍合计为 0.02。

**按各份报告指定的对照比较。** 三个维度的训练环境和学习率安排有差异，方向实验内部还复用了部分对照。每个方案有 3 次重复，结果用于探索。复用的模型、重复评估点和训练日志都不增加独立样本数。

## 文件怎么找

每个维度都有独立目录，打开即可阅读报告。进入 `records/` 查训练设置和日志，进入 `results/` 查全精度结果与复核表，进入 `figures/` 查看或下载原图。另附[时间实验详表](time/01-noise-schedule/details.md)、[方向实验详表](direction/01-noise-direction/details.md)和[局部 PCA 几何检查](direction/01-noise-direction/diagnostics/)。

新增实验可使用[归档模板](templates/experiment.md)。本目录保留评估结果和复核脚本。拓展实验的训练工程、模型权重和原始压缩包单独留存。
