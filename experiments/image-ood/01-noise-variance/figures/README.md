# I01 · 三张关键图

[研究小结](../../research-summary.md) · [实验报告](../README.md) · [数据表](../results/README.md)

| 图片 | 数据来源与读法 |
|---|---|
| [种子稳定性与弱噪声对照](stability.png) | 原始分析快照。左侧为汽车类宏平均，右侧为同种子弱噪声差值乘以 1,000 |
| [验证损失和异常排序](fit-vs-ranking.png) | conditions.csv 中逐种子差值乘以 1,000。左图负值更好，右图正值更好 |
| [分类别差值](class-deltas.png) | class_changes.csv 中的三种子差值均值。颜色越深，下降越多 |

第一张图由训练工程的 seed_stability.py 生成。后两张为归档时补充的诊断图，无新增训练。使用 Matplotlib 3.10.9 和中文字体，从仓库根目录执行 `python -B experiments/image-ood/01-noise-variance/figures/plot.py` 可重新生成后两张图。图中各点为单次训练结果，无置信带。
