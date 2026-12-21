# I03 · 图表

[本轮报告](../README.md) · [绘图代码](plot.py)

| 图表 | 数据与读法 |
|---|---|
| [整体排序](comparison.png) | [summary.csv](../results/summary.csv) 中的均值与三种子范围，虚线为 0.5 |
| [逐类差值](by-class.png) | [matched.csv](../results/matched.csv) 中 manifold 减 nvp_var0.1 的 AUROC，圆点为逐种子差值 |
| [几何修正](geometry.png) | [summary.csv](../results/summary.csv) 中 latent 与 manifold 按种子配对，橙色为事后单列的体积项 |

从仓库根目录运行 `python -B experiments/image-ood/03-mflow/figures/plot.py`，需要 Matplotlib 和中文字体。
