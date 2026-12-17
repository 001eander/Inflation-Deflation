# I03 · 全量配对与事后诊断

[本轮报告](../README.md) · [训练记录](../records/README.md) · [复核脚本](../../check.py)

- [matched.csv](matched.csv) 共 36 行。两个任务、三个种子，每组包含已有的三个 Real NVP 对照和同一 M-flow 的三种分数。n 为测试图片数。0、2 至 9 列为与各负类单独比较的 AUROC。
- [exploratory.csv](exploratory.csv) 仅保存六个模型的事后评分。取负对数体积项作为单独分数，不重复训练，不计入主比较。
- [summary.csv](summary.csv) 每个任务七行。macro_sd 为三个种子的样本标准差。delta 为同任务、同种子分数对应的宏平均 AUROC 减去 nvp_var0.1 的宏平均 AUROC。

| 代码 | 评分 |
|---|---|
| nvp_var0、nvp_var0.1、nvp_var100 | Real NVP 像素对数密度，分别对应无噪声、高斯方差 0.1 和 100 |
| neg_mse | 负重构均方误差 |
| latent | 潜变量对数密度 |
| manifold | 潜变量对数密度加上负对数体积修正项 |
| neg_log_volume | 仅负对数体积修正项，事后探索 |

CIFAR-10 的负类编号依次对应飞机、鸟、猫、鹿、狗、青蛙、马、船、卡车。SVHN 编号直接对应数字。
