# 真实图像 · 加噪、流形学习与异常检测

[项目首页](../../README.zh.md) · [三轮研究小结](research-summary.md) · [报告 PDF](image-ood.pdf) · [离线 HTML](image-ood.html) · [复核脚本](check.py)

只用汽车训练的模型，给汽车打分更高时，会不会也给青蛙打出更高的分数？我们在 CIFAR-10 汽车与 SVHN 数字 1 上，分别比较训练噪声、目标类拟合与检测排序。建议先读七页图文报告，离线 HTML 已内嵌六张主图，下载后点击图片可放大。

| 编号 | 日期 | 目标类 | 训练条件 | 新增训练次数 | 状态 |
|---|---|---|---|---:|---|
| [I01](01-noise-variance/README.md) | 2026-12-16 | CIFAR-10 汽车、SVHN 数字 1 | 无噪声、同方差高斯与均匀对照、汽车类高斯强度扫描 | 27 | 已复核 |
| [I02](02-gaussian-grid/README.md) | 2026-12-17 | CIFAR-10 汽车、SVHN 数字 1 | 补齐两组高斯方差 0.01 至 100 的 13 档网格 | 63 | 已复核 |
| [I03](03-mflow/README.md) | 2026-12-17 | CIFAR-10 汽车、SVHN 数字 1 | 64 维 M-flow 与 Real NVP 配对比较 | 6 | 全量已复核 |

**三轮共 96 次训练。** 前两轮发现，汽车类在方差 0.01 时的宏平均 AUROC 比无噪声高 0.000110，从 0.05 起三个种子均逐档下降。数字 1 在方差 100 时比无噪声高 0.010457。第三轮中，相对高斯方差 0.1 的 Real NVP，M-flow 的流形对数密度在汽车和数字 1 上分别提高 0.028132 和 0.117164，汽车类仍低于 0.5。

**独立复现验证**　按本目录协议重建训练工程，重跑关键对照组的 42 个 run（36 个 Real NVP + 6 个 M-flow），复现脚本见 `scripts/verify/image-ood/`，报告与结果表见 [repro/README.md](repro/README.md)。这 42 个验证模型不计入上方的 96 次正式训练。

[![完整测试集上六种预设评分的比较](03-mflow/figures/comparison.png)](03-mflow/README.md)

## 读图与查证

| 研究问题 | 研究记录 | 数据表 | 原图 |
|---|---|---|---|
| [弱噪声下的变化能否跨种子复现？](01-noise-variance/research-summary.md) | [I01 训练](01-noise-variance/records/README.md) | [配对结果](01-noise-variance/results/README.md) | [3 张](01-noise-variance/figures/README.md) |
| [哪些趋势在加密网格后仍然成立？](02-gaussian-grid/README.md) | [I02 训练](02-gaussian-grid/records/README.md) | [强度与区间](02-gaussian-grid/results/README.md) | [2 张](02-gaussian-grid/figures/README.md) |
| [几何修正在哪些类别上有帮助？](03-mflow/README.md) | [I03 训练](03-mflow/records/README.md) | [正式与探索](03-mflow/results/README.md) | [3 张](03-mflow/figures/README.md) |

**结论范围**　每个任务只取一个目标类、固定一个数据划分和三个种子。九个负类共享正类样本和模型。体积修正项单独打分属于事后探索。这里的 AUROC 衡量排序，不能直接替代[球面拓展实验](https://github.com/001eander/Inflation-Deflation/pull/7)的 KS、L1 或[原论文](https://www.jmlr.org/papers/volume24/21-0235/21-0235.pdf#page=20)的似然分布重叠面积。

## 复核方法

在仓库根目录运行以下命令，需 Python 3.10 及以上版本，仅依赖标准库。

```bash
python -B -X utf8 experiments/image-ood/check.py
```

脚本核对模型计数、对照复用、逐轮验证记录、逐类宏平均、配对差、跨种子标准差和计时。配对区间沿用归档的标准误。由逐图分数重新计算 AUROC 和标准误需要另存的原始结果包。训练工程、图像数据、逐图分数、模型权重及平台日志单独保管。
