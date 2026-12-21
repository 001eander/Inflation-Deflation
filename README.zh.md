# 低维流形上的密度估计：inflation-deflation 方法

[English](README.md)

*Christian Horvat and Jean-Pascal Pfister 2022*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2105.12152-B31B1B.svg)](https://arxiv.org/abs/2105.12152)

![示意图](inflation-deflation_logo.png)

> 本 README 译自官方英文 README；代码与实验设置以仓库中的实现为准。

我们提出一种名为 [inflation-deflation](https://arxiv.org/abs/2105.12152) 的方法，用于学习支撑在低维流形上的密度。该方法利用标准 Normalizing Flow（NF）学习嵌入空间中任意密度的能力。具体步骤如下：

1. 给数据流形加噪声（inflation 步骤）；
2. 训练一个标准 NF（图中记为 F），学习膨胀后的分布；
3. 对学到的密度做缩放，逼近真实密度 p(x)（deflation 步骤）；
4. 给出噪声类型与流形需要满足的条件，使上述逼近是精确的（主定理）。

关键点是：第 4 步要求噪声加在流形的法空间（normal space）中，因此必须事先知道流形。不过，当流形维数 d 远小于嵌入空间维数时，标准高斯噪声可以很好地近似法空间中的高斯噪声。

### 相关工作

inflation-deflation 方法与 [Manifold Flow](https://github.com/johannbrehmer/manifold-flow) 相关。Manifold Flow 由 Johann Brehmer 和 Kyle Cranmer 提出，同样使用 NF 学习支撑在低维流形上的密度。

### 实验

**课程项目** · [球面加噪拓展实验](experiments/noise/README.md)在 sphere / correlated 复现的基础上，比较加噪时机、局部强度和方向对密度估计的影响，收录 66 次训练的结果与图表。

我们在多种流形上验证了该方法的有效性：

| 流形 | 数据维数 | 流形维数 | `--dataset` 参数 | `--latent_distribution` 参数 |
| --- | --- | --- | --- | --- |
| Sphere | 3 | 2 | sphere | mixture, correlated |
| Torus | 3 | 2 | torus | mixture, correlated |
| Hyperboloid | 3 | 2 | hyperboloid | mixture, correlated, unimodal |
| Thin spiral | 2 | 1 | thin_spiral | exponential |
| Swiss Roll | 3 | 2 | swiss_roll | mixture, correlated |
| Hyperboloid-Sphere | 3 | 2 | spheroid | mixture, correlated |
| Stiefel, SO(2) | 4 | 1 | stiefel | mixture |

如果要把模型用于自己的数据，需要新建一个 simulator（参考 [datasets](datasets)），并把它加入 [datasets/__init__.py](datasets/__init__.py)。MNIST 实验使用 [Manifold Flow](https://github.com/johannbrehmer/manifold-flow) 的原始实现，必要的补充见 [MNIST](MNIST)。复现论文图所需的代码见 [plotting](plotting)。

**图像拓展实验** · [CIFAR-10 与 SVHN 单类异常检测](experiments/image-ood/README.md)汇总 96 次训练，比较加噪强度、目标类拟合与 M-flow 的检测表现。[阅读图文报告](experiments/image-ood/image-ood.pdf)

### 训练、评估与绘图

sphere 实验的配置见 [configs](configs)。在集群上训练的脚本见 [cluster](cluster)。其他流形的实验可以按相同方式调整。

### 致谢

感谢 Johann Brehmer 和 Kyle Cranmer 公开 [Manifold Flow](https://github.com/johannbrehmer/manifold-flow) 的实现。我们的代码部分基于他们的工作。标准 NF 主要使用 [Block Neural Autoregressive Flow](https://github.com/nicola-decao/BNAF)，其重实现见 [这里](https://github.com/kamenbliznashki/normalizing_flows)，并为主脚本提供了参考。感谢社区对开源文化的支持。
