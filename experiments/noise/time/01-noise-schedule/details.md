# 时间实验 · 数据与复核明细

[实验报告](README.md) · [训练记录](records/README.md) · [结果表](results/README.md)

- 生成日期　2026-12-16
- 上游版本　[`f2158f86f798`](https://github.com/001eander/Inflation-Deflation/blob/f2158f86f798e49c88808a0043b069169e266661/scripts/analyze_results.py)（PR #6）
- 训练环境　Python 3.10.16，NumPy 1.23.5，PyTorch 2.7.0+cu128，NVIDIA GeForce RTX 4090
- 训练批次　`2d7eb814954c390d`

## 结论摘要

- 以最后一次参数更新的平均 KS 排序，Fixed（0.0049762） < Annealed（0.0065483） < Shuffled（0.0140883）。
- Annealed 相对 Fixed 的 KS 平均差为 +0.0015721，3 个 seed 中有 1 个更低。相对 Shuffled 的平均差为 -0.0075400，3 个 seed 中有 3 个更低。
- 辅助指标 L1 的平均值以 Annealed 最小，为 0.0374371。

## 运行命令

以下命令记录了训练服务器上的调用方式。训练程序、环境与模型权重另存于本地，仓库提供已完成的实验记录与结果。

```bash
.platform/bin/python -B -u time/train_time.py formal
.platform/bin/python -B -u time/report_time.py time/runs/formal --out time/report --strict --check-weights
```

## 实验设计

沿用 PR #6 的球面模拟器和 BNAF。数据为 sphere / correlated，噪声方向为真实法向（NID）。每步抽取 200 个干净点，沿半径方向加独立的高斯扰动。σ² 表示方差，实际乘在标准高斯数上的系数为 σ。

| 方案 | 第 1–24,999 步 | 第 25,000–49,999 步 | 全程平均 σ² |
| --- | --- | ---: | ---: |
| A · Fixed | 固定 0.001 | 0.001 | 0.00100000 |
| B · Annealed | 0.01 平滑递减至接近 0.001 | 0.001 | 0.00234119 |
| C · Shuffled | 逐 seed 重排 B 前半程的方差 | 0.001 | 0.00234119 |

第 t 步取 x = min(2(t−1)/49998, 1)，令 s(x) = 1/(1+exp(−3x/0.7))。递减组的方差为 0.001 + 0.009 × [s(1)−s(x)]/[s(1)−s(0)]。打乱组用独立的随机种子 seed + 300000 重排前 24,999 项。

每个 seed 先训练 Fixed，使用 Adam 和 ReduceLROnPlateau，初始学习率 0.1，衰减因子 0.5，patience 为 2,000。另两组使用同一初始化和随机数序列，逐步重放固定组学习率。本次未为各方案分别搜索学习率。

## 实验图

![KS 随参数更新步数的变化](figures/time_ks.png)

蓝色圆点、红色方块、黑色三角分别代表 Fixed、Annealed、Shuffled。每点为 3 个模型的 KS 均值。按 PR #6 的绘图脚本，阴影取均值 ± 1 个总体标准差（ddof=0），用于表示种子间分散程度。

![目标密度、递减组平均密度与 KS](figures/temporal_panel_midpoint.png)

横轴 u₁ 为方位角 φ，纵轴 u₂ 为极角 θ。中图对递减组 3 份末步角度密度逐点取平均。右图先分别评估每个模型，再平均各自的 KS。

![三组最终角度密度](figures/density_comparison_midpoint.png)

从左至右为 Fixed、Annealed、Shuffled。沿用复现图的独立色阶，颜色可用于看各图内部的峰与带状结构。跨图比较误差请看下表。单图可查看[目标密度](figures/target_latent_density_midpoint.png)和[递减组密度](figures/annealed_nid_density_midpoint.png)。

## 结果树与 manifest 摘要

- 共 9 个正式 run，3 个 seed，每个 run 49,999 步。训练用时合计 107.02 分钟，未计入评估与环境准备。
- 9 份最终 checkpoint，36 条中点评估记录。四个评估时点来自同一训练过程，独立配对数为 3。
- [最终指标](results/models.csv) · [评估轨迹](results/curve.csv) · [配对差值](results/paired.csv) · [CPU 复算](results/cpu_check.csv)

## 中点口径（500×500）

本实验采用 PR #6 的中点网格。主指标为未经归一化的四方向 KS，取固定训练步数的末步模型。PR #6 的官方端点网格、最优 checkpoint 及 NID / IID / FOM 复现验收条件均未用于本次排名。

### 最终结果

| 方案 | 平均 KS ↓ | KS 样本标准差 | 平均 L1 ↓ | 密度积分与 1 的平均绝对差 ↓ |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 0.0049762 | 0.0030953 | 0.0512702 | 0.0028395 |
| Annealed | 0.0065483 | 0.0018888 | 0.0374371 | 0.0043472 |
| Shuffled | 0.0140883 | 0.0058485 | 0.0608506 | 0.0097138 |

表中报告样本标准差（ddof=1）。上述主指标和下面的配对差均按三个种子等权计算。

| Seed | Fixed KS | Annealed KS | Shuffled KS | Fixed L1 | Annealed L1 | Shuffled L1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.0025934 | 0.0064534 | 0.0079903 | 0.0465239 | 0.0336700 | 0.0562112 |
| 4 | 0.0038606 | 0.0084828 | 0.0196504 | 0.0476183 | 0.0432331 | 0.0608294 |
| 5 | 0.0084748 | 0.0047088 | 0.0146241 | 0.0596684 | 0.0354082 | 0.0655113 |

![固定与递减的同种子终点比较](figures/paired_metrics.png)

### 同 seed 配对差

先在同一 seed 内相减，再平均。负值表示左侧方案的 KS 更小。

| 比较 | seed 3 | seed 4 | seed 5 | 均值 |
| --- | ---: | ---: | ---: | ---: |
| Annealed − Fixed | 0.0038600 | 0.0046222 | -0.0037660 | 0.0015721 |
| Annealed − Shuffled | -0.0015369 | -0.0111676 | -0.0099154 | -0.0075400 |

## KS–step 数值

| 参数更新步数 | Fixed | Annealed | Shuffled | Shuffled 平均密度积分 |
| ---: | ---: | ---: | ---: | ---: |
| 25,000 | 0.0172281 | 0.0173166 | 0.3642222 | 0.6357778 |
| 30,000 | 0.0090698 | 0.0092314 | 0.0165499 | 1.0069954 |
| 40,000 | 0.0052993 | 0.0064949 | 0.0140070 | 1.0068869 |
| 49,999 | 0.0049762 | 0.0065483 | 0.0140883 | 1.0065633 |

![最后三个评估点的平均 KS](figures/ks_vs_step_late_midpoint.png)

## 失败与异常记录

- 第 25,000 步是切换后的第一次评估。Shuffled 的平均密度积分为 0.6357778，平均 KS 为 0.3642222。同一批模型到第 30,000 步的平均 KS 降至 0.0165499。保留该时点全部记录。
- 9 个最终模型的 CPU 与 GPU 评估均在 1×10⁻⁵ 的容差内。KS、积分、L1 的最大绝对差分别为 9.04e-07、1.48e-06、1.69e-07。

## 补充诊断（总概率归一化）

分别把模型角度密度和真实角度密度除以各自的积分，再计算四方向 KS。这项诊断在训练后补做。

| 评估方式 | Fixed | Annealed | Shuffled |
| --- | ---: | ---: | ---: |
| 原始 KS（GPU） | 0.0049762 | 0.0065483 | 0.0140883 |
| 归一化 KS（CPU） | 0.0037129 | 0.0038106 | 0.0080330 |

## 结论

平均 KS 最低的是 Fixed。递减相对固定的平均 KS 差为 +0.0015721，总概率归一化后为 +0.0000977。L1 则先在每个网格点取绝对误差再积分，与按区域累积误差的 KS 可以有不同排名。

递减与打乱使用相同的一组方差值。排列顺序还会改变相邻步波动和切换前的噪声强度。结论仅限该分布、学习率序列和三个配对种子。

## 复现方式

以下命令记录本地完整训练工程的分析流程。仓库中可直接查阅[独立复核记录](results/cpu_check.csv)和[分组结果](results/groups.csv)。

```bash
backup="time/backups/formal_a52325a3f3b6ba39"
test -f "$backup/checked/cpu_endpoints.csv" || python -B time/check_endpoints.py "$backup/time/runs/formal" --out "$backup/checked/cpu_endpoints.csv"
python -B time/export_densities.py "$backup"
python -B time/plot_time.py "$backup"
python -B time/write_time_report.py "$backup"
```

原始结果包 SHA-256　`a52325a3f3b6ba3960d54b889b2963411de3f6063dfa157419b4a014eca1c5ba`

[复现 PR](https://github.com/001eander/Inflation-Deflation/pull/6) · [绘图脚本](https://github.com/001eander/Inflation-Deflation/blob/f2158f86f798e49c88808a0043b069169e266661/scripts/analyze_results.py#L955-L1155) · [报告脚本](https://github.com/001eander/Inflation-Deflation/blob/f2158f86f798e49c88808a0043b069169e266661/scripts/write_report.py)
