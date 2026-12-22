# 几何感知的 Inflation-Deflation 潜空间图像生成实验报告

本目录归档 issue #9（`feat/issue-9-image-generation` 分支）的实验结果、图表与可核对数据表。完整分析与自动报告可由统一 CLI 只读重建：

```bash
uv run --no-sync python -m image_generation report \
  --output-root outputs/diagnostics/image_generation \
  --analysis-root outputs/analysis/image_generation \
  --report-tag research_report --datasets all --force
```

- 实现分支：`feat/issue-9-image-generation`（最终代码提交 `dd45169`；ticket #11–#22 已全部关闭）
- 真实运行：
  - 诊断 + MNIST 试跑 + MNIST 几何：作业 453387
  - CIFAR-10 试跑：作业 453425（初版 453389 因默认记忆诊断过慢取消重投）
  - MNIST 全量 16/32/64 维 × 3 seeds 完整矩阵：作业 453408/453409/453410/453426/453427（351 个评估）
  - CIFAR-10 D=32 × 3 seeds 完整 A–F 对照：作业 453438/453439/453440（117 个评估）
  - 最终只读汇总/审计/报告：作业 453434、453436、453444
- 数据划分：train/val/test 互斥，`split_seed=1224`，官方训练集 90% train / 10% val，官方测试集保留；潜变量库只含训练集 ID。

## 1. 实验设置

- **冻结确定性 AE**：MNIST 1×28×28、CIFAR-10 3×32×32；同一数据集/编码维数/种子的对照组共享编解码器；训练集均值 $\mu$ 与全局标量 $s^2=\mathbb E_{\rm train}\|z-\mu\|^2/D$ 归一化。
- **RealNVP**：平滑激活（SiLU/GELU）仿射耦合；`g_theta(y)=∇_y log q_theta(y)` 含对数行列式项。
- **组别**：

| 组别 | Flow 训练分布 | 解码前处理 |
| --- | --- | --- |
| A | 干净编码 $z$ | 直接解码 |
| B | 各向同性膨胀 $z+\sigma_{\rm IID}\epsilon$ | 直接解码 |
| C | 复用 B | $y+\sigma_{\rm IID}^2 g_\theta(y)$（Tweedie 一步） |
| D | 法向膨胀 $z+\sigma_{\rm NID}P_N(z)\epsilon$ | 直接解码 |
| E | 复用 D | $y+\alpha\sigma_{\rm NID}^2 P_N(y) g_\theta(y)$ |
| F | 复用 B | $y+\alpha\sigma_{\rm IID}^2 P_N(y) g_\theta(y)$ |
| pca_B / pca_D | 复用 B / D 样本与邻域 | $m+UU^\top(y-m)$ |

- 法空间由训练集潜变量库的局部 PCA 估计；同能量对照 $\sigma_{\rm NID}^2=D\sigma_{\rm IID}^2/(D-d)$，另做同方差对照 $\sigma_{\rm NID}^2=\sigma_{\rm IID}^2$。`alpha∈{0,0.25,0.5,1}`，切换强度不重新训练。
- 评价：MNIST 使用固定数字分类器特征（`mnist_cnn_v1`，128 维）；CIFAR-10 使用固定 torch-fidelity Inception-v3 特征（2048 维）。指标为 Fréchet 距离（FID/特征分布距离）、Generation Precision、Recall/Coverage、重建特征分布距离。NLL 只在相同目标分布内比较，不跨目标分布排名。
- 回退：邻域过远、秩不足、方向不稳定或无正常空间时保留原样本并计入总数，按原因统计。

## 2. 假设检验结论（只读报告自动判定）

证据规则与逐项依据见 [results/hypotheses_summary.csv](results/hypotheses_summary.csv) 与 `outputs/analysis/image_generation/research_report/report.md`。

| 数据集 | 覆盖范围 | H1 适度膨胀改善质量 | H2 改善与相对余维数 | H3 同能量法向膨胀减切向扰动 | H4 法向 Score 保留多样性 |
| --- | --- | --- | --- | --- | --- |
| MNIST | 16/32/64 维 × 3 seeds，val，351 评估 | 不支持 | **支持**（探索趋势） | 不支持（合成支持、图像不支持） | 不支持 |
| CIFAR-10 | D=32 × 3 seeds，val，117 评估 | 不支持 | 证据不足（仅 1 个维数） | 不支持（同能量图像不支持；同方差图像支持） | 不支持 |

说明：H1 要求同一完整方差下训练膨胀和去噪均不损害质量且覆盖率不下降；MNIST 上 B/C 的 FID 改善伴随覆盖率下降或不同方差方向矛盾，CIFAR 上训练膨胀与总效果 FID 变差，因此判定“不支持”。H2 在 MNIST 上 A−C FID 改进随相对余维数单调增加（见下表），但仅 3 个编码维数，属于探索趋势，不能外推为完整函数关系。H4 的“相近生成精度下的覆盖率保持”在局部 PCA 基准对照中未成立。负结果均保留。

### H2 的 MNIST 相对余维数与改进

| 编码维数 D | d_est (TwoNN) | d_used (round) | 相对余维数 $(D-d)/D$ | 平均 A−C FID 改进（v=0.01,0.1 合并） | 重建 PSNR (val, seed0) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 9.29 | 9 | 0.4375 | 4.82 | 19.40 dB |
| 32 | 10.01 | 10 | 0.6875 | 49.04 | 20.53 dB |
| 64 | 10.10 | 10 | 0.84375 | 133.26 | 20.84 dB |

## 3. 合成流形诊断（解析几何对照）

几何诊断在 Sphere 与 Swiss Roll 上分别使用解析切空间/法向和局部 PCA 估计法向，对比同能量与同方差膨胀，并单独报告配对恢复误差和 Flow 自由生成偏差。

- 解析法向校验：单位长度误差 ~2.2e-16，切向正交误差 ~1.7e-16（sphere）/7.1e-15（swiss_roll）。
- 旧 Swiss Roll 法向偏差审计：$u=0.5$、5 个 $v$ 点上 `|old·e_t|` 为 **0.09405–0.27609**（与 spec 一致），旧函数还会原地清零输入的 y 列；新诊断使用解析参数化法向并保留原模拟器对照。
- 膨胀方向：同能量（$\sigma^2_{\rm IID}=0.01,\sigma^2_{\rm NID}=0.03$）与同方差（0.01/0.01）下，实测 IID 切向能量占比约 **0.66**，NID 约 **1e-31–1e-30**（切向能量≈0）；实测总扰动落在期望采样误差内。
- 配对恢复（sphere，同能量 NID）：解析法向恢复误差 ~4.5e-17；估计 PCA 法向恢复误差均值 0.054（切向偏移 0.0071）；IID 对照切向偏移显著（解析 0.132，估计 PCA 0.126）。Swiss Roll 上 IID 配对恢复误差估计 PCA 约 0.95，跨层邻域会显著增大恢复误差。
- Flow 自由生成样本单独评估（到流形距离/网格分布偏差），不与配对恢复混算。

### 合成流形诊断图

| Sphere 配对恢复 | Sphere 膨胀能量 |
| --- | --- |
| <img src="figures/synthetic/sphere_paired_recovery.png" width="420"> | <img src="figures/synthetic/sphere_inflation_energy.png" width="420"> |

| Sphere 法向夹角 vs 邻域尺度 | Sphere 自由生成偏差 |
| --- | --- |
| <img src="figures/synthetic/sphere_normal_angle_vs_k.png" width="420"> | <img src="figures/synthetic/sphere_free_generation.png" width="420"> |

| Swiss Roll 配对恢复 | Swiss Roll 膨胀能量 |
| --- | --- |
| <img src="figures/synthetic/swiss_roll_paired_recovery.png" width="420"> | <img src="figures/synthetic/swiss_roll_inflation_energy.png" width="420"> |

| Swiss Roll 法向夹角 vs 邻域尺度 | Swiss Roll 自由生成偏差 |
| --- | --- |
| <img src="figures/synthetic/swiss_roll_normal_angle_vs_k.png" width="420"> | <img src="figures/synthetic/swiss_roll_free_generation.png" width="420"> |

<img src="figures/generated/synthetic_tangent_perturbation.png" width="640">

## 4. MNIST 实验结果

### 4.1 试跑（D=32，seed 0，A–C）

- 作业 453387：方差 `0, 1e-4, 1e-3, 1e-2, 1e-1`；零方差复用 A；每个正方差训练一份 IID Flow；9 行评估无异常；产物汇总见 `outputs/analysis/image_generation/pilot_mnist_D32_seed0/summary.json`。
- 试跑验证集推荐：正方差 `[0.01, 0.1]`、样本量 4096（实测采样成本记录在报告）。
- 试跑配对图（同基础向量下 A/B/C 配对）：

<img src="figures/pilot/mnist_paired_sig2_0.01.png" width="520">

### 4.2 完整机制验证（16/32/64 维 × 3 seeds）

- 协议：dims `[16,32,64]`、seeds `[0,1,2]`、方差 `[0,0.01,0.1]`（来自试跑推荐）、alphas `[0,0.25,0.5,1]`、match modes `matched_energy, matched_variance`、n_samples=1024（运行时覆盖已记录），val 选参，test 保留；共 351 个评估全部 `ok`，summary 351 行、0 anomalies、0 not_evaluable、0 failed、0 missing、共享 ID 核验通过。
- 结果表：[metrics_table.csv](outputs/analysis/image_generation/mnist_full/metrics_table.csv) 的归档副本见 [results/mnist_paired_primary_aggregates.csv](results/mnist_paired_primary_aggregates.csv)、[results/mnist_fallback_summary.csv](results/mnist_fallback_summary.csv)。

**FID 均值（seed 平均，val；越低越好）**

| D | variance | A | B | C |
|---:|---:|---:|---:|---:|
| 16 | 0 | 363.22 | — | — |
| 16 | 0.01 | 363.22 | 363.44 | 357.83 |
| 16 | 0.1 | 363.22 | 388.69 | 358.96 |
| 32 | 0 | 488.43 | — | — |
| 32 | 0.01 | 488.43 | 451.90 | 447.06 |
| 32 | 0.1 | 488.43 | 463.10 | 431.72 |
| 64 | 0 | 683.71 | — | — |
| 64 | 0.01 | 683.71 | 591.58 | 591.12 |
| 64 | 0.1 | 683.71 | 511.70 | 509.77 |

> 上表中 D=32 方差 0 行仅 A 有效；FID 绝对水平与评测样本量、特征空间有关，不跨数据集比较。

**配对差值（left − right；FID 负值表示左侧更好；v=0.1，3 seeds 均值±标准差）**

| D | match | pair | alpha | ΔFID | ΔRecall |
|---:|---|---|---|---:|---:|
| 16 | iid | B−A | — | 25.47 ± 16.08 | 0.0153 |
| 16 | iid | C−A | — | −4.26 ± 19.75 | −0.0372 |
| 16 | iid | C−B | — | −29.73 ± 4.74 | −0.0525 |
| 16 | iid | F−B | 1.0 | −18.50 ± 5.13 | −0.0051 |
| 16 | iid | F−C | 1.0 | 11.23 ± 2.29 | 0.0474 |
| 16 | matched_energy | D−B | — | 23.12 ± 16.89 | −0.0250 |
| 16 | matched_energy | E−D | 1.0 | −3.46 ± 6.55 | −0.0494 |
| 16 | matched_energy | E−F | 1.0 | 38.16 ± 18.11 | −0.0693 |
| 16 | matched_variance | D−B | — | −8.04 ± 8.63 | −0.0113 |
| 16 | matched_variance | E−D | 1.0 | −17.82 ± 5.98 | −0.0343 |
| 16 | matched_variance | E−F | 1.0 | −7.35 ± 6.04 | −0.0405 |
| 32 | iid | B−A | — | −25.34 ± 27.05 | 0.0112 |
| 32 | iid | C−A | — | −56.71 ± 26.19 | −0.0049 |
| 32 | iid | C−B | — | −31.37 ± 1.41 | −0.0161 |
| 32 | iid | F−B | 1.0 | −21.96 ± 1.25 | 0.0041 |
| 32 | iid | F−C | 1.0 | 9.41 ± 2.33 | 0.0202 |
| 32 | matched_energy | D−B | — | 3.14 ± 9.68 | −0.0202 |
| 32 | matched_energy | E−D | 1.0 | −24.57 ± 3.20 | 0.0021 |
| 32 | matched_energy | E−F | 1.0 | 0.53 ± 12.14 | −0.0222 |
| 32 | matched_variance | D−B | — | −3.60 ± 4.87 | −0.0134 |
| 32 | matched_variance | E−D | 1.0 | −21.68 ± 1.90 | −0.0097 |
| 32 | matched_variance | E−F | 1.0 | −3.32 ± 4.66 | −0.0272 |
| 64 | iid | B−A | — | −172.01 ± 5.54 | 0.1534 |
| 64 | iid | C−A | — | −173.94 ± 15.85 | 0.1462 |
| 64 | iid | C−B | — | −1.93 ± 11.01 | −0.0072 |
| 64 | iid | F−B | 1.0 | −1.50 ± 8.13 | −0.0013 |
| 64 | iid | F−C | 1.0 | 0.43 ± 2.91 | 0.0059 |
| 64 | matched_energy | D−B | — | −13.52 ± 6.10 | 0.0177 |
| 64 | matched_energy | E−D | 1.0 | −2.03 ± 7.75 | −0.0063 |
| 64 | matched_energy | E−F | 1.0 | −14.05 ± 5.44 | 0.0127 |
| 64 | matched_variance | D−B | — | −7.22 ± 6.86 | 0.0003 |
| 64 | matched_variance | E−D | 1.0 | −1.50 ± 8.43 | −0.0055 |
| 64 | matched_variance | E−F | 1.0 | −7.23 ± 7.18 | −0.0038 |

完整 v=0.01、全 alpha 与全配对展开见 [results/mnist_paired_primary_aggregates.csv](results/mnist_paired_primary_aggregates.csv) 与自动报告 `tables/paired_aggregates.csv`。

### 4.3 MNIST 结果图

| val 配对 FID 汇总 | val 方差扫描 |
| --- | --- |
| <img src="figures/generated/mnist_val_paired_fid.png" width="420"> | <img src="figures/generated/mnist_val_variance_scan.png" width="420"> |

| val α 强度曲线 | val Precision–Recall / Coverage |
| --- | --- |
| <img src="figures/generated/mnist_val_alpha_curves.png" width="420"> | <img src="figures/generated/mnist_val_precision_recall.png" width="420"> |

<img src="figures/generated/mnist_full_paired_fid_differences.png" width="640">

**D=32, seed0 样本对照（variance 0.1）**

| A（普通 Flow）重构 | A 无条件生成 |
| --- | --- |
| <img src="figures/mnist/reconstruction_A_D32_seed0.png" width="420"> | <img src="figures/mnist/generated_A_D32_seed0.png" width="420"> |

| B（IID 直接解码） | C（Tweedie 一步去噪） |
| --- | --- |
| <img src="figures/mnist/generated_B_D32_seed0_sig2_0.1.png" width="420"> | <img src="figures/mnist/generated_C_D32_seed0_sig2_0.1.png" width="420"> |

| F（α=1 法向 Score 去噪） | D（NID 直接解码，同能量） |
| --- | --- |
| <img src="figures/mnist/generated_F_alpha1_D32_seed0_sig2_0.1.png" width="420"> | <img src="figures/mnist/generated_D_D32_seed0_sig2_0.145455.png" width="420"> |

| E（α=1 法向 Score，同能量） | IID 配对图 α=1 |
| --- | --- |
| <img src="figures/mnist/generated_E_alpha1_D32_seed0_sig2_0.145455.png" width="420"> | <img src="figures/mnist/paired_iid_alpha1_D32_seed0_sig2_0.1.png" width="420"> |

| IID 配对图 α=0.5 | NID 配对图 α=1（同能量） |
| --- | --- |
| <img src="figures/mnist/paired_iid_alpha0.5_D32_seed0_sig2_0.1.png" width="420"> | <img src="figures/mnist/paired_nid_alpha1_D32_seed0_sig2_0.1_matched_energy.png" width="420"> |

| NID 配对图 α=0 | 几何诊断示例（D=32） |
| --- | --- |
| <img src="figures/mnist/paired_nid_alpha0_D32_seed0_sig2_0.1_matched_energy.png" width="420"> | <img src="figures/mnist/geometry_examples_D32.png" width="420"> |

| 生成到训练近邻距离分布 | F/C 配对记忆案例 |
| --- | --- |
| <img src="figures/mnist/memory_distances_A_seed0.png" width="420"> | <img src="figures/mnist/memory_examples_FCBF_seed0_v0.01.png" width="420"> |

## 5. CIFAR-10 实验结果

### 5.1 试跑（D=32，seed 0，A–C）

- 作业 453425：Inception-v3 2048 维特征；9 行评估无异常；汇总见 `outputs/analysis/image_generation/pilot_cifar10_D32_seed0/summary.json`。
- 试跑验证集推荐正方差 `[0.001, 0.01, 0.1]`、样本量建议 8192。覆盖率在 1024 样本 vs 5000 验证参考下为 0（生成分布与真实分布局部邻域不重叠，属于明确负结果；不掩盖为“提升”）。

<img src="figures/pilot/cifar10_paired_sig2_0.01.png" width="520">

### 5.2 额外完整 A–F 对照（D=32 × 3 seeds）

- 协议：D=`32`、seeds `0,1,2`、方差 `[0,0.01,0.1]`、alphas `[0,0.25,0.5,1]`、match modes `matched_energy, matched_variance`、n_samples=1024、val；共 117 个评估行，全部 `ok`，0 anomalies、0 not_evaluable、0 failed、0 missing，`check --preset cifar10-full` 通过。
- 该次额外运行关闭了每-run 记忆诊断（`--no-eval-memory-check`）以控制高维近邻开销；CIFAR-10 的 A/B/C 试跑已有记忆诊断产物。CIFAR 正式 128/512 维未执行（按用户确认“不必全量，但多跑点”）。

**FID 均值（seed 平均，val；越低越好）**

| D | variance | A | B | C |
|---:|---:|---:|---:|---:|
| 32 | 0 | 244.75 | — | — |
| 32 | 0.01 | 244.75 | 247.29 | 246.91 |
| 32 | 0.1 | 244.75 | 251.23 | 247.80 |

**配对差值（left − right；v=0.1，3 seeds 均值±标准差）**

| match | pair | alpha | ΔFID | ΔRecall |
|---|---|---|---:|---:|
| iid | B−A | — | 6.48 ± 4.25 | 0.0000 |
| iid | C−A | — | 3.05 ± 2.79 | 0.0000 |
| iid | C−B | — | −3.43 ± 1.79 | 0.0000 |
| iid | F−B | 1.0 | −3.49 ± 1.77 | 0.0000 |
| iid | F−C | 1.0 | −0.06 ± 0.63 | 0.0000 |
| matched_energy | D−B | — | 1.86 ± 1.27 | 0.0003 |
| matched_energy | E−D | 1.0 | −5.56 ± 2.94 | −0.0003 |
| matched_energy | E−F | 1.0 | −0.21 ± 1.95 | 0.0000 |
| matched_variance | D−B | — | −0.48 ± 0.16 | 0.0001 |
| matched_variance | E−D | 1.0 | −3.38 ± 1.81 | 0.0003 |
| matched_variance | E−F | 1.0 | −0.36 ± 0.41 | 0.0004 |

完整 v=0.01 结果见 [results/cifar10_paired_primary_aggregates.csv](results/cifar10_paired_primary_aggregates.csv)。

### 5.3 CIFAR-10 结果图

| val 配对 FID | val 方差扫描 |
| --- | --- |
| <img src="figures/generated/cifar10_val_paired_fid.png" width="420"> | <img src="figures/generated/cifar10_val_variance_scan.png" width="420"> |

| val α 强度曲线 | val Precision–Recall / Coverage |
| --- | --- |
| <img src="figures/generated/cifar10_val_alpha_curves.png" width="420"> | <img src="figures/generated/cifar10_val_precision_recall.png" width="420"> |

<img src="figures/generated/cifar10_full_paired_fid_differences.png" width="640">

**D=32, seed0 彩色样本对照（variance 0.01）**

| A 重构（彩色） | A 无条件生成 |
| --- | --- |
| <img src="figures/cifar10/reconstruction_A_D32_seed0.png" width="420"> | <img src="figures/cifar10/generated_A_D32_seed0.png" width="420"> |

| B（IID 直接解码） | C（Tweedie 一步去噪） |
| --- | --- |
| <img src="figures/cifar10/generated_B_D32_seed0_sig2_0.01.png" width="420"> | <img src="figures/cifar10/generated_C_D32_seed0_sig2_0.01.png" width="420"> |

| F（α=1 法向 Score 去噪） | D（NID 直接解码，同能量） |
| --- | --- |
| <img src="figures/cifar10/generated_F_alpha1_D32_seed0_sig2_0.01.png" width="420"> | <img src="figures/cifar10/generated_D_D32_seed0_sig2_0.0168421.png" width="420"> |

| E（α=1 法向 Score，同能量） | IID 配对图 α=1 |
| --- | --- |
| <img src="figures/cifar10/generated_E_alpha1_D32_seed0_sig2_0.0168421.png" width="420"> | <img src="figures/cifar10/paired_iid_alpha1_D32_seed0_sig2_0.01.png" width="420"> |

| IID 配对图 α=0.5 | NID 配对图 α=1（同能量） |
| --- | --- |
| <img src="figures/cifar10/paired_iid_alpha0.5_D32_seed0_sig2_0.01.png" width="420"> | <img src="figures/cifar10/paired_nid_alpha1_D32_seed0_sig2_0.01_matched_energy.png" width="420"> |

| NID 配对图 α=0 | 几何诊断示例（D=32） |
| --- | --- |
| <img src="figures/cifar10/paired_nid_alpha0_D32_seed0_sig2_0.01_matched_energy.png" width="420"> | <img src="figures/cifar10/geometry_examples_D32.png" width="420"> |

| 生成到训练近邻距离分布 | A 潜在记忆案例 |
| --- | --- |
| <img src="figures/cifar10/memory_distances_A_seed0.png" width="420"> | <img src="figures/cifar10/memory_examples_A_seed0.png" width="420"> |

## 6. 回退、记忆与资源

- **回退比例**（计入总样本）：MNIST D=16/32/64、variance=0.01 时 F/E/pca 的不可靠邻域回退比例约 17–18%（主要是 `too_far` 与 `unstable`），D/B/A 为 0；CIFAR D=32 的同类回退约 12.1%（`too_far`≈7.6%，`unstable`≈4.6%）。回退样本保留原 y，不丢弃、不以训练近邻替代。详见 [results/mnist_fallback_summary.csv](results/mnist_fallback_summary.csv)、[results/cifar10_fallback_summary.csv](results/cifar10_fallback_summary.csv)。
- **记忆检查**：MNIST 试跑及配对 B/C/F/pca_B 使用 54000 训练特征库，flagged（5% 留出真实分位）约 0.2%–1.1%，生成到训练中心距离中位约为留出真实的 1.46–1.56 倍；CIFAR-10 试跑 A/B/C 的 flagged 为 0，中位比约 1.33。库/索引核验：MNIST 仅训练 ID 54000，无 val/test 进入库；特征库 54000×128；几何库/索引大小已写入 manifest 与 summary。详见 [results/memory_summary.csv](results/memory_summary.csv)。
- **资源**：MNIST 库/索引约 3.9 MB / 7.9 MB；采样 e2e（含检索/PCA/梯度/解码）随组别约 0.3–9.6 s/批（1024 样本）；检索约 7.5 ms/查询，局部 PCA 约 0.3–0.4 ms/查询；CIFAR 样本/评估耗时见 manifest。详见 [results/retrieval_storage_summary.csv](results/retrieval_storage_summary.csv)。
- **NLL 规则**：仅在相同 target_distribution 内比较，不横向排名。

## 7. 已知限制与复现说明

1. CIFAR-10 仅完成 D=32 × 3 seeds 的完整 A–F 对照（128/512 维未运行）；其 H2 因只有 1 个维数判为证据不足。
2. 额外 CIFAR 运行关闭每-run 记忆诊断；MNIST full 的 n_samples 实际覆盖为 1024（协议记录 cli_override；试跑推荐 4096），且未运行 `--evaluate-test` 的 test 最终评价。
3. 仅使用验证集选择超参；测试集未用于调参。
4. 球面复现基线 `outputs/sphere_correlated/` 未被修改。
5. 复现命令示例：

```bash
uv run --no-sync python -m image_generation diagnose --suite all --seed 0
uv run --no-sync python -m image_generation run --preset mnist-full --device auto --skip-existing
uv run --no-sync python -m image_generation run --preset cifar10-full \
  --dims 32 --seeds 0,1,2 --variances 0,0.01,0.1 --n-samples 1024 \
  --no-eval-memory-check --device auto --skip-existing
uv run --no-sync python -m image_generation summary --preset mnist-full --split val
uv run --no-sync python -m image_generation check --preset mnist-full
uv run --no-sync python -m image_generation report --datasets all --report-tag research_report --force
```
