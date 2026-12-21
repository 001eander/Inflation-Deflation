# 图像 OOD 关键实验复现

[图像实验索引](../README.md) · [复现结果与报告](results/README.md) · [复现脚本](../../../scripts/verify/image-ood/)

PR #8 的公开快照只包含归档表和图，不包含训练工程。本目录记录按归档协议重建训练工程
并重跑图像异常检测关键对照组的复现验证；复现脚本位于 `scripts/verify/image-ood/`，
完整运行产物写入 `outputs/diagnostics/image_ood_repro/`，归档的结果表与自动对照报告
复制在 [results/](results/README.md)。

## 复现范围

每个数据集（CIFAR-10 汽车、SVHN 数字 1）运行以下条件，训练种子均为 0、1、2：

| 类型 | 条件 | 对应归档批次 |
|---|---|---|
| Real NVP | 无噪声（none, σ²=0） | I01 / I02 基线 |
| Real NVP | 高斯 σ²=0.01 | I02 网格最弱一档 |
| Real NVP | 高斯 σ²=0.1 | I01 弱噪声主对照、I03 主对照 |
| Real NVP | 均匀 σ²=0.1 | I01 等方差噪声形状对照 |
| Real NVP | 高斯 σ²=1 | I02 拟合改善但排序变差的反例 |
| Real NVP | 高斯 σ²=100 | I02 强噪声两端分化 |
| M-flow | 64 维，两阶段各 10 轮 | I03 主方法 |

共 36 个 Real NVP run 加 6 个 M-flow 模型。没有重复 I02 的完整 13 档网格或全部 96 次
训练；选取的是能核对主要结论的对照组。

## 协议与重建假设

按 `../01-noise-variance/records/protocol.json`、各批次 README 和
`../03-mflow/records/provenance.json` 实现：

- 目标类标签 1；从官方训练集目标类中按划分种子 1224 留出 10% 验证。
- 训练时在原始 8 位像素尺度加零均值独立噪声，再进行 `(x - 127.5) / 64`；
  验证与测试使用干净图像。
- 两尺度 Real NVP：两次 squeeze 从 `3×32×32` 到 `48×8×8`，每尺度 4 个仿射耦合块，
  卷积宽度 48，通道对半切分并在相邻块间交替变换哪一半（否则一半通道始终恒等），
  仿射 scale 裁剪到 ±1.0（防止 SVHN 大块黑色背景导致训练尖峰），隐层默认 1 层，
  输出层零初始化。
- 20 轮、batch 100、保留末批、AdamW lr 3e-4、weight decay 1e-6、余弦退火；
  按干净目标类验证 NLL/维最低选权重。NLL 报告为原始像素坐标下的每维值
  （标准化坐标 NLL 加 `log 64`）。
- M-flow：外层取 `48×8×8` 输出的第一个通道为 64 维坐标 u，其余通道置零后逆变换
  得到投影 g(u)。M 阶段 10 轮最小化重构 MSE；冻结外层后 D 阶段用 4 个仿射耦合块
  （隐层 128×2）训练潜空间密度 10 轮。测试评分包括 `neg_mse`、`latent`、
  `manifold`（潜空间总对数密度减 `0.5 log det(JᵀJ)`）和事后诊断
  `neg_log_volume`。

归档没有公开耦合网络的层内结构、初始化细节、划分的具体随机数消费方式和 M-flow
内层 MLP 细节；上述未定项按文字描述做最小假设，集中写在
[image_flows.py](../../../scripts/verify/image-ood/image_flows.py) 顶部。因此复现数值不会与归档逐位一致，分析报告
主要核对方向、量级和相对排序。

## 数据

默认读取 `/nfsshare/home/taotang/data`（可用 `--data-root` 或环境变量
`IMAGE_OOD_DATA_ROOT` 覆盖）：

- CIFAR-10 binary：`cifar-10-batches-py/`（`data_batch_1..5`、`test_batch`）
- SVHN Format 2：`svhn/train_32x32.mat`、`svhn/test_32x32.mat`

SVHN 可用官方文件下载（仅限非商业使用）：

```bash
mkdir -p /nfsshare/home/taotang/data/svhn
curl -L --fail -o /nfsshare/home/taotang/data/svhn/train_32x32.mat \
  https://ufldl.stanford.edu/housenumbers/train_32x32.mat
curl -L --fail -o /nfsshare/home/taotang/data/svhn/test_32x32.mat \
  https://ufldl.stanford.edu/housenumbers/test_32x32.mat
```

## 脚本

| 文件 | 用途 |
|---|---|
| [image_data.py](../../../scripts/verify/image-ood/image_data.py) | 加载 CIFAR-10 / SVHN、固定划分、负类映射 |
| [image_flows.py](../../../scripts/verify/image-ood/image_flows.py) | 两尺度 Real NVP、64 维潜空间流、投影与雅可比体积项 |
| [image_common.py](../../../scripts/verify/image-ood/image_common.py) | 噪声/归一化、AUROC 与 JSON 辅助 |
| [evaluate.py](../../../scripts/verify/image-ood/evaluate.py) | Real NVP 对数密度与 M-flow 四种全量测试评分 |
| [train_nvp.py](../../../scripts/verify/image-ood/train_nvp.py) | 训练并评测单个 Real NVP 条件 |
| [train_mflow.py](../../../scripts/verify/image-ood/train_mflow.py) | 训练并评测单个 M-flow 模型 |
| [smoke_check.py](../../../scripts/verify/image-ood/smoke_check.py) | 数据规模、单步耗时和雅可比速度检查 |
| [run_worker.sh](../../../scripts/verify/image-ood/run_worker.sh) | 单 GPU 串行 worker，按 `runs.tsv` 轮转分配 |
| [run_repro.sh](../../../scripts/verify/image-ood/run_repro.sh) | 4 GPU LSF 批式作业入口（`gpu` 队列） |
| [run_smoke.sh](../../../scripts/verify/image-ood/run_smoke.sh) | 1 GPU 冒烟作业：检查后跑两个 CIFAR 完整 run |
| [runs.tsv](../../../scripts/verify/image-ood/runs.tsv) | 42 行运行清单：`run_id kind dataset noise variance seed` |
| [analyze_repro.py](../../../scripts/verify/image-ood/analyze_repro.py) | 汇总复现结果并与归档表对照 |

## 运行方式

单次训练示例（需要 CUDA；日志不要写进 `outputs/`）：

```bash
.venv/bin/python -B -u scripts/verify/image-ood/train_nvp.py \
  --dataset cifar10 --noise gaussian --variance 0.1 --seed 0 \
  --data-root /nfsshare/home/taotang/data \
  --output-dir outputs/diagnostics/image_ood_repro/nvp/cifar10/cifar10_id1_gaussian_var0.1_seed0_ep20

.venv/bin/python -B -u scripts/verify/image-ood/train_mflow.py \
  --dataset cifar10 --seed 0 \
  --data-root /nfsshare/home/taotang/data \
  --output-dir outputs/diagnostics/image_ood_repro/mflow/cifar10/cifar10_id1_mflow_d64_seed0
```

### 集群提交（需用户明确授权）

按仓库规范，任何训练、冒烟和评测都通过 `bsub` 提交到 `gpu` 队列，不在登录节点运行。
`run_repro.sh` 固定申请 `-n 1 -gpu "num=4"` 并排除 sm_89 的 L20 节点和 16G 旧卡
（当前 `.venv` 的 `torch 2.6.0+cu118` 无 sm_89 cubin）。

```bash
# 先做 1 GPU 冒烟（数据规模、耗时、雅可比速度、两个 CIFAR 完整 run）
bsub < scripts/verify/image-ood/run_smoke.sh

# 确认后提交完整 42 行清单（已完成且有 metrics.json 的 run 会自动跳过）
bsub < scripts/verify/image-ood/run_repro.sh
```

离线预演只打印将执行的命令，不做计算：

```bash
DRY_RUN=1 CUDA_VISIBLE_DEVICES=0,1,2,3 LSB_JOBID=local \
  bash scripts/verify/image-ood/run_repro.sh
```

### 汇总与归档对照

```bash
.venv/bin/python scripts/verify/image-ood/analyze_repro.py
```

输出到 `outputs/diagnostics/image_ood_repro/summary/`：

- `conditions.csv`：各条件均值、标准差、逐种子值和配对差
- `mflow_summary.csv`：Real NVP 与 M-flow 各评分方法的宏平均/合并 AUROC
- `mflow_by_class.csv`：M-flow 相对 Real NVP σ²=0.1 的逐负类差值、改善次数、体积修正增益
- `archive_conditions_comparison.csv`：与 I01/I02 归档条件表并排比较
- `archive_mflow_comparison.csv`：与 I03 归档 `summary.csv` 并排比较
- `report.md`：关键现象（弱噪声、强噪声、拟合与排序背离、M-flow 与体积修正）核对

## 产物与日志布局

```text
logs/lsf/<job_tag>.out|.err
logs/jobs/<job_tag>/
  manifest.tsv
  w<i>.log / w<i>.tsv
  w<i>_preflight.log
  w<i>_<run_id>.log
outputs/diagnostics/image_ood_repro/
  nvp/<dataset>/<run_id>/
    config.json  epochs.csv  metrics.json  classes.csv  scores.npy  checkpoint_best.pt
  mflow/<dataset>/<run_id>/
    config.json  epochs_M.csv  epochs_D.csv  metrics.json  classes.csv  scores.npz
    checkpoint_outer.pt  checkpoint_inner.pt
  summary/
```

`metrics.json` 中的 `macro`/`pooled` 使用完整测试集；NVP 验证 NLL 与归档 `val_nll`
同为原始像素坐标每维值。日志只写 `logs/`，结果只写 `outputs/diagnostics/`，
不污染 `outputs/sphere_correlated/`。

## 本次复现结果（2026-12-21）

作业 `image_repro_453284` 在 `gpu03` 的 4 张 V100S-32G 上运行，`manifest.tsv` 42/42 `ok`，
总耗时约 5 分钟。产物在 `outputs/diagnostics/image_ood_repro/`，自动对照报告与汇总表归档在
[results/report.md](results/report.md) 及同目录 CSV。
关键结果与归档对照（每项为 3 个种子的均值）：

| 项目 | 复现 | 归档 |
|---|---:|---:|
| CIFAR 无噪声：验证 NLL / 宏平均 AUROC | 3.834 / 0.397 | 3.912 / 0.396 |
| SVHN 无噪声：验证 NLL / 宏平均 AUROC | 2.483 / 0.579 | 2.604 / 0.582 |
| CIFAR 弱噪声 σ²=0.1 ΔAUROC | −0.00027 | −0.00017 |
| SVHN 弱噪声 σ²=0.1 ΔAUROC | +0.00055 | +0.00060 |
| CIFAR 强噪声 σ²=100 ΔAUROC / ΔNLL | −0.0419 / +0.224 | −0.0379 / +0.193 |
| SVHN 强噪声 σ²=100 ΔAUROC / ΔNLL | +0.0172 / +1.035 | +0.0105 / +0.872 |
| CIFAR M-flow 流形似然 − NVP σ²=0.1 | +0.0327（18/27 项改善） | +0.0281（19/27） |
| SVHN M-flow 流形似然 − NVP σ²=0.1 | +0.1414（27/27 项改善） | +0.1172（27/27） |
| CIFAR 体积修正增益（流形 − 潜空间） | +0.0131 | +0.0263 |
| SVHN 体积修正增益（流形 − 潜空间） | +0.0494 | +0.0484 |

CIFAR 的逐负类方向（对狗/猫/飞机/船/卡车提升，对青蛙/鹿/鸟下降）与归档一致；
SVHN 九个负类全部跨种子改善。与归档的少量差异主要来自协议未公开的层内实现与
数据划分随机数消费方式；此外 CIFAR σ²=1 的“拟合改善但排序变差”反例在本次复现中
未跨种子出现（本次 3 个种子 NLL 均略升），SVHN 的强噪声反例则完整重现。
