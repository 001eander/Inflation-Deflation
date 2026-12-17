# I01 · 训练记录

[实验报告](../README.md) · [汇总与核验](../results/README.md)

| 文件 | 用途 |
|---|---|
| [protocol.json](protocol.json) | 训练环境、实验矩阵、划分与权重选择规则、归档时的脚本 SHA-256 |
| [archives.csv](archives.csv) | 10 个原始压缩包的文件名、字节数、训练数与 SHA-256 |
| [manifest.csv](manifest.csv) | 27 个模型的来源、退出状态、样本数、更新步数、选中轮次和原始产物 SHA-256 |
| [training.csv](training.csv) | 540 条逐轮记录。由各模型的 epochs.tsv 合并，增加 run 作为关联键 |

上游基线为 [4ec246f](https://github.com/001eander/Inflation-Deflation/commit/4ec246f907d3b948e8b78a1733f521f99a92cafe)。图像训练代码在基线之外单独保管。脚本校验值对应归档时的本地文件，四个训练入口、配置和模型相关文件已与本地上传包逐字节比对。该基线提交本身不含这些文件。

种子 2 分九次训练，后续一次任务补齐种子 0、1。最终收录 27 个成功模型，18 次补充训练清单中失败数为 0。归档仅反映已留存的结果，不推断平台历史重试次数。检查点选择使用验证集最低 NLL，训练表中的学习率为该轮更新时使用的值。

## 独立复核范围

仅有本目录与相邻结果表即可运行 [check.py](../results/check.py)。它检查记录内部的一致性。清单中的原始文件散列供持有原始包的人做溯源核验。原始包、逐图得分和权重不随公开快照分发。

## 持有训练工程时复现

使用 [CIFAR-10 binary](https://www.cs.toronto.edu/~kriz/cifar.html) 的原始 cifar-10-binary.tar.gz 和 [SVHN Format 2](https://ufldl.stanford.edu/housenumbers/) 的 train_32x32.mat、test_32x32.mat。两个数据集分别放在独立目录，保留官方文件名。SVHN 仅限非商业使用。按 protocol.json 的环境准备 PyTorch、NumPy 和 SciPy。以下为单组训练示例，会使用 GPU，需提供数据目录和全新的结果目录。

```bash
python -B -u experiments/train_image_ood.py --dataset cifar10 --id-class 1 \
  --data-root "$CIFAR_ROOT" --result-root "$OUTPUT_ROOT" \
  --noise gaussian --variance-8bit 1 --seed 0 --epochs 20 --train
```

按 [runs.csv](../results/runs.csv) 的 dataset、noise、variance、seed 遍历全部 27 行。无噪声用 none，方差 0。SVHN 传入对应的数据目录。原始归档使用 10 个任务包，每包包含 outputs/diagnostics/image_ood 和 logs/jobs。用原始包复算时，单独在训练工程的 results/ 中放入 archives.csv 指定的 10 个包，执行 `python -B experiments/seed_stability.py`。该步骤需要 NumPy、SciPy 和 Matplotlib，写入 outputs/analysis/image_ood/seeds012/。不要混入后续批次。重新训练存在数值波动，文件散列只用于核对存档副本。
