# D05 · 实验记录与复现

[实验报告](../README.md) · [结果表](../results/) · [图表](../figures/) · [详细报告](../details.md)

## 设置与来源

| 项目 | 设置 |
| --- | --- |
| 日期与用途 | 2026-12-16，实验五，单独检查局部 PCA 的法线方向 |
| 数据 | [上游 sphere / correlated](https://github.com/001eander/Inflation-Deflation/blob/f2158f86f798e49c88808a0043b069169e266661/datasets/sphere_simulator.py)，沿用[实验一至四的几何采样](../../01-noise-direction/diagnostics/geometry.py)，干净单位球面 |
| 软件 | Python 3.11.15，NumPy 1.23.5，SciPy 1.13.1，Matplotlib 3.9.4，CPU，4 个工作线程 |
| 进度 | 4 档 × 200 份参考库，完成 800 份，失败 0 份，每份 50 批 × 200 个独立于参考库的查询点 |
| 样本划分 | 每档序号 0 至 49 用于校准，50 至 199 用于测试。每档参考点数分别为 250、500、1,000、2,000 |
| 模型 | 新训练 0，复用 0。未做参数更新、密度估计或 KS 评估 |
| 计数单位 | 一份参考库中的一个查询点。4 种固定或自适应对照与 2 种筛查 × 5 个阈值共用这批点 |

**随机种子。** 从 0 开始给四档规模编号，令 i = 200 × 规模编号 + 库内编号。参考库为 5,100,000 + i，查询点为 6,100,000 + i。逐库种子见[明细表](../results/banks.csv)。按库分层配对重抽的种子为 7,100,000。

**局部 PCA。** 对最近的 8、12、20 个点分别减去局部均值，取散布矩阵最小特征值对应的单位向量为垂线。实验四的自适应方法先求各参考点到其余参考点中第 12 近邻距离的中位数，作为统一半径。半径内能找到至少 20 个点取 20 个，有 12 到 19 个取 12 个，否则取最近的 8 个。

**方向分歧。** 两种估计的夹角超过阈值时从 k = 20 切换到 8。距离对照在每份库里标记同样多个点，也切到 8。所有标记确定后才引入球面的真实垂线评分。[完整方案](protocol.json) · [校准与阈值表](../details.md)

## 怎样复核

在本目录使用 Python 3.11 的独立环境。只检查归档并抽验 16 份库时，运行以下两条命令。去掉 `--sample` 可用奇异值分解复算全部 800 万次，通过后更新本目录的 `audit.txt`。

```bash
python -m pip install -r requirements.txt
python -B -X utf8 audit.py --sample
```

若要重新生成全套数据，用一个新的输出目录。以下命令从仓库根目录运行，使用上面准备的同一解释器。前两条重新生成几何结果和配对分析，最后一条用归档的汇总表重画三张图。

```bash
python -B -X utf8 experiments/noise/direction/02-normal-disagreement/records/run.py --out outputs/diagnostics/d05
python -B -X utf8 experiments/noise/direction/02-normal-disagreement/records/uncertainty.py --out outputs/diagnostics/d05
python -B -X utf8 experiments/noise/direction/02-normal-disagreement/records/plot.py --out outputs/analysis/d05
```

## 复核记录

| 文件 | 用途 |
| --- | --- |
| [原始清单](original/manifest.json) · [原始选择记录](original/selection.json) · [原始复核](original/audit.txt) | 保存首次运行时的文件摘要、校准决定与复核结果。 |
| [归档清单](manifest.json) · [归档选择记录](selection.json) · [全量复核](audit.txt) | 对应仓库中的复现脚本。整理了代码格式与输出路径，脚本摘要和耗时会变化。两版的协议、校准决定一致，六份 CSV 与三张 PNG 在同一环境下逐字节一致。 |
| [采样](sampler.py) · [几何实验](run.py) · [配对分析](uncertainty.py) · [复核](audit.py) · [绘图](plot.py) · [依赖](requirements.txt) | 主程序先写入校准选择再抽测试点。复核程序核对表格和阈值，使用同一采样器和近邻检索，对居中坐标矩阵直接做奇异值分解。 |

检查的是 800 万个库与查询点的组合。再次运行、复核以及对同一批点应用不同方法均不增加样本量。
