# I02 · 运行记录

[本轮报告](../README.md) · [汇总表](../results/README.md) · [版本与参数](provenance.json)

2026-12-17，使用 I01 的两尺度 Real NVP，标签 1，划分种子 1224，训练种子 0、1、2。汽车新增方差 0.01、0.02、0.05、0.2、0.5、2、5、20、50，数字 1 另加 1、10、100。共 63/63 次成功，无失败条目。I01 的 27 个模型只在汇总表复用。

- [原始包](archives.csv)提供字节数和 SHA-256。[清单](manifest.csv)保留提交顺序与状态，移去计算节点和平台路径。[训练表](training.csv)以 run 关联，含 1,260 个 epoch。
- 每轮保留末批，汽车每个模型共更新 900 次，数字 1 共 2,500 次。按干净目标类的每维验证 NLL 最低选权重。[共同设置与数据来源](../../01-noise-variance/records/README.md)。
- [来源记录](provenance.json)中 packaged_files 为本地上传包内的文件散列，local_support_files 为归档时本地启动和分析脚本散列。基线提交不包含单独保管的图像训练工程。
- 持有训练工程者可在仅含 I01、I02 共 11 个原包的副本中运行 `python -B experiments/analyze_grid125.py`。随附 [check.py](../../check.py) 只用标准库复核公开表格。
