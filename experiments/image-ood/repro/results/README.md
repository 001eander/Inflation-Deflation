# 复现验证结果

[复现说明](../README.md) · [复现脚本](../../../../scripts/verify/image-ood/)

本目录保存 2026-12-21 作业 `image_repro_453284` 的汇总结果（42/42 run 成功）。
完整逐 run 产物与日志保存在本地 `outputs/diagnostics/image_ood_repro/` 与
`logs/jobs/image_repro_453284/`，不随仓库分发。

| 文件 | 内容 |
|---|---|
| [conditions.csv](conditions.csv) | 12 种条件 × 3 种子的均值、样本标准差、逐种子值与相对无噪声配对差 |
| [mflow_summary.csv](mflow_summary.csv) | Real NVP 与 M-flow 各评分方法的宏平均/合并 AUROC |
| [mflow_by_class.csv](mflow_by_class.csv) | M-flow 相对 Real NVP 高斯 σ²=0.1 的逐负类差值、改善种子数与体积修正增益 |
| [archive_conditions_comparison.csv](archive_conditions_comparison.csv) | 与 I01/I02 归档 `conditions.csv` 并排比较 |
| [archive_mflow_comparison.csv](archive_mflow_comparison.csv) | 与 I03 归档 `summary.csv` 并排比较 |
| [report.md](report.md) | 自动生成的中文对照报告：弱噪声、强噪声、拟合与排序背离、M-flow 与体积修正 |
