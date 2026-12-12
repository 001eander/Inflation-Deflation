# 04: σ² bounds + 全量聚合 + 复现报告

**What to build:** 使用官方 bounds 逻辑生成 σ² 上下界；在完整 55 个 run 的结果树上重跑分析 CLI，产出最终图、对照表、manifest 摘要和 Markdown 复现报告。报告明确 Gate A 是否通过，并给出 Gate B 的 NID/IID/FOM 最优 KS 与论文值 0.00231 / 0.01257 / 0.01127 的对照与偏差。报告包含运行命令、commit hash、环境版本、失败/异常记录和诊断结论。

**Blocked by:** 02, 03

**Status:** ready-for-agent

- [ ] 使用官方 bounds 逻辑生成 σ² 上下界，并在 KS–σ² 图上以竖线标出；最优 σ² 与上下界的对照写入报告。
- [ ] 在完整结果树上运行分析 CLI，生成最终图（目标潜在密度 π_u、最优 NID 密度热图、KS–σ² 曲线）、对照表和 manifest 摘要。
- [ ] 报告明确 Gate A（U 形、NID 在大 σ² 下优于 IID、最优 KS 在 1e-3–1e-2、FOM 同量级、无 NaN）是否通过。
- [ ] 报告给出 Gate B 的对照：NID 0.00231、IID 0.01257、FOM 0.01127，以及是否落在 2× 以内。
- [ ] 报告包含运行命令、commit hash、环境版本、manifest 摘要和失败/异常记录。
- [ ] 不调超参凑数；Gate B 不达但 Gate A 达时，只记录偏差和诊断结论。

## Comments

- 2026-12-12：将官方 `KS_original` 与 [Issue 02](02-analysis-cli.md) 的中点重评 `KS_midpoint` 分开汇总，各自选取最优 σ² 并报告方法排序、曲线和论文对照。说明 [Issue 01](01-pilot-anchor-runs.md) 中官方 NID 网格的 KS 下界约为 0.008017，高于 Gate B 上限 0.00462。保留原验收结论，单列中点诊断及分辨率敏感性，注明论文实际积分网格尚未确认。报告分别讨论本次数据是否支持论文的定性结论、定量复现程度以及是否适合继续探索。
