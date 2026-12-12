# 02: 只读分析 CLI：KS 数组、对照表与复现图

**What to build:** 一个只读分析 CLI，扫描结果根目录，收集每个 (noise type, σ², seed) 的 `KS_final.npy`，计算单 seed 下的 KS 均值/标准差（标准差为 0）、最优 σ² 与最优 KS、FOM 基准 KS；读取最优 NID run 的 `density_flow.npy`；生成目标潜在密度 π_u 面板、最优密度热图、KS–σ² 图、Markdown 对照表和 run manifest CSV。σ²=0 不进入 log 轴曲线，但在对照表中单独报告。

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] 输入结果根，输出每个 σ² 的 KS 均值/标准差数组、NID/IID 的最优 σ² 与最优 KS、FOM 基准 KS，以及 run manifest CSV。
- [ ] 单 seed 时标准差为 0；结果树缺少部分 σ² 时不崩溃，按已有 run 生成部分曲线。
- [ ] 生成目标潜在密度 π_u 面板、最优 NID 密度热图（sphere 按官方转置约定）、KS–σ² 图（NID/IID 曲线 + FOM 水平线）和 Markdown 对照表。
- [ ] σ²=0 不进入 log 轴曲线，但在对照表中单独报告。
- [ ] 在 pilot 的 3 个锚点结果上可正常产出；重复运行幂等，不修改任何原始结果。
- [ ] 产物写入 `outputs/analysis/`；不新增运行时依赖。

## Comments

- 2026-12-12：根据 [Issue 01 的球面积分诊断](01-pilot-anchor-runs.md)，可在训练完成后用独立脚本加载每个 run 的 `checkpoint_best.pt`，在统一的 500×500 中点网格上对 NID、IID、FOM 重新推理并计算四方向 KS，无需重训。`density_flow.npy` 只含官方端点网格的值，无法直接提供中点预测。保留官方 `KS_final.npy`，中点结果单独写入 `outputs/analysis/` 并记录网格分辨率。可用 pilot 451357 的 NID（σ²=0.001，seed 2）核对，官方 KS 为 0.016663，中点 KS 约为 0.002521。
