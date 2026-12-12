# 02: 只读分析 CLI：KS 数组、对照表与复现图

**What to build:** 一个只读分析 CLI，扫描结果根目录，收集每个 (noise type, σ², seed) 的 `KS_final.npy`，计算单 seed 下的 KS 均值/标准差（标准差为 0）、最优 σ² 与最优 KS、FOM 基准 KS；读取最优 NID run 的 `density_flow.npy`；生成目标潜在密度 π_u 面板、最优密度热图、KS–σ² 图、Markdown 对照表和 run manifest CSV。σ²=0 不进入 log 轴曲线，但在对照表中单独报告。

**Blocked by:** 01

**Status:** close

- [x] 输入结果根，输出每个 σ² 的 KS 均值/标准差数组、NID/IID 的最优 σ² 与最优 KS、FOM 基准 KS，以及 run manifest CSV。
- [x] 单 seed 时标准差为 0；结果树缺少部分 σ² 时不崩溃，按已有 run 生成部分曲线。
- [x] 生成目标潜在密度 π_u 面板、最优 NID 密度热图（sphere 按官方转置约定）、KS–σ² 图（NID/IID 曲线 + FOM 水平线）和 Markdown 对照表。
- [x] σ²=0 不进入 log 轴曲线，但在对照表中单独报告。
- [x] 在 pilot 的 3 个锚点结果上可正常产出；重复运行幂等，不修改任何原始结果。
- [x] 产物写入 `outputs/analysis/`；不新增运行时依赖。

## Comments

- 2026-12-12：根据 [Issue 01 的球面积分诊断](01-pilot-anchor-runs.md)，可在训练完成后用独立脚本加载每个 run 的 `checkpoint_best.pt`，在统一的 500×500 中点网格上对 NID、IID、FOM 重新推理并计算四方向 KS，无需重训。`density_flow.npy` 只含官方端点网格的值，无法直接提供中点预测。保留官方 `KS_final.npy`，中点结果单独写入 `outputs/analysis/` 并记录网格分辨率。可用 pilot 451357 的 NID（σ²=0.001，seed 2）核对，官方 KS 为 0.016663，中点 KS 约为 0.002521。
- 2026-12-12：已实现 `scripts/analyze_results.py`。默认只读官方 `KS_final.npy`，生成 `sigmas.npy`、`KS_{normal,gaussian}_{mean,std,count}.npy`、`stars_{normal,gaussian,fom}.npy`、`run_manifest.csv`、`comparison.md`、`ks_vs_sigma2.png`、`target_latent_density.png`、`optimal_nid_density.png` 与 `reproduction_panel.png`。Pilot 三个锚点结果：NID 0.0166626、IID 0.0304955、FOM 0.0117478；σ² 轴沿用官方 27 个值，缺失项为 NaN，单 seed 标准差为 0；σ²=0 单独列在 Markdown 表中，不进入 log 轴曲线。缺少部分 σ²、缺少 `KS_final.npy` 或整个方法缺失时均能生成部分产物；官方网格之外的 σ² 只在 manifest 中记录并给出警告。
- 2026-12-12：`--midpoint` 选项复用 `checkpoint_best.pt`，在统一中点网格重新推理；产物使用 `_midpoint` 后缀，并写入 `midpoint_manifest.csv`、`comparison_midpoint.md` 和 `midpoint_density/`，记录精度与 checkpoint step。Pilot 500×500 核对：NID 0.00252116（与诊断的 0.002521 一致）、IID 0.0305669、FOM 0.00252363。IID 的中点值仍在 1e-2 量级，说明其误差不由极点列主导；FOM 也从官方 0.0117478 降至 0.00252363，端点网格对 FOM 同样有明显影响，Issue 04 汇总时需把两种口径分开讨论。
- 2026-12-12：重复运行验证为字节级幂等（官方与中点产物哈希一致）；`outputs/sphere_correlated/` 和 `outputs/diagnostics/` 的原始文件未被修改。中点 500×500 在 3 个锚点上用 CPU 4 线程约需 3 分钟；主批次全量 55 个 run 建议在计算节点或 GPU 上运行。未新增运行时依赖。
- 2026-12-12：已在计算节点 gpu05 实测（交互作业 451395，1×V100S，`--device cuda:0`）。500×500 中点重评 3 个锚点耗时 27.7 s。官方产物（数组、manifest、对照表、所有官方图）与登录节点 CPU 运行字节级一致；中点 KS 差异 ≤3.3×10⁻⁷，中点密度最大绝对差 ≤5.1×10⁻⁶，属于 GPU/CPU float32 归约顺序差异。全量 55 个 run 的中点重评可在 GPU 上一次完成。测试输出目录已清理，未改动原始结果。
