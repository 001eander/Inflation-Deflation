Status: ready-for-agent

# 复现 Inflation-Deflation：sphere / correlated 定量 baseline

## Problem Statement

研究者需要一个可信、可重复、可扩展的 Inflation-Deflation baseline，用来判断该方法在自己的工作中是否值得作为对照。仓库已有论文的官方实现，但缺少可直接在 LSF 集群上执行的参数扫描、结果聚合和论文对照：单独跑一次训练只能得到零散的 KS 值和 checkpoint，无法回答“sphere + correlated 设置是否复现论文 Fig. 5 第 2 行的结论”。

## Solution

以官方实现为唯一训练代码，针对 sphere / correlated 设置，用 1 个 seed 跑完 27 个 σ² 的 NID、IID 两条扫描曲线，并跑 FOM 基线。先做小规模 pilot 验证环境与输出，再以 5 个 LSF 多卡作业并行完成主批次；最后用只读分析脚本生成与论文同版式的 KS–σ² 图、最优值对照表和简短报告。验收分 Gate A（定性/量级必须成立）与 Gate B（最优 KS 落在论文值 2× 以内，作为目标）。

## User Stories

1. 作为研究者，我希望在 sphere + correlated 上复现论文的 KS–σ² 曲线，以便判断该方法是否值得作为后续工作的 baseline。
2. 作为研究者，我希望 NID、IID、FOM 三种方法使用同一套数据、超参数和评估口径，以便三者之间的比较是公平的。
3. 作为研究者，我希望严格沿用论文的超参数（50,000 步、BNAF 6 层 × 210、lr 0.1、batch 200、KS precision 500），以便复现差异可以归因于随机性或环境，而不是调参。
4. 作为研究者，我希望只用一个 seed（seed=2）完成扫描，以便在 2–3 天内拿到可用的 baseline。
5. 作为研究者，我希望 σ² 覆盖论文使用的 27 个值（含 σ²=0 对照），以便曲线形状和最优区间可以直接与论文对照。
6. 作为研究者，我希望 σ²=0 作为“无 inflation”对照被保留并单独标注，以便说明为什么需要 inflation。
7. 作为研究者，我希望先跑一个包含 NID、IID、FOM 锚点的 pilot，以便在批量消耗 GPU 前发现 CUDA、依赖、耗时或输出命名问题。
8. 作为研究者，我希望 pilot 检查单次 wall time、KS 量级、`density_flow.npy` 形状和 NaN，以便判断是否具备开始主批次的条件。
9. 作为研究者，我希望主批次用 5 个 LSF 作业、每个作业 4 张卡、每张卡一个进程来并行，以便在几小时内完成全部 55 次训练。
10. 作为研究者，我希望每个 worker 串行执行分配给它的 run，以便不需要多进程调度器，也能充分利用每张卡。
11. 作为研究者，我希望作业申请同一节点上的 4 张卡（`span[hosts=1]`），以便满足“一张卡一个程序”的并行方式。
12. 作为研究者，我希望在 4 卡排不上时自动降级为 2 卡作业，以便集群繁忙时仍能推进。
13. 作为研究者，我希望提交作业时保证同时最多 1 个 pending，以便不触发 `MAX_PEND_JOBS=1` 的配额错误。
14. 作为研究者，我希望主批次优先执行 correlated 的 NID/IID run，以便核心结论先落地。
15. 作为研究者，我希望每个 run 保留 `config.txt`、`checkpoint_best.pt`、`KS_final.npy`、`density_flow.npy`，以便任何结果都可审计、可重跑。
16. 作为研究者，我希望有一个 manifest 记录每个 run 的 σ²、方法、状态、耗时、主机、GPU 和 KS，以便一眼看出成功、失败和异常。
17. 作为研究者，我希望单个 run 失败时用同一 seed 自动重跑一次，以便偶发崩溃不会在曲线上留下空洞。
18. 作为研究者，我希望重跑仍失败时记录为 `failed` 并继续其余 run，以便整批不被一个坏点阻塞。
19. 作为研究者，我希望锚点 run 异常时暂停提交并先诊断，以便避免把系统性错误扩散到 20 张卡。
20. 作为研究者，我希望分析脚本是只读的，能从原始结果重新生成所有图和表，以便不重新训练就能复查或调整展示。
21. 作为研究者，我希望分析脚本输出每个 σ² 的 KS 均值/标准差、最优 σ²、最优 KS，以及 NID/IID/FOM 的对照表，以便直接与论文数值比较。
22. 作为研究者，我希望单 seed 下标准差为 0 时图和表仍然正常，以便 1 seed 的 baseline 不会因为缺少误差棒而报错。
23. 作为研究者，我希望 σ²=0 不进入 log 轴的曲线，但在表中单独报告，以便图与论文版式一致、对照信息又不丢失。
24. 作为研究者，我希望复现图包含目标潜在密度、最优 NID 密度热图和 KS–σ² 曲线，以便与论文 Fig. 5 第 2 行逐列对照。
25. 作为研究者，我希望用官方方法计算理论 σ² 上下界并画在图上，以便检查最优 σ² 是否落在理论界内。
26. 作为研究者，我希望报告明确写出 Gate A、Gate B 的通过状态，以便“复现成功”有清晰定义。
27. 作为研究者，我希望 Gate B 不达但 Gate A 达时记录偏差与诊断结论，而不是调超参凑论文数字，以便 baseline 保持可信。
28. 作为研究者，我希望报告包含运行命令、commit hash、环境版本和 manifest 摘要，以便未来协作者能原样重跑。
29. 作为研究者，我希望官方训练、模型、损失、KS 和噪声代码保持不变，以便复现差异可归因于随机性或环境。
30. 作为研究者，我希望新增代码只包含作业编排、结果聚合和绘图，以便后续扩展到其他流形时不需要改官方代码。
31. 作为研究者，我希望计算节点离线运行（`UV_NO_SYNC=1`，使用仓库已有 `.venv`），以便不依赖计算节点的外网访问。
32. 作为研究者，我希望日志统一放在 `logs/`、结果统一放在 `outputs/`，以便集群作业的排错和归档有固定位置。
33. 作为研究者，我希望失败或异常的 run 在报告中可见，以便 baseline 的完整性不被隐藏。
34. 作为研究者，我希望后续可以复用同一套作业编排和聚合脚本扩展到 mixture、其他流形或更多 seed，以便这次工作不只是一次性实验。

## Implementation Decisions

- **范围**：只复现 sphere / correlated 设置；seed 固定为 2；σ² 使用论文的 27 个值：0, 1e-9, 5e-9, 1e-8, 5e-8, 1e-7, 5e-7, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 10。
- **方法矩阵**：NID（normal-space noise）27 次、IID（isotropic Gaussian noise）27 次、FOM 基线 1 次，共 55 次训练；pilot 覆盖其中 3 次（NID@σ²=1e-3、IID@σ²=1e-3、FOM），主批次执行剩余 52 次。
- **训练代码**：使用官方 σ² 扫描训练入口与官方 FOM 入口，不修改 BNAF、训练目标、KS 计算、噪声生成和超参数。
- **σ² 选择**：作业脚本在每次调用前导出 `SLURM_ARRAY_TASK_ID`，由官方入口自行选出 σ²；不新增 Python 参数或配置解析器。
- **超参数**：50,000 个梯度步；BNAF hidden 210 × 6 层；Adam，lr 0.1，decay 0.5，patience 2000；batch 200；最终 KS 使用 500×500 精度。以上与仓库 config 及论文 Table 4 一致。
- **训练期绘图**：不启用训练期 `--plot`；最终密度从 `KS_final.npy` 同目录的 `density_flow.npy` 生成，减少额外开销。
- **LSF 作业**：最多 5 个并发作业；每个作业申请 4 张同一节点上的 GPU（`span[hosts=1]`、`order[ut]`、排除 gpu09/gpu10，并因 torch 2.6.0+cu118 无 sm_89 cubin/PTX 而排除 L20 节点 gpu14–18）；作业内每个 worker 绑定 `CUDA_VISIBLE_DEVICES` 中的一张物理卡，串行执行分配到的 run；4 卡无法放置时降级为 2 卡。提交时逐个检查 `bjobs`，保证 pending 数不超过 1。
- **并行划分**：pilot 结束后，剩余 52 个 run 扁平化为一个列表，按 5 个作业切块；每个作业的 4 个 worker 各自串行处理约 2–3 个 run；correlated 的 NID/IID run 排在列表前部。
- **输出布局**：原始结果根为 `outputs/sphere_correlated/`，其下沿用官方入口生成的 `<dataset>/<latent>/<noise_type>/sig2_<σ²>_seed_2/` 结构；分析产物（数组、图、表、报告）写入 `outputs/analysis/`。
- **日志布局**：LSF 作业级日志为 `logs/lsf/<jobname>_<jobid>.out` 与 `.err`；每个作业的 worker/run 日志、worker 状态表和 `manifest.tsv` 写入 `logs/jobs/<jobname>_<jobid>/`。详见 `AGENTS.md` 的“输出与日志规范”。
- **分析模块接口**：一个只读 CLI，输入结果根与输出目录，输出：每个 σ² 的 KS 均值/标准差数组、`stars_normal.npy`/`stars_gaussian.npy`（最优 σ² 与最优 KS）、FOM 的最优 KS、σ² 上下界、run manifest CSV、KS–σ² 图、最优密度热图和 Markdown 对照表。单 seed 时标准差为 0；σ²=0 不进入 log 轴曲线，但在表中单独报告。
- **密度方向**：sphere 的 `density_flow.npy` 按官方 plotting 的约定做转置后再画热图。
- **σ² 上下界**：使用官方 bounds 生成逻辑（最近邻下界、Prop. 7 / 高斯曲率上界）在至少一个结果目录存在后运行，产物写入分析目录。
- **验收**：
  - Gate A（硬性）：KS–σ² 呈 U 形；大 σ² 区间 NID 明显优于 IID；最优 KS 落在 1e-3–1e-2；FOM 与 NID/IID 同量级；最优 σ² 与理论界不矛盾；无 NaN/崩溃。
  - Gate B（目标）：最优 KS 落在论文值的 2× 以内——NID 0.00231、IID 0.01257、FOM 0.01127；最优 NID 的 σ² 预期在 1e-3 附近。
  - 1 seed 下 Gate B 不作为硬门槛；Gate B 不达但 Gate A 达时，记录偏差与诊断，不调超参凑数。
- **失败处理**：单 run 崩溃、NaN 或 KS 明显异常时，同 seed 重跑一次；仍失败则标记 `failed` 并继续；锚点 run 失败或 σ²=1e-3 的锚点 KS 异常（例如 >0.5）时暂停提交并诊断。
- **报告**：Markdown 报告包含复现图、与论文的对照表、Gate A/B 状态、manifest 摘要、运行命令、commit hash、环境版本和偏差诊断。
- **依赖**：不新增运行时依赖；分析使用仓库已有的 numpy/matplotlib。不新增自动化测试框架。
- **提交纪律**：最终作业脚本和 `bsub` 命令先给用户确认；未确认前不提交任何作业。

## Testing Decisions

- 本任务不引入自动化测试套件（用户明确选择“不需要测试”）。仓库当前没有测试，也没有既有测试先例。
- 验证以外部可观察行为为准：
  - **Pilot 端到端**：真实调用官方训练入口，检查 CUDA 可用、单次 wall time 可接受、KS 处于合理量级、`density_flow.npy` 形状正确、无 NaN；通过后才提交主批次。
  - **Gate A/B**：在主批次完成后，由分析产物和图检查定性形状、方法排序与最优值量级；这是本任务的验收测试。
  - **分析脚本**：用 pilot 的真实输出验证数组、最优值、图表和对照表；若分析逻辑有误，只修分析脚本并重跑分析，不重训模型。
- 不通过断言内部函数、mock 训练过程或构造合成结果树来测试；这类测试不能证明论文级结果可复现。

## Out of Scope

- sphere 之外的其他流形（torus、hyperboloid、thin spiral、swiss roll、spheroid、SO(2)）及其 latent distribution。
- sphere 的 mixture、unimodal、exponential 等其他潜在分布。
- S¹ 的嵌入维数扫描（D=2,5,10,15,20）与 10-seed 误差棒。
- MNIST digit 1 实验（依赖外部 manifold-flow 实现）。
- 多 seed 误差棒、seed 间方差估计与显著性检验。
- 任何超参数搜索或为对齐论文数值而调参。
- 修改官方 BNAF、损失函数、KS 计算、噪声生成或数据模拟器。
- 配置文件解析器（`-c`）的实现；作业脚本显式传参。
- 单个程序跨多卡并行（NCCL/DataParallel）。
- 与论文逐点数值一致；只要求 Gate A 与 Gate B 的目标。
- 把这次结果扩展到其他研究问题或生产代码。

## Further Notes

- 论文：Horvat & Pfister, “Density estimation on low-dimensional manifolds: an inflation-deflation approach”, arXiv:2105.12152v3。目标设置对应论文 Fig. 5 第 2 行（sphere / correlated）：NID 0.00231、IID 0.01257、FOM 0.01127，最优 NID 密度标注 σ²=0.001。论文原文、逐页图片与文本见 `docs/ref/`。
- 预期现象：KS–σ² 呈 U 形；NID 在较大 σ² 下仍保持低 KS，IID 先退化；σ²→0 时 KS 升高（零测度支撑）；σ²=0 作为对照预期 KS≈1。
- 成本估计：55 次训练；单次 20–30 分钟时约 55–80 GPU-hours；20 个 worker 下主批次约 2–4 小时，pilot 另需约 30–60 分钟。实际耗时以 pilot 测量为准。
- 提交前会把最终脚本与 `bsub` 命令交给用户确认；这是项目级硬性要求。
- 本 spec 只覆盖 phase 1；phase 2 的扩展（其他流形、mixture、多 seed、MNIST）不在本次范围。
