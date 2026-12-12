# 01: Pilot：sphere/correlated 三个锚点端到端跑通

**What to build:** 一个可在 LSF 上运行的 4 卡多进程作业（一张卡一个进程），调用官方 σ² 扫描训练入口和官方 FOM 入口，完成 3 个锚点 run：NID@σ²=1e-3、IID@σ²=1e-3、FOM。同时建立静态 run 列表、多卡 worker 启动器和日志/输出目录约定，验证计算节点上的 CUDA、离线 `.venv`、单次 wall time、KS 量级与 `density_flow.npy` 形状。pilot 通过后才允许进入主批次。

**Blocked by:** None (can start immediately)

**Status:** close

- [ ] 作业使用同一节点上的 4 张卡（`span[hosts=1]`、`order[ut]`、排除 gpu09/gpu10），每个 worker 绑定 `CUDA_VISIBLE_DEVICES` 中的一张物理卡，一卡一进程。
- [ ] 3 个锚点 run 都产出 `config.txt`、`checkpoint_best.pt`、`KS_final.npy`、`density_flow.npy`。
- [ ] 每个锚点 run 的 KS 有限、无 NaN；NID/IID 在 1e-3 量级附近，FOM 在 1e-2 量级附近；`density_flow.npy` 形状与官方 KS 网格一致。
- [ ] 记录每个 run 的 wall time；日志写入 `logs/`，结果写入 `outputs/sphere_correlated/`，目录名包含 σ² 与 seed。
- [ ] 计算节点使用 `UV_NO_SYNC=1` 和仓库已有 `.venv`，全程不访问外网。
- [ ] 提交前把最终作业脚本和 `bsub` 命令交给用户确认；未确认不提交。

## Comments

- 2026-12-11: 已实现 pilot 编排：`scripts/run_pilot.sh`（LSF 4 卡作业）、`scripts/run_worker.sh`（一卡一 worker、串行 run、wall time/状态记录）、`scripts/runs/pilot.tsv`（静态锚点列表）、`scripts/check_pilot.py`（产物、CUDA device、KS 量级、density 形状与 wall time 校验）。离线 `DRY_RUN=1` 预演通过。环境检查发现 torch 2.6.0+cu118 只带 sm_37–90 cubin、无 sm_89/PTX，L20 节点 gpu14–18 无法运行该环境；作业 select 在排除 gpu09/gpu10 之外同时排除 gpu14–18（已同步到 spec 与 issue 03）。日志按本 ticket 使用 `logs/`。等待用户确认 `bsub` 后提交；pilot 结果出来后再勾选上方检查项。
- 2026-12-11 21:14: pilot 作业 451357 在 gpu05 完成（4×V100S，745 s）。三个 run 的 `config.txt`、`checkpoint_best.pt`、`KS_final.npy`、`density_flow.npy` 全部存在；`density_flow.npy` 形状为 `(500, 500)`；KS 有限。wall time：NID 738 s、IID 649 s、FOM 663 s。KS：NID@1e-3 = 0.0166626、IID@1e-3 = 0.0304955、FOM = 0.0117478。
- 2026-12-11: 核对论文 Fig. 5 第 2 行原表（600 DPI）：NID 0.00231、IID **0.01257**、FOM 0.01127。spec 与 issue 04 中的 IID 0.00261 是笔误，已更正为 0.01257；`check_pilot.py` 的 IID 期望量级也改为 1e-2。按更正后的门槛，IID 0.0305（论文 2.4×）和 FOM 0.01175（论文 1.04×）在量级内，NID 0.0167（论文 7.2×）仍异常。
- 2026-12-11: 基础设施验证通过（CUDA preflight 4/4、离线 `.venv`、一卡一 worker、产物与 wall time）。但 NID 锚点 KS 明显高于论文，pilot 未通过；暂停主批次，待诊断 seed 方差、`checkpoint_best` 选择或最优 σ² 位置。
- 2026-12-11 23:16: 诊断作业 451371 完成（gpu05，4×V100S，866 s）。NID KS：1e-3 seed0 = 0.020298、seed1 = 0.019026、seed2 = 0.016663；5e-3 seed2 = 0.015631；1e-2 seed2 = 0.014319。现有 NID@1e-3 seed2 的 `checkpoint_best.pt`（step 43465）KS = 0.016663，`checkpoint.pt`（step 45245）KS = 0.016744。结论：seed 方差小、`checkpoint_best` 选择不是原因、把 σ² 从 1e-3 提高到 1e-2 也只降到 0.0143；NID 偏差是系统性的，不是单 seed 或单点异常。FOM 仍与论文一致。待决定：继续主批次以取得完整曲线，或先做环境级诊断（例如换 PyTorch/BNAF 版本）。

- 2026-12-12: 复用 451357 的 NID 最佳权重做积分对照。官方 500×500 网格的 KS 下界约为 0.008017，同分辨率中点网格实测 0.002521。详见下方积分诊断。未重训，未覆盖官方结果，pilot 仍未通过。
- 2026-12-12: 按维护者决定将本 ticket 标记为 `close`。pilot 基础设施与积分诊断结论见上方 Findings。

## Findings

### Pilot 451357（gpu05，4×V100S，745 s）

- 基础设施全部通过：4/4 CUDA preflight（V100S, sm_70）、离线 `.venv`、一卡一 worker、三个 run 的官方产物齐全、`density_flow.npy` 形状为 `(500, 500)`、KS 有限。
- wall time：NID 738 s、IID 649 s、FOM 663 s。
- KS：NID@1e-3 = 0.0166626、IID@1e-3 = 0.0304955、FOM = 0.0117478。
- 对照论文 Fig. 5 第 2 行原表（600 DPI 核对）：NID 0.00231、IID 0.01257、FOM 0.01127。FOM 为 1.04×，IID 为 2.4×，NID 为 7.2×。
- 按 ticket 的 NID 1e-3 量级门槛，`check_pilot.py` 判 NID FAIL；IID/FOM 按更正后的门槛 PASS。

### Diagnostic 451371（gpu05，4×V100S，866 s）

- NID@1e-3 seed 0/1/2 = 0.020298 / 0.019026 / 0.016663。
- NID@5e-3 seed 2 = 0.015631；NID@1e-2 seed 2 = 0.014319。
- best checkpoint（step 43465）= 0.016663；final checkpoint（step 45245）= 0.016744。
- 结论：seed 方差小；`checkpoint_best` 选择不是原因；最优 σ² 不解释 7× 差异；NID 偏差是系统性的。FOM 仍与论文一致。

### 2026-12-12 球面 KS 积分诊断

**官方网格对两极的处理解释了本次 NID 偏差的主要部分。** 复用 pilot 451357 的 NID 权重（σ² = 0.001，seed 2，`checkpoint_best.pt`，记录步数 43465），同为 500×500 时，改用中点采样后 KS 从 0.016663 降至 0.002521，较 [Fig. 5 第 2 行](../../../docs/ref/img/page-018.png) 的 0.00231 高约 9%。

#### 官方 KS 的下界

1. [球面网格](../../../datasets/sphere_simulator.py#L338) 包含 θ = 0 和 π 两极。correlated 目标密度在两极非零。[NID/IID 评估](../../../main_cluster.py#L170) 将模型密度乘以 |sin θ|，因此只要模型输出有限，北极一整列的估计值就为零。
2. [四方向 KS 的第三种切片](../../../main_cluster.py#L113) 在 i = 0、j = 1 时单独取出 `diff[:, :1]`。矩形求和给该列完整的步长权重，因此 **KS ≥ Δθ Δφ Σᵢ πᵤ(0, φᵢ) ≈ 0.008016715**，其中 Δθ = π/499，Δφ = 2π/499。其他列拟合得再好也无法抵消这个切片的误差。
3. 本次最大误差出现在 `diff[:464, 0:]`，带符号积分为 −0.01666257，其中两极列合计 −0.01598886，约占该切片净误差的 96%。该贡献随切片改变，不能作为固定修正量从其他 run 的 KS 中扣除。

#### 相同权重的中点积分对照

将两个角度区间各等分为 n 段，在每段中点重新推理。保留完整角域、deflation 系数和四方向 KS，不对密度重新归一化。

| 采样方式 | 网格 | 目标密度积分 | 估计密度积分 | KS |
|---|---|---:|---:|---:|
| 官方端点 | 500×500 | 1.008705 | 0.992302 | 0.016663 |
| 中点诊断 | 100×100 | 1.000000 | 0.996629 | 0.003685 |
| 中点诊断 | 250×250 | 1.000000 | 1.001805 | 0.003460 |
| 中点诊断 | 500×500 | 1.000000 | 1.001047 | 0.002521 |

中点对照使用 CPU 推理。在官方网格随机抽取 1,000 个点交叉检查，CPU 估计密度与 GPU 保存数组的最大绝对差为 7.9×10⁻⁷。中点结果随分辨率变化，目前无法确认论文作者实际使用的积分网格。复算代码见本地分析产物 `outputs/analysis/pilot_451357_ks.md`（未纳入 Git）。

#### 论文对照口径

- [Fig. 9 第 2 行](../../../docs/ref/img/page-032.png) 标注 NID 最优 σ² = 1e-3，IID 最优 σ² = 5e-5。pilot 的 IID 使用 1e-3，方差为论文最优点的 20 倍。此前记录的 2.4× 仅是与最优值的比值，不能解释为同一 σ² 下的差距。
- [官方汇总脚本](../../../plotting/collect_KS_stats.py#L76) 对 NID 和 IID 分别跨 σ² 和 seed 取单次最小值，曲线才按 σ² 汇总均值和标准差。pilot 只用 seed 2。
- [FOM](../../../main_fom.py#L164) 直接在潜空间估计密度，不受上述北极列下界约束。[官方绘图脚本](../../../plotting/latent_density_all_in_two.py#L422) 读取 FOM seed 11，pilot 使用 seed 2。

### 结论与影响

- pilot 的基础设施检查通过，但 NID 量级门槛未通过；按 spec 暂停主批次。
- 本地 `main_cluster.py`、`main_fom.py`、`datasets/sphere_simulator.py`、`models/BNAF.py` 与上游 `chrvt/Inflation-Deflation` 语义一致（AST 对比，排除 import 顺序与格式化差异）；偏差不是本地代码改动导致。
- spec 的 IID 目标 0.00261 是笔误，论文原表为 0.01257；已更正 spec 与 issue 04，`check_pilot.py` 的 IID 期望量级改为 1e-2。
- 官方网格的下界高于 NID 的 Gate B 上限 0.00462（论文值的 2 倍）。换 seed、换 PyTorch 版本或增加训练步数均无法消除该下界。pilot 检查器的上限为 0.01，高于该下界，本次实测值仍超限。
- 建议保留官方 KS，另列统一网格的中点诊断值，并补跑 IID@σ²=5e-5 做同点比较。尚未提交新作业，也未用诊断值替代验收结果。
- 仓库 `AGENTS.md` 的输出/日志规范已落地（commit `44578b7`）：脚本与既有 pilot/诊断日志均已迁移到 `logs/lsf/` 与 `logs/jobs/<job_tag>/`；`check_pilot.py --job-tag pilot_anchor_451357` 已在新布局下复跑，结果一致。
