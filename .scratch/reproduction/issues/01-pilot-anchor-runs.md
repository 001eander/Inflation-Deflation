# 01: Pilot：sphere/correlated 三个锚点端到端跑通

**What to build:** 一个可在 LSF 上运行的 4 卡多进程作业（一张卡一个进程），调用官方 σ² 扫描训练入口和官方 FOM 入口，完成 3 个锚点 run：NID@σ²=1e-3、IID@σ²=1e-3、FOM。同时建立静态 run 列表、多卡 worker 启动器和日志/输出目录约定，验证计算节点上的 CUDA、离线 `.venv`、单次 wall time、KS 量级与 `density_flow.npy` 形状。pilot 通过后才允许进入主批次。

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] 作业使用同一节点上的 4 张卡（`span[hosts=1]`、`order[ut]`、排除 gpu09/gpu10），每个 worker 绑定 `CUDA_VISIBLE_DEVICES` 中的一张物理卡，一卡一进程。
- [ ] 3 个锚点 run 都产出 `config.txt`、`checkpoint_best.pt`、`KS_final.npy`、`density_flow.npy`。
- [ ] 每个锚点 run 的 KS 有限、无 NaN；NID/IID 在 1e-3 量级附近，FOM 在 1e-2 量级附近；`density_flow.npy` 形状与官方 KS 网格一致。
- [ ] 记录每个 run 的 wall time；日志写入 `logs/`，结果写入 `outputs/sphere_correlated/`，目录名包含 σ² 与 seed。
- [ ] 计算节点使用 `UV_NO_SYNC=1` 和仓库已有 `.venv`，全程不访问外网。
- [ ] 提交前把最终作业脚本和 `bsub` 命令交给用户确认；未确认不提交。

## Comments

- 2026-12-11: 已实现 pilot 编排：`scripts/run_pilot.sh`（LSF 4 卡作业）、`scripts/run_worker.sh`（一卡一 worker、串行 run、wall time/状态记录）、`scripts/runs/pilot.tsv`（静态锚点列表）、`scripts/check_pilot.py`（产物、CUDA device、KS 量级、density 形状与 wall time 校验）。离线 `DRY_RUN=1` 预演通过。环境检查发现 torch 2.6.0+cu118 只带 sm_37–90 cubin、无 sm_89/PTX，L20 节点 gpu14–18 无法运行该环境；作业 select 在排除 gpu09/gpu10 之外同时排除 gpu14–18（已同步到 spec 与 issue 03）。日志按本 ticket 使用 `logs/`。等待用户确认 `bsub` 后提交；pilot 结果出来后再勾选上方检查项。
