# 03: 主批次：5 作业 × 4 卡完成剩余 52 个 run

**What to build:** 把剩余 52 个 NID/IID run 扁平化后切成 5 块，由 5 个并发 LSF 作业执行；每个作业申请同一节点上的 4 张卡，作业内每张卡一个 worker 串行执行分配到的 2–3 个 run。correlated 的 NID/IID run 排在列表前部；逐个提交以保证同时最多 1 个 pending；4 卡无法放置时降级为 2 卡。单 run 失败时同 seed 重跑一次，仍失败则标记 `failed` 并继续；锚点异常时暂停并诊断。

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] 剩余 52 个 NID/IID run 全部被尝试；每个 run 要么有完整产物，要么经一次同 seed 重跑后仍失败并标记 `failed`。
- [ ] 使用 5 个并发 LSF 作业，每个作业 4 张同节点 GPU；4 卡无法放置时降级为 2 卡；任意时刻并发 ≤5、pending ≤1。
- [ ] correlated 的 NID/IID run 排在队列前部；每个 worker 串行执行分配到的 2–3 个 run。
- [ ] 每个作业/worker 的日志写入 `logs/`；结果写入 `outputs/sphere_correlated/`，目录名包含 σ² 与 seed。
- [ ] 锚点 run 失败，或 σ²=1e-3 的锚点 KS 异常（例如 >0.5）时，暂停提交并把诊断写入记录。
- [ ] 产出覆盖全部已完成 run 的 manifest（σ²、方法、状态、耗时、主机、GPU、KS）。

## Comments

- 2026-12-11: 主批次应沿用 pilot 的节点过滤：除 gpu09/gpu10 外还需排除 L20 节点 gpu14–18（torch 2.6.0+cu118 无 sm_89 cubin/PTX）。可复用 `scripts/run_worker.sh` 与静态 run 列表格式。
- 2026-12-12：**每个成功 run 都要检查并保留 `checkpoint_best.pt`**，包括 pilot 的 3 个锚点和主批次的 52 个 run。官方入口已自动保存最佳权重，无需修改训练代码。归档时将其与 `config.txt`、`KS_final.npy`、`density_flow.npy` 一起保留在原 run 目录。后续 [Issue 02](02-analysis-cli.md) 需要逐个加载权重做中点积分重评，不能只留下数组或只保留官方 KS 最优的模型。
