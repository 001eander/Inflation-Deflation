# 03: 主批次：5 作业 × 4 卡完成剩余 52 个 run

**What to build:** 把剩余 52 个 NID/IID run 扁平化后切成 5 块，由 5 个并发 LSF 作业执行；每个作业申请同一节点上的 4 张卡，作业内每张卡一个 worker 串行执行分配到的 2–3 个 run。correlated 的 NID/IID run 排在列表前部；逐个提交以保证同时最多 1 个 pending；4 卡无法放置时降级为 2 卡。单 run 失败时同 seed 重跑一次，仍失败则标记 `failed` 并继续；锚点异常时暂停并诊断。

**Blocked by:** 01

**Status:** close

- [x] 剩余 52 个 NID/IID run 全部被尝试；每个 run 要么有完整产物，要么经一次同 seed 重跑后仍失败并标记 `failed`。
- [x] 使用 5 个并发 LSF 作业，每个作业 4 张同节点 GPU；4 卡无法放置时降级为 2 卡；任意时刻并发 ≤5、pending ≤1。
- [x] correlated 的 NID/IID run 排在队列前部；每个 worker 串行执行分配到的 2–3 个 run。
- [x] 每个作业/worker 的日志写入 `logs/`；结果写入 `outputs/sphere_correlated/`，目录名包含 σ² 与 seed。
- [x] 锚点 run 失败，或 σ²=1e-3 的锚点 KS 异常（例如 >0.5）时，暂停提交并把诊断写入记录。
- [x] 产出覆盖全部已完成 run 的 manifest（σ²、方法、状态、耗时、主机、GPU、KS）。

## Comments

- 2026-12-11: 主批次应沿用 pilot 的节点过滤：除 gpu09/gpu10 外还需排除 L20 节点 gpu14–18（torch 2.6.0+cu118 无 sm_89 cubin/PTX）。可复用 `scripts/run_worker.sh` 与静态 run 列表格式。
- 2026-12-12：**每个成功 run 都要检查并保留 `checkpoint_best.pt`**，包括 pilot 的 3 个锚点和主批次的 52 个 run。官方入口已自动保存最佳权重，无需修改训练代码。归档时将其与 `config.txt`、`KS_final.npy`、`density_flow.npy` 一起保留在原 run 目录。后续 [Issue 02](02-analysis-cli.md) 需要逐个加载权重做中点积分重评，不能只留下数组或只保留官方 KS 最优的模型。
- 2026-12-12：已实现主批次编排：
  - `scripts/runs/main_batch.tsv`：52 个 run，NID 在前、IID 在后，全部 sphere/correlated；按 11/11/10/10/10 切成 5 个 chunk。
  - `scripts/run_main_batch.sh`：LSF 作业脚本，按 `MAIN_BATCH_CHUNK` 过滤静态列表，每卡一个 worker，写 `manifest.tsv`（含 attempts、wall time、host、GPU、KS、chunk、job_tag）和 `summary.txt`。
  - `scripts/run_worker.sh`：新增“同 seed 重试一次”。失败定义为退出码非 0、缺官方产物、`config.txt` 未记录 CUDA、KS 非有限或 `density_flow.npy` 含 NaN/Inf。失败首次尝试的官方产物和 `walltime.txt` 移到 `<run_dir>/attempt1_failed/`，第二次仍失败则记 `failed` 并继续；跳过逻辑也要求产物通过同一套校验。
  - `scripts/check_anchors.py`：提交前检查 3 个 pilot 锚点；产物缺失、KS 非有限或 σ²=1e-3 锚点 KS ≥0.5 时写诊断并暂停提交。
  - `scripts/submit_main_batch.sh`：登录节点编排，顺序提交、pending ≤1、按 slot 预算等待容量、4 卡无法放置时降级 2 卡、作业级 manifest 不完整时重提一次、最后汇总 manifest 和 `summary.md`；支持从 `SUBMIT_DIR/state.tsv` 恢复。
  - `scripts/summarize_main_batch.py`：校验 52 个 run 是否全部覆盖，输出状态计数、重试数、wall time、各方法 KS 最小值和失败 run 表。
- 2026-12-12：**配额实际是 5 个 job slot，不是 5 个作业。** `busers` 显示 `MAX=5`，`-n 4` 的 4 卡作业 `NREQ_SLOT=4`；两个 4 卡作业会触发 “The user has reached his/her job slot limit”。探针作业 451407（`-n 1` + `-gpu num=4`，gpu11）验证：`NREQ_SLOT=1`、`CUDA_VISIBLE_DEVICES=0,1,2,3`、`torch.cuda.device_count()=4`。因此 5 个作业 × 4 卡可以并发，但每个作业必须用 `-n 1`；主批次脚本已按此设置，编排脚本用 `JOB_SLOTS=1` 运行，并按 `bjobs -o nreq_slot` 统计 slot 用量。
- 2026-12-12：离线演练时假 LSF 命令因缺少执行权限被 bash 跳过，回退到真实 `bsub`，误提交了 451399（chunk 1，4 卡，`-n 4`）和 451401（chunk 2，2 卡）。经维护者确认保留 451399、取消 451401；没有其他作业被提交。451399 已在 gpu05 正常训练 chunk 1，首个 run `main_nid_sig2_0` 完成（658 s，KS=1.0087，符合 σ²=0 对照预期）。这次事故说明：用 PATH 注入假命令做演练不可靠，后续验证应使用显式可执行的 wrapper 或完全不碰真实 bsub。当前由 `logs/jobs/main_batch_submit_20261212_142631/` 的编排进程接管 451399，并以 `JOB_SLOTS=1` 提交 chunk 2–5；chunk 2 已在 gpu11 运行（451408，1 slot + 4 卡）。
- 2026-12-12 15:28：**主批次完成，52/52 run 状态 `ok`，0 次重试、0 个 `failed`。** 作业与主机：chunk 1 = 451399（gpu05，`-n 4`），chunk 2 = 451408（gpu11，`-n 1`），chunk 3 = 451414（gpu01，`-n 1`），chunk 4 = 451415（gpu05，`-n 1`），chunk 5 = 451416（gpu08，`-n 1`）；均为同节点 4 卡、每卡一个 worker、每 worker 2–3 个 run。整批从 14:13 到 15:28，约 75 分钟；单 run wall time 中位数 648 s、最大 808 s，合计 9.49 GPU-hours。1-slot 作业的运行时间与 4-slot 的 chunk 1 一致（中位数 608–660 s），`-n 1` 没有明显性能损失。由于误提交的 451399 使用 `-n 4` 占满 4 个 slot，chunk 1 运行期间只能再并发 1 个 chunk；chunk 1 结束后 chunk 2–5 以 4 个 1-slot + 4 卡作业并发。探针 451407 已验证 5 个 1-slot + 4 卡作业可以同时容纳在 5-slot 配额内。
  - manifest：`logs/jobs/main_batch_submit_20261212_142631/manifest.tsv`（52 行）；汇总：同目录 `summary.md`。逐 run 校验通过：4 个官方产物非空、KS 与 manifest 一致、`density_flow.npy` 为 `(500, 500)` 且有限、`config.txt` 记录 CUDA、`walltime.txt` 状态 `ok`；结果树共 55 个目录（52 主批次 + 3 pilot 锚点），锚点 KS 未变（NID 0.0166626、IID 0.0304955、FOM 0.0117478）。
  - **关键 KS 发现**：官方 500×500 端点网格上，NID 最小值为 **0.00801671（σ²=0.5）**，正好等于 Issue 01 推导的极点列下界 ≈0.008016715；IID 最小值为 **0.0208471（σ²=1e-4）**。大 σ² 区间 NID 明显优于 IID（σ²=0.1: 0.0182 vs 0.1908；σ²=0.5: 0.0080 vs 0.2655；σ²=1: 0.1271 vs 0.2803）；σ²=0 两者均为 1.0087。NID 官方曲线被网格下界钉住，无法达到论文的 0.00231，这与 Issue 01 的诊断一致；Issue 04 应继续把官方 KS 与中点重评分开汇总。
  - 代码与运行约定已落地：`scripts/runs/main_batch.tsv`、`scripts/run_main_batch.sh`、`scripts/run_worker.sh`（同 seed 重试与产物校验）、`scripts/submit_main_batch.sh`（slot 感知、顺序提交、pending ≤1、4→2 卡降级、锚点暂停、状态恢复、manifest 汇总）、`scripts/check_anchors.py`、`scripts/summarize_main_batch.py`、`scripts/probe_slots.sh`（`-n 1` + 4 卡探针）。
