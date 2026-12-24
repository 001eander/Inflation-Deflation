## Agent skills

### Issue tracker

本仓库的 issue 和 spec 存放在 GitHub `001eander/Inflation-Deflation` 的 Issues 中（使用 `gh` CLI）。详见 `docs/agents/issue-tracker.md`。

### Triage labels

五个 triage 角色使用默认标签字符串（`needs-triage`、`needs-info`、`ready-for-agent`、`ready-for-human`、`wontfix`）。详见 `docs/agents/triage-labels.md`。

### Domain docs

单 context 布局：仓库根目录的 `GLOSSARY.md` 和 `docs/adr/`。详见 `docs/agents/domain.md`。

### 测试与代码检查

- 实现：`image_generation/`，统一入口 `uv run --no-sync python -m image_generation --help`。
- 测试：`tests/image_generation/`。单文件：`uv run --no-sync python -B -m unittest tests.image_generation.<module> -v`；完整套件：`uv run --no-sync python -B -m unittest discover -s tests/image_generation -p 'test_*.py' -v`（预计超过计算约定阈值时提交 LSF）。
- 静态检查：`uv run --no-sync ruff check image_generation tests`、`uv run --no-sync ruff format --check image_generation tests`；ruff 规则固定见 `pyproject.toml`，CI 定义见 `.github/workflows/ci.yml`。

## 输出与日志规范

### 目录布局

```text
logs/
  lsf/                      # LSF 作业级 stdout/stderr
    <job_tag>.out
    <job_tag>.err
  jobs/                     # 每个作业一个目录
    <job_tag>/
      manifest.tsv          # 每个 run 一行：方法、σ²、seed、状态、wall time、host、GPU、run_dir
      w<i>.log              # worker 进度
      w<i>.tsv              # worker 状态表
      w<i>_<run_id>.log     # 官方入口的完整输出
      w<i>_preflight.log    # CUDA preflight
outputs/
  sphere_correlated/        # 正式 baseline 结果
    <dataset>/<latent>/<noise_type>/sig2_<sig2>_seed_<seed>/
      config.txt
      checkpoint_best.pt
      KS_final.npy
      density_flow.npy
      walltime.txt          # 附加审计文件
  diagnostics/              # 诊断结果，不属于 baseline
    <name>/
  analysis/                 # 只读分析产物：数组、图、表、报告
```

### 命名与放置

- `job_tag` 固定为 `${LSB_JOBNAME}_${LSB_JOBID}`，例如 `pilot_anchor_451357`。
- LSF 的 `-oo`/`-eo` 只写 `logs/lsf/`；worker 和 run 日志只写 `logs/jobs/<job_tag>/`。
- 每个 run 的官方产物必须放在 `outputs/sphere_correlated/` 的对应目录，保留 `config.txt`、`checkpoint_best.pt`、`KS_final.npy`、`density_flow.npy`。
- `walltime.txt` 是附加审计文件，记录状态、退出码、wall time、host、GPU。
- 诊断 run 必须写到 `outputs/diagnostics/`，不能写入 `outputs/sphere_correlated/`，避免污染单 seed baseline。
- 分析 CLI 只读 `outputs/`，产物写入 `outputs/analysis/`；不要重新训练。
- 不要把日志写进 `outputs/`，也不要把 checkpoint 写进 `logs/`。

### 查阅顺序

1. `logs/lsf/<job_tag>.out` / `.err`：作业级摘要和错误。
2. `logs/jobs/<job_tag>/manifest.tsv`：每个 run 的状态、wall time、host、GPU、run_dir。
3. `logs/jobs/<job_tag>/w<i>.log`：worker 进度。
4. `logs/jobs/<job_tag>/w<i>_<run_id>.log`：官方入口的完整输出。
5. `outputs/.../<run_dir>`：官方产物和 `walltime.txt`。

pilot 校验：

```bash
uv run python scripts/check_pilot.py --job-tag <job_tag>
```

默认读取 `logs/jobs/` 和 `outputs/sphere_correlated/`。

## 代码规范（审查重点）

- 新模块保持单一职责；超过约 1,000 行先评估拆分。
- 多个命令共用的逻辑提取到共享模块，不在多个 `commands/` 中复制同一 helper。
- 仅测试使用的 fake/mock 提取器放在 `tests/`，生产包不暴露测试入口。
- 修改产物 schema、协议或清单字段时，同步更新校验/审计入口与回归测试。
- 新增实验入口、测试入口或结果报告时，在 `AGENTS.md` 或对应 docs 中补导航指针。

## Git 规范

- 允许直接在 `main` 分支上提交，不要求新建分支或开 PR。
- commit message 使用 [Conventional Commits](https://www.conventionalcommits.org/) 格式，描述用中文，例如：
  - `feat: 增加球面数据集的相关性实验`
  - `fix: 修复 BNAF 训练中的维度错误`
  - `docs: 更新集群提交说明`
  - `refactor: 拆分 main.py 的数据加载逻辑`
- 常用 type：`feat`、`fix`、`docs`、`refactor`、`test`、`chore`。需要时加 scope，如 `fix(datasets): ...`。
- 一次提交只做一件事，避免把无关改动混进同一个 commit。
