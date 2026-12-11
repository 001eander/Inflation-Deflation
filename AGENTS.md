## Agent skills

### Issue tracker

本仓库的 issue 和 spec 以 Markdown 文件形式存放在 `.scratch/<feature>/` 下。详见 `docs/agents/issue-tracker.md`。

### Triage labels

五个 triage 角色使用默认标签字符串（`needs-triage`、`needs-info`、`ready-for-agent`、`ready-for-human`、`wontfix`）。详见 `docs/agents/triage-labels.md`。

### Domain docs

单 context 布局：仓库根目录的 `GLOSSARY.md` 和 `docs/adr/`。详见 `docs/agents/domain.md`。

## Git 规范

- 允许直接在 `main` 分支上提交，不要求新建分支或开 PR。
- commit message 使用 [Conventional Commits](https://www.conventionalcommits.org/) 格式，描述用中文，例如：
  - `feat: 增加球面数据集的相关性实验`
  - `fix: 修复 BNAF 训练中的维度错误`
  - `docs: 更新集群提交说明`
  - `refactor: 拆分 main.py 的数据加载逻辑`
- 常用 type：`feat`、`fix`、`docs`、`refactor`、`test`、`chore`。需要时加 scope，如 `fix(datasets): ...`。
- 一次提交只做一件事，避免把无关改动混进同一个 commit。
