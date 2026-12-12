# Issue tracker：本地 Markdown

本仓库的 issue 和 spec 以 Markdown 文件形式存放在 `.scratch/` 下。

## 约定

- 每个 feature 一个目录：`.scratch/<feature-slug>/`
- spec 为 `.scratch/<feature-slug>/spec.md`
- 实现类 issue 每个 ticket 一个文件：`.scratch/<feature-slug>/issues/<NN>-<slug>.md`，从 `01` 开始编号，禁止把所有 ticket 合并到一个文件
- triage 状态记录在每个 issue 文件顶部的 `Status:` 行（角色字符串见 `triage-labels.md`）
- 评论和对话历史追加到文件底部的 `## Comments` 标题下

## 状态

`Status:` 行除 triage 角色外，还使用终态 `close`：ticket 已关闭，不再领取或执行。关闭原因和结论留在 `## Comments` / `## Findings` 中。

## 当技能要求「发布到 issue tracker」

在 `.scratch/<feature-slug>/` 下新建文件（必要时创建目录）。

## 当技能要求「获取对应 ticket」

读取指定路径的文件。用户通常会直接给出路径或 issue 编号。

## Wayfinding 操作

供 `/wayfinder` 使用。**map** 是一个文件，每个 ticket 对应一个 **child** 文件。

- **Map**：`.scratch/<effort>/map.md`（包含 Notes / Decisions-so-far / Fog 正文）。
- **Child ticket**：`.scratch/<effort>/issues/NN-<slug>.md`，从 `01` 开始编号，正文写问题。`Type:` 行记录 ticket 类型（`research`/`prototype`/`grilling`/`task`）；`Status:` 行记录 `claimed`/`resolved`。
- **Blocking**：文件顶部附近的 `Blocked by: NN, NN` 行。当该行列出的文件全部为 `resolved` 时，ticket 解除阻塞。
- **Frontier**：扫描 `.scratch/<effort>/issues/` 中处于 open、未被阻塞且未被认领的文件；编号最小者优先。
- **Claim**：开始工作前，设置 `Status: claimed` 并保存。
- **Resolve**：在 `## Answer` 标题下追加答案，设置 `Status: resolved`，然后把上下文指针（要点 + 链接）追加到 `map.md` 的 Decisions-so-far 中。
