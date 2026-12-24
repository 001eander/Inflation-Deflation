# Issue tracker：GitHub

本仓库的 issue 和 spec 存放在 GitHub 仓库 `001eander/Inflation-Deflation` 的 Issues 中。
所有操作使用 `gh` CLI，并显式指定 `-R 001eander/Inflation-Deflation`：当前 clone 同时配置了
`origin`（fork）和 `upstream`（`chrvt/Inflation-Deflation`），`gh` 可能解析到没有写权限的 upstream。

推荐先在本 clone 执行一次 `gh repo set-default 001eander/Inflation-Deflation`，之后可以省略 `-R`。

## 约定

- **创建 issue**：`gh issue create -R 001eander/Inflation-Deflation --title "..." --body "..."`。
  多行正文用 heredoc 或 `--body-file`。
- **读取 issue**：`gh issue view <number> -R 001eander/Inflation-Deflation --json number,title,body,labels,comments`。
- **列出 issue**：`gh issue list -R 001eander/Inflation-Deflation --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'`，
  配合 `--label` 和 `--state` 过滤。
- **设为 sub-issue**：`gh issue create --parent <parent> ...`，或事后
  `gh issue edit <parent> --add-sub-issue <child>`（`gh` 2.94+）。旧版本可用
  `gh api --method POST repos/<owner>/<repo>/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>`
  （数据库 id，见 **Blocking**）。不支持 sub-issue 时，在子 issue 正文顶部写 `Part of #<parent>`。
- **评论**：`gh issue comment <number> -R 001eander/Inflation-Deflation --body "..."`。
- **加/移标签**：`gh issue edit <number> -R 001eander/Inflation-Deflation --add-label "..."` /
  `--remove-label "..."`。
- **关闭**：`gh issue close <number> -R 001eander/Inflation-Deflation --comment "..."`。

## 外部写操作与 PR 续接

- 关闭 issue、创建/编辑/合并 PR、推送分支属于外部写操作。`/implement-spec` 等流程开始前先向用户确认是否授权完成与关闭 tickets；获得明确授权后再执行 `gh issue close`。
- 创建 PR 前先查看现有 open PR：`gh pr list -R 001eander/Inflation-Deflation --state open --json number,title,headRefName,baseRefName,isDraft`。若有同功能草稿 PR，继续向该 PR 的 head 分支提交并更新 body/ready 状态，不另开重复 PR；继续前用 `gh pr view <n> --json headRefName,baseRefName` 确认分支。

## PR 作为 triage 入口

**PR 作为请求入口：否。**（若本仓库把外部 PR 当作 feature request，改为 `yes`；`/triage` 会读取该开关。）

设为 `yes` 时，PR 使用与 issue 相同的标签和状态，命令换成 `gh pr` 对应项：

- **读取 PR**：`gh pr view <number> --comments`，diff 用 `gh pr diff <number>`。
- **列出待 triage 的外部 PR**：
  `gh api --paginate 'repos/001eander/Inflation-Deflation/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, author_association, labels: [.labels[].name]}'`。
- **评论 / 标签 / 关闭**：`gh pr comment`、`gh pr edit --add-label`/`--remove-label`、`gh pr close`。

GitHub 的 issue 和 PR 共用编号空间，裸 `#42` 可能指向任意一种：先用 `gh pr view 42` 解析，
失败再回退到 `gh issue view 42`。

## 当技能要求「发布到 issue tracker」

创建一个 GitHub issue。

## 当技能要求「获取对应 ticket」

按上面的 **读取 issue** 操作。

## Wayfinding 操作

供 `/wayfinder` 使用。**map** 是一个 issue，每个 ticket 是它的 **child** issue。

- **Map**：单个带 `wayfinder:map` 标签的 issue，正文包含 Notes / Decisions-so-far / Fog。
  `gh issue create --label wayfinder:map -R 001eander/Inflation-Deflation`。
- **Child ticket**：作为 map 的 GitHub sub-issue 关联（见 **设为 sub-issue**）。不支持 sub-issue 时，
  在 map 正文加 task list，并在 child 正文顶部写 `Part of #<map>`。标签：
  `wayfinder:<type>`（`research`/`prototype`/`grilling`/`task`）。认领后指派给执行者。
- **Blocking**：使用 GitHub 原生 issue 依赖，这是默认且 UI 可见的表示。添加边：
  `gh api --method POST repos/001eander/Inflation-Deflation/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`，
  其中 `<blocker-db-id>` 是 blocker 的数字**数据库 id**
  （`gh api repos/001eander/Inflation-Deflation/issues/<n> --jq .id`，不是 `#number`，也不是 `node_id`）。
  GitHub 通过 `issue_dependencies_summary.blocked_by`（仅统计未关闭的 blocker，是实时门槛）报告状态。
  不支持依赖时，回退到在 child 正文顶部写 `Blocked by: #<n>, #<n>`。所有 blocker 关闭后 ticket 解除阻塞。
- **Frontier 查询**：列出 map 的未关闭 children（`gh issue list --state open`，限定 map 的
  sub-issues / task list），排除有未关闭 blocker（`issue_dependencies_summary.blocked_by > 0`，
  或 `Blocked by` 行中有未关闭 issue）或有 assignee 的项；按 map 中的顺序取第一个。
- **Claim**：`gh issue edit <n> -R 001eander/Inflation-Deflation --add-assignee @me`，这是会话的第一次写入。
- **Resolve**：`gh issue comment <n> --body "<answer>"`，然后 `gh issue close <n>`，
  最后把上下文指针（要点 + 链接）追加到 map 的 Decisions-so-far。
