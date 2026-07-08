# Issue tracker：GitHub

本仓库的 issues 与 PRD 在 `assle/MaxWell-CNN` 的 GitHub Issues 中跟踪。所有操作使用 `gh` CLI。

## 约定

- **创建 issue**：`gh issue create --title "..." --body "..."`。多行 body 用 heredoc。
- **读取 issue**：`gh issue view <number> --comments`；需要时用 `jq` 过滤评论与标签。
- **列出 issues**：`gh issue list --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'`；按需加 `--label` 与 `--state` 过滤。
- **评论 issue**：`gh issue comment <number> --body "..."`
- **添加 / 移除标签**：`gh issue edit <number> --add-label "..."` / `--remove-label "..."`
- **关闭**：`gh issue close <number> --comment "..."`

从 `git remote -v` 推断仓库。命令在本 clone 内运行时，`gh` 应能自动解析到对应的 GitHub 仓库。

## 当 skill 说 "publish to the issue tracker" 时

创建一个 GitHub issue。

## 当 skill 说 "fetch the relevant ticket" 时

运行 `gh issue view <number> --comments`。
