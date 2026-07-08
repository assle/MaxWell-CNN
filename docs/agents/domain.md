# 领域文档（Domain Docs）

engineering skills 在探索代码库时如何消费本仓库的领域文档。

## 探索前先读取

- 仓库根目录的 **`CONTEXT.md`**；或
- 若存在仓库根目录的 **`CONTEXT-MAP.md`**，它指向每个 context 的一个 `CONTEXT.md`；读取与当前任务相关的每个文件。
- **`docs/adr/`**。读取与待改动区域相关的 ADR。多 context 仓库还需检查 `src/<context>/docs/adr/` 中 context 范围的决策。

若这些文件不存在，静默继续。不要把它们标记为缺失，也不要急于建议创建。生产者 skill（如 `/grill-with-docs`）可在项目术语或决策真正被解决时再创建它们。

## 文件结构

单 context 仓库：

```text
/
|-- CONTEXT.md
|-- docs/adr/
|   |-- 0001-event-sourced-orders.md
|   `-- 0002-postgres-for-write-model.md
`-- src/
```

多 context 仓库：

```text
/
|-- CONTEXT-MAP.md
|-- docs/adr/
`-- src/
    |-- ordering/
    |   |-- CONTEXT.md
    |   `-- docs/adr/
    `-- billing/
        |-- CONTEXT.md
        `-- docs/adr/
```

## 使用 glossary 的词汇

在 issue 标题、重构提案、假设或测试名中命名领域概念时，使用 `CONTEXT.md` 中定义的术语。不要漂移到 glossary 明确避免的同义词。

若你需要的概念不在 glossary 中，把它当作一个信号：要么所提议的语言还不属于本项目，要么 glossary 确实存在需要填补的缺口。

## 标记 ADR 冲突

若某个输出与既有 ADR 冲突，明确指出，而不是静默覆盖它：

> 与 ADR-0007（event-sourced orders）冲突，但可能值得重新讨论，因为……
