# Domain Docs

How engineering skills should consume this repo's domain documentation when exploring the codebase.

## Before exploring, read these

- The repo root **`CONTEXT.md`**, or
- The repo root **`CONTEXT-MAP.md`** if it exists. It points to one `CONTEXT.md` per context; read each file relevant to the current task.
- **`docs/adr/`**. Read ADRs relevant to the area being changed. In multi-context repos, also check `src/<context>/docs/adr/` for context-scoped decisions.

If these files do not exist, continue silently. Do not mark them as missing and do not eagerly suggest creating them. Producer skills, such as `/grill-with-docs`, can create them when project terms or decisions have actually been resolved.

## File structure

Single-context repo:

```text
/
|-- CONTEXT.md
|-- docs/adr/
|   |-- 0001-event-sourced-orders.md
|   `-- 0002-postgres-for-write-model.md
`-- src/
```

Multi-context repo:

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

## Use the glossary's vocabulary

When naming a domain concept in an issue title, refactor proposal, hypothesis, or test name, use the term defined in `CONTEXT.md`. Do not drift to synonyms that the glossary explicitly avoids.

If the concept you need is not in the glossary, treat that as a signal: either the proposed language is not part of the project yet, or the glossary has a real gap to resolve.

## Flag ADR conflicts

If an output conflicts with an existing ADR, call that out explicitly instead of silently overriding it:

> Contradicts ADR-0007 (event-sourced orders), but may be worth reopening because...
