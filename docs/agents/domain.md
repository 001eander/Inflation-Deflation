# 领域文档

工程技能在探索代码库时应如何读取本仓库的领域文档。

本仓库为单 context：根目录只有一个 glossary 和一个 ADR 目录。

## 探索之前先读

- 仓库根目录的 **`GLOSSARY.md`**
- **`docs/adr/`**：阅读与你即将改动的区域相关的 ADR

如果这些文件不存在，**静默继续**。不要指出其缺失，也不要主动建议创建。`/domain-modeling` 技能（可通过 `/grill-with-docs` 和 `/improve-codebase-architecture` 到达）会在术语或决策真正确定时按需创建。

## 文件结构

```
/
├── GLOSSARY.md
├── docs/adr/
│   ├── 0001-<decision>.md
│   └── 0002-<decision>.md
└── <source dirs>
```

## 使用 glossary 的词汇

当输出中需要命名某个领域概念时（issue 标题、重构提案、假设、测试名称），使用 `GLOSSARY.md` 中定义的术语。不要漂移到 glossary 明确避免的同义词。

如果需要使用的概念尚未出现在 glossary 中，这是一个信号：要么你在发明项目不使用的语言（重新考虑），要么确实存在空白（记录给 `/domain-modeling`）。

## 标出 ADR 冲突

如果输出与现有 ADR 矛盾，明确指出来，而不是悄悄覆盖：

> _与 ADR-0007（event-sourced orders）矛盾，但值得重新讨论，因为……_
