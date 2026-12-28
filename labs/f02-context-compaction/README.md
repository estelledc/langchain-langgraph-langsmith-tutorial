# f02-context-compaction · 上下文压缩策略对比

> 当前状态：`scaffold` — 设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）

对比滑动窗口裁剪（trim）、摘要压缩（summary）和结构化笔记（notes）的信息损失、延迟与成本。

- **核心问题**：压缩上下文省下的 Token，是否抵得过关键约束或数字被摘要丢掉的风险？
- **前置实验**：[f01-filesystem-context](../f01-filesystem-context/README.md)
- **关键产物**：压缩策略对照实验设计（当前为设计草案）
- **覆盖能力**：`context-compaction`

## 1. 为什么朴素做法会出问题

一遇到长对话就无脑调用大模型做“前情提要”，结果把早期用户定下的硬约束（比如“预算不超过 500”或“不要查外部库”）总结没了，还多付了一次摘要模型的调用延迟。

## 2. 输入 → 处理 / 状态 → 输出

输入：超长历史消息流 + 原始任务约束
处理：在相同测试用例上分别应用 trim / summary / 结构化状态抽取，对比压缩前后的约束保留率、最终任务通过率与总 Token 消耗。
输出：成对评测对比表（准确率变化 vs 成本/延迟变化）。

预期可观察的关键步骤：

```text
measure → compact → replay → compare
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`docs/adrs/0004-memory-model.md`](../../docs/adrs/0004-memory-model.md)

运行命令：

```bash
uv run agent-lab eval --suite fast
```

**预期现象**：当前为前沿设计实验；先以 `fast` 评测集作为未压缩基线，后续引入压缩策略时必须保证关键约束用例不回退。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `lost-constraint`
- `stale-summary`
- `hidden-cost`

确定性校验断言：

- `paired-eval`
- `loss-reported`

关联评测集：`frontier-compaction-candidate`

## 5. 工程代价与取舍

压缩能在超长会话里避免触顶和降本，但任何有损压缩都会引入信息丢失风险，硬约束应保存在结构化 State 字段而非依赖文本摘要。

[返回全部实验目录](../README.md)
