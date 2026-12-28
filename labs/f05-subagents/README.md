# f05-subagents · 子 Agent（Subagents）与上下文隔离

> 当前状态：`scaffold` — 设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）

只在需要独立上下文窗口或可测并行加速时引入子 Agent，并拿单 Agent 基线做对照。

- **核心问题**：拆成多个子 Agent 带来的并行收益，是否超过了协调成本和新增的错误面？
- **前置实验**：[f04-deep-agents](../f04-deep-agents/README.md)
- **关键产物**：单/多 Agent 对比实验设计（当前为设计草案）
- **覆盖能力**：`subagent-isolation`, `parallel-work`

## 1. 为什么朴素做法会出问题

把一个本来单 Agent 三步能做完的任务硬拆成“研究员 + 审核员 + 排版员”，结果子 Agent 之间反复传话、互相覆盖修改、重复调同一个搜索工具，成本翻三倍质量反而下降。

## 2. 输入 → 处理 / 状态 → 输出

输入：可自然切分为独立子任务的请求
处理：主 Agent 派发互不重叠的子任务与最小必要上下文 → 各子 Agent 在隔离上下文中独立执行并返回结构化摘要 → 主 Agent 汇总并校验冲突。
输出：合并后的 `RunResult`（需与单 Agent 基线对比耗时、Token 与准确率）。

预期可观察的关键步骤：

```text
delegate → isolate → join
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`docs/adrs/0001-framework-boundaries.md`](../../docs/adrs/0001-framework-boundaries.md)

运行命令：

```bash
uv run agent-lab eval --suite fast
```

**预期现象**：当前为前沿设计实验；先跑通单 Agent / 单图基线评测，只有当单上下文明显塞不下或串行太慢时再引入子 Agent。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `duplicate-work`
- `context-leak`
- `conflicting-output`

确定性校验断言：

- `single-agent-baseline`
- `benefit-measured`

关联评测集：`frontier-subagents-candidate`

## 5. 工程代价与取舍

子 Agent 的真正价值是“隔离脏上下文”和“并行跑独立切片”；代价是父子通信损耗、更难复现的并发轨迹以及冲突合并逻辑。

[返回全部实验目录](../README.md)
