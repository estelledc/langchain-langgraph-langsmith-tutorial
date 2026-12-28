# f01-filesystem-context · 用文件系统卸载长上下文

> 当前状态：`scaffold` — 设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）

评估何时把中间笔记和大段检索原文落盘到受限工作区，而不是全部塞进模型窗口。

- **核心问题**：把中间结果写到文件再按需读取，比直接塞进长 Prompt 到底省了多少成本、召回率有没有下降？
- **前置实验**：[05-context-engineering](../05-context-engineering/README.md)
- **关键产物**：文件系统上下文实验设计（当前为设计草案）
- **覆盖能力**：`filesystem-context`

## 1. 为什么朴素做法会出问题

所有工具输出都直接拼进对话历史，几轮之后上下文飙到几万 Token，既贵又慢，还会因为“中间信息被淹没”导致模型漏掉关键约束；但如果不加限制开放文件读写，又会出现路径穿越（`../../etc/passwd`）或把密钥写到磁盘。

## 2. 输入 → 处理 / 状态 → 输出

输入：超长检索结果或大体积工具输出 + 限定根目录的沙箱工作区
处理：将原文写入隔离目录并返回文件路径与摘要 → 模型按需读取特定行范围 → 最终综合时核对文件引用。
输出：更短的对话上下文，以及可审计的落盘中间笔记。

预期可观察的关键步骤：

```text
write-note → read-note → synthesize
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`docs/adrs/0001-framework-boundaries.md`](../../docs/adrs/0001-framework-boundaries.md)

运行命令：

```bash
uv run pytest tests/security/test_security_boundaries.py
```

**预期现象**：当前为前沿设计实验（尚未接入默认运行时）；可先运行现有安全边界测试，对照理解权限与不可信内容隔离基线。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `path-escape`
- `stale-note`
- `secret-write`

确定性校验断言：

- `sandbox-only`
- `recall-measured`

关联评测集：`frontier-filesystem-candidate`

## 5. 工程代价与取舍

文件卸载能显著降低长任务的 Token 成本，但增加了额外的文件读写轮次、延迟以及目录沙箱安全维护成本；短任务直接放内存上下文更简单。

[返回全部实验目录](../README.md)
