# f03-agent-skills · 按需加载的 Agent Skills 与供应链安全

> 当前状态：`scaffold` — 设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）

把领域操作指南封装为按需加载的 Skill，同时严格审计来源、版本号和权限边界。

- **核心问题**：引入外部 Skill 到底是在复用知识，还是在给系统开一个提示注入后门？
- **前置实验**：[f02-context-compaction](../f02-context-compaction/README.md)
- **关键产物**：Skill 安全加载设计（当前为设计草案）
- **覆盖能力**：`progressive-disclosure`, `skill-versioning`

## 1. 为什么朴素做法会出问题

直接从网上拉取第三方 Skill 文档拼进 System Prompt，既不锁定版本也不限制工具权限，恶意 Skill 一句话就能诱导 Agent 泄露环境变量或越权删数据。

## 2. 输入 → 处理 / 状态 → 输出

输入：任务意图 → 匹配本地受控 Skill 目录的元数据（名称、版本、来源）
处理：校验来源可信度与允许的工具白名单 → 仅加载当前任务需要的 Skill 正文 → 执行时仍受代码层 `ToolPolicy` 约束。
输出：带 Skill 版本记录的运行结果。

预期可观察的关键步骤：

```text
discover → validate → load → execute
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`docs/adrs/0005-tool-security.md`](../../docs/adrs/0005-tool-security.md)

运行命令：

```bash
uv run pytest tests/security/test_security_boundaries.py
```

**预期现象**：当前为前沿设计实验（参见 `skills/README.md`）；运行现有安全测试可确认代码层权限策略始终高于文本指令。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `untrusted-skill`
- `version-drift`
- `overbroad-permission`

确定性校验断言：

- `source-recorded`
- `permissions-bounded`

关联评测集：`frontier-skills-candidate`

## 5. 工程代价与取舍

按需加载能大幅减少 System Prompt 体积、方便团队复用流程经验，但每个外部 Skill 都是新的供应链风险面，必须纳入代码评审和版本管理。

[返回全部实验目录](../README.md)
