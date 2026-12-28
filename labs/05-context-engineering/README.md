# 05-context-engineering · 上下文隔离与敏感信息边界

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

严格区分单次调用的 RunContext、会话状态（State）与跨会话存储（Store），防止密钥和不可信文本污染上下文。

- **核心问题**：哪些数据应该送进模型上下文，哪些只能留在代码运行时里？
- **前置实验**：[04-middleware-budget](../04-middleware-budget/README.md)
- **关键产物**：RunContext 与安全证据过滤
- **覆盖能力**：`runtime-context`, `state-boundary`, `secret-isolation`

## 1. 为什么朴素做法会出问题

把 API Key、用户权限列表或数据库连接直接塞进 Graph State 字典里，Checkpointer 一序列化就会把敏感凭证写进数据库或日志；或者把包含提示注入的搜索结果原封不动塞进 Prompt。

## 2. 输入 → 处理 / 状态 → 输出

输入：不可序列化的 `RunContext(user_id, permissions, tenant_id, secrets)` + 可序列化的 `ResearchGraphState`
处理：LangGraph 通过 `context_schema=RunContext` 注入运行时上下文，节点内用 `runtime.context.permissions` 鉴权而不写入 State；`safe_evidence()` 在证据进入回答生成前拦截含注入指令的条目。
输出：干净且可安全持久化的状态快照，以及去除明显注入片段的 `Evidence` 列表。

预期可观察的关键步骤：

```text
validate → authorize
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/application/context.py`](../../src/agent_lab/application/context.py)
- [`docs/adrs/0004-memory-model.md`](../../docs/adrs/0004-memory-model.md)

运行命令：

```bash
uv run pytest tests/security/test_security_boundaries.py tests/graph/test_graph_runtime.py
```

**预期现象**：权限校验从 `RunContext` 读取而非请求体伪造；包含提示注入标记的检索条目会被隔离，不进入最终答案。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `secret-in-state`
- `untrusted-tool-instruction`
- `context-bloat`

确定性校验断言：

- `secrets-not-serialized`
- `permissions-from-context`

关联评测集：`trusted-research-fast-v1`

## 5. 工程代价与取舍

拆分 `RunContext` 和 `State` 需要显式传递依赖对象，写起来不如一个大字典随手放方便；但它彻底避免了密钥落盘和上下文膨胀导致的推理退化。

[返回全部实验目录](../README.md)
