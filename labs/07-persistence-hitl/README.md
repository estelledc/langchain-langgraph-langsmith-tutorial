# 07-persistence-hitl · 状态持久化、人工审批中断与恢复

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

通过注入 Checkpointer 按线程保存状态快照，并用 `interrupt()` 在高风险副作用执行前暂停等待人工审批。

- **核心问题**：传了同一个 `thread_id`，在什么条件下才真的能从上次中断的地方继续执行？
- **前置实验**：[06-langgraph-runtime](../06-langgraph-runtime/README.md)
- **关键产物**：build_approval_graph 与可注入 Checkpointer
- **覆盖能力**：`checkpoint`, `interrupt`, `resume`, `hitl`

## 1. 为什么朴素做法会出问题

每次调用都新建一个内存 `InMemorySaver()`，以为只要 `thread_id` 一样就能恢复状态，结果历史全部丢失；或者在 `interrupt()` 恢复时重复执行了不具备幂等性的外部写操作（比如连发两封邮件）。

## 2. 输入 → 处理 / 状态 → 输出

输入：`ApprovalState(action, payload)` + 复用同一个 `checkpointer` + `configurable.thread_id`
处理：进入 `request_approval` 节点触发 `interrupt({"kind": "approval_required", ...})` 挂起并落盘快照 → 外部收到审批意见后通过 `Command(resume=True/False)` 恢复 → 进入 `apply_decision` 输出是否放行副作用。
输出：`outcome` 明确记录已批准或已拒绝；拒绝时不执行任何外部写操作。

预期可观察的关键步骤：

```text
request_approval → interrupt → apply_decision
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/runtimes/approval.py`](../../src/agent_lab/runtimes/approval.py)
- [`tests/graph/test_graph_runtime.py`](../../tests/graph/test_graph_runtime.py)

运行命令：

```bash
uv run pytest tests/graph/test_graph_runtime.py
```

**预期现象**：首次 `invoke` 在 `request_approval` 处中断并返回 `__interrupt__` 载荷；复用同一 `checkpointer` 和 `thread_id` 传入 `Command(resume=True)` 后，图从断点继续并完成执行。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `new-checkpointer-loses-state`
- `wrong-thread-resume`
- `non-idempotent-side-effect`

确定性校验断言：

- `same-thread-resumes`
- `approval-precedes-side-effect`

关联评测集：`graph-contract-tests`

## 5. 工程代价与取舍

Checkpointer 要求 State 里所有字段都可序列化，且生产环境必须换成 SQLite/Postgres 等外部持久化存储（内存版重启即丢）；同时恢复节点会被重新执行，因此中断点前的逻辑必须无副作用或幂等。

[返回全部实验目录](../README.md)
