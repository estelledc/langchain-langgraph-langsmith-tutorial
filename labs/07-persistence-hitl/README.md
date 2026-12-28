# 07-persistence-hitl · 状态持久化、人工审批中断与恢复

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

通过注入 Checkpointer 按 `thread_id` 保存图快照，并用 LangGraph `interrupt()` 在高风险副作用前暂停等待人工审批。

- **核心问题**：传了同一个 `thread_id`，在什么条件下才真的能从上次中断的地方继续执行？
- **前置实验**：[06-langgraph-runtime](../06-langgraph-runtime/README.md)
- **关键产物**：build_approval_graph 与可注入 Checkpointer
- **覆盖能力**：`checkpoint`, `interrupt`, `resume`, `hitl`

## 1. 为什么朴素做法会出问题

每次请求都临时 `new InMemorySaver()`，误以为传了相同的 `thread_id` 就能续接历史；或者把发邮件、扣款这类非幂等副作用写在 `interrupt()` 之前的同一个节点里，导致恢复执行节点重跑时重复扣款。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`ApprovalState(action="publish", payload={"idempotency_key": "publish-1"}, approved=None, outcome=None)` + 复用的 `checkpointer` + `config={"configurable": {"thread_id": "approval-thread"}}`
- **处理**：
  1. 首次 `graph.invoke(initial, config)` 执行到 `request_approval` 节点，调用 `interrupt({"kind": "approval_required", "action": ..., "payload": ...})` 立刻挂起并落盘快照。
  2. 审批人确认后，用**同一个 checkpointer 实例和同一个 `thread_id`** 调用 `graph.invoke(Command(resume=True), config)`，图恢复并执行 `apply_decision`。
- **输出**：`approved=True` 时 `outcome="approved; caller may execute the idempotent side effect"`；拒绝时 `outcome="rejected; no side effect executed"`。

预期可观察的关键步骤：

```text
request_approval → interrupt → apply_decision
```

## 3. 最小可跟算例

跟踪一次完整的两段式中断与恢复（`test_interrupt_requires_resume_with_same_thread`）：

```text
第 1 次 invoke（触发暂停）：
  输入: {"action": "publish", "payload": {"idempotency_key": "publish-1"}, "approved": None, "outcome": None}
  输出: {"__interrupt__": [Interrupt(value={"kind": "approval_required", "action": "publish", "payload": {"idempotency_key": "publish-1"}})]}

第 2 次 invoke（同一 checkpointer + thread_id="approval-thread"）：
  输入: Command(resume=True)
  输出: {"action": "publish", "approved": True, "outcome": "approved; caller may execute the idempotent side effect"}
```

同时 `test_injected_checkpointer_retains_thread_state` 验证：运行结束后调用 `get_thread_state("persistent-thread")`，可从快照读回 `termination_reason == "evidence_verified"`。

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/runtimes/approval.py`](../../src/agent_lab/runtimes/approval.py)
- [`src/agent_lab/runtimes/graph.py`](../../src/agent_lab/runtimes/graph.py)
- [`tests/graph/test_graph_runtime.py`](../../tests/graph/test_graph_runtime.py)

运行命令：

```bash
uv run pytest tests/graph/test_graph_runtime.py
```

**预期现象**：3 个图运行时测试全部通过，验证状态快照可按 `thread_id` 读回、首次调用在 `request_approval` 中断、以及 `Command(resume=True)` 成功恢复执行。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `new-checkpointer-loses-state`
- `wrong-thread-resume`
- `non-idempotent-side-effect`

确定性校验断言：

- `same-thread-resumes`
- `approval-precedes-side-effect`

对应的测试与评测文件：

- [`tests/graph/test_graph_runtime.py`](../../tests/graph/test_graph_runtime.py)

## 6. 失效边界与工程代价

`InMemorySaver` 仅用于单进程离线测试，进程重启即清空（持久化需安装 `uv sync --extra persistence` 用 SQLite 或外部 Postgres）；且恢复时会重跑包含 `interrupt()` 的节点，因此 `interrupt()` 之前绝不能放非幂等外部写操作。

[返回全部实验目录](../README.md)
