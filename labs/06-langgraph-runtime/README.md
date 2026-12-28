# 06-langgraph-runtime · 用 LangGraph 实现显式状态图

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

把同一个 Trusted Research 任务改写为 LangGraph `StateGraph`，并在同一批评测集上验证它和普通 Workflow 的行为一致性。

- **核心问题**：引入自定义状态图多写了哪些代码，具体换来了哪些能力？
- **前置实验**：[05-context-engineering](../05-context-engineering/README.md)
- **关键产物**：LangGraphResearchRuntime
- **覆盖能力**：`typed-stategraph`, `conditional-routing`, `runtime-parity`

## 1. 为什么朴素做法会出问题

把所有分支、异常短路和重试塞进一个几百行的 `while` 循环里，既看不清状态转移拓扑，也无法在某个节点中途挂起、检查中间状态或从断点续跑。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`RunRequest` → 转为可序列化的 `ResearchGraphState`（含 `visited: Annotated[list[str], operator.add]` 累加器）+ `config={"configurable": {"thread_id": ...}, "recursion_limit": max_steps + 2}`
- **处理**：`START → authorize` —(条件边 `_route_running`: `running`→`retrieve`, 否则→`finalize`)— `retrieve` —(`running`→`validate_evidence`, 否则→`finalize`)— `validate_evidence` —(`running`→`synthesize`, 否则→`finalize`)— `synthesize → verify → finalize → END`
- **输出**：`_to_result()` 把图终态转换成与 `TrustedResearchWorkflow` 字段完全一致的 `RunResult`。

预期可观察的关键步骤：

```text
authorize → retrieve → validate_evidence → synthesize → verify → finalize
```

## 3. 最小可跟算例

对比同一输入 `RunRequest(goal="LangSmith 的评测闭环")` 在两套运行时上的结果（`test_graph_and_workflow_share_outcome_contract`）：

```text
Workflow 轨迹 : validate → authorize → retrieve → retrieve → validate_evidence → synthesize → verify → finalize
LangGraph 轨迹: authorize → retrieve → validate_evidence → synthesize → verify → finalize

二者对齐断言：
- workflow_result.status == graph_result.status == RunStatus.COMPLETED
- {e.evidence_id for e in workflow_result.evidence} == {e.evidence_id for e in graph_result.evidence} == {"fx-langsmith-eval-v1"}
- workflow_result.answer == graph_result.answer（逐字一致）
```

当输入触发 `NOT_FOUND` 时，LangGraph 通过条件边直接从 `retrieve` 跳到 `finalize`，轨迹缩短为 `authorize → retrieve → finalize`。

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/runtimes/graph.py`](../../src/agent_lab/runtimes/graph.py)
- [`src/agent_lab/runtimes/_common.py`](../../src/agent_lab/runtimes/_common.py)
- [`tests/graph/test_graph_runtime.py`](../../tests/graph/test_graph_runtime.py)

运行命令：

```bash
uv run agent-lab run --goal "LangGraph 的 checkpointer 和 Store 有什么区别？" --runtime langgraph
uv run pytest tests/graph/test_graph_runtime.py
```

**预期现象**：`langgraph` 运行时产出与 `workflow` 完全一致的带引用答案；图测试全部通过，验证节点轨迹顺序与状态图契约一致。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `wrong-route`
- `missing-terminal`
- `citation-contract-failed`

确定性校验断言：

- `same-domain-contract`
- `expected-node-sequence`

对应的测试与评测文件：

- [`evals/suites/fast.yaml`](../../evals/suites/fast.yaml)
- [`tests/graph/test_graph_runtime.py`](../../tests/graph/test_graph_runtime.py)

## 6. 失效边界与工程代价

StateGraph 要求所有状态字段可 JSON/msgpack 序列化，并且比普通函数多出节点拆分与条件边样板代码；换来的是显式拓扑、`recursion_limit` 死循环保护，以及天然支持 Checkpointer 与 `interrupt()` 审批。

[返回全部实验目录](../README.md)
