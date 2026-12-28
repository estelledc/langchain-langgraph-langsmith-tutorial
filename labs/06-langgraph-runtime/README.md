# 06-langgraph-runtime · 用 LangGraph 实现显式状态图

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

把同一个 Trusted Research 任务改写为 LangGraph StateGraph，并和普通 Workflow 在同一套测试集上对比。

- **核心问题**：引入自定义状态图多写了哪些代码，具体换来了哪些能力？
- **前置实验**：[05-context-engineering](../05-context-engineering/README.md)
- **关键产物**：LangGraphResearchRuntime
- **覆盖能力**：`typed-stategraph`, `conditional-routing`, `runtime-parity`

## 1. 为什么朴素做法会出问题

把所有分支和重试逻辑堆在一个几百行的 `while` 循环里，既画不出执行路径，也很难在中间某一步停下来查看状态或从断点续跑。

## 2. 输入 → 处理 / 状态 → 输出

输入：`RunRequest` → 初始化 `ResearchGraphState`（含 `visited: Annotated[list[str], operator.add]` 累加器）
处理：`START → authorize` →（条件边：失败直达 `finalize`，通过进入 `retrieve`）→（条件边：无证据直达 `finalize`，有证据进入 `validate_evidence`）→（条件边：全被隔离直达 `finalize`，否则进入 `synthesize → verify → finalize → END`）
输出：由 `_to_result()` 转换为与 Workflow 结构完全一致的 `RunResult`。

预期可观察的关键步骤：

```text
authorize → retrieve → validate_evidence → synthesize → verify → finalize
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/runtimes/graph.py`](../../src/agent_lab/runtimes/graph.py)
- [`tests/graph/test_graph_runtime.py`](../../tests/graph/test_graph_runtime.py)

运行命令：

```bash
uv run agent-lab run --goal "LangGraph 的 checkpointer 和 Store 有什么区别？" --runtime langgraph
uv run pytest tests/graph/test_graph_runtime.py
```

**预期现象**：`langgraph` 运行时产出与 `workflow` 一致的引用结论和状态码，且 `trajectory` 中清晰记录每个经过的图节点名称。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `wrong-route`
- `missing-terminal`
- `citation-contract-failed`

确定性校验断言：

- `same-domain-contract`
- `expected-node-sequence`

关联评测集：`trusted-research-fast-v1`

## 5. 工程代价与取舍

相比普通 Python 函数，StateGraph 需要维护可序列化的 `TypedDict` 状态和条件边路由函数，样板代码更多；换来的是可视化拓扑、内置 `recursion_limit` 保护，以及直接接入 Checkpointer 和人工审批的能力。

[返回全部实验目录](../README.md)
