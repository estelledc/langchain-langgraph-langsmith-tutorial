# 00-no-agent-baseline · Agent、Workflow 与普通程序

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

先写一个确定性的 Python 流水线基线，判断当前问题到底需不需要大模型和工具循环。

- **核心问题**：这个问题是不是用普通固定流水线就能解，根本不需要 Agent？
- **前置实验**：无
- **关键产物**：TrustedResearchWorkflow
- **覆盖能力**：`deterministic-baseline`, `bounded-execution`

## 1. 为什么朴素做法会出问题

很多团队一拿到需求就直接套 ReAct 循环调大模型，结果步骤本来完全固定的任务每次跑出不同顺序、耗时翻几倍，而且查不到资料时模型还会靠预训练记忆自己编答案。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`RunRequest(goal, allowed_capabilities={"fixture.search"}, budget=Budget(max_model_calls=0, max_tool_calls=4, max_evidence_items=3))` + `RunContext(user_id, permissions={"fixture.search"})`
- **处理**：`validate`（写入 `request_received` 事件）→ `authorize`（`ToolPolicy.authorize()` 鉴权 + 检查 `max_tool_calls >= 1`）→ `retrieve`（调用 `FixtureSearchAdapter.search()`）→ `validate_evidence`（`safe_evidence()` 隔离注入条目）→ `synthesize`（按证据拼接带 `[evidence_id]` 的 Markdown 答案）→ `verify`（`validate_citations()` 核对引用 ID）→ `finalize`
- **输出**：`RunResult(status, answer, evidence, citations, artifacts, tool_calls, trajectory, metrics, termination_reason)`，全程 `metrics.model_calls == 0`、`metrics.tool_calls == 1`。

预期可观察的关键步骤：

```text
validate → authorize → retrieve → validate_evidence → synthesize → verify → finalize
```

## 3. 最小可跟算例

以问题 `"LangGraph 的 checkpointer 和 Store 有什么区别？"` 为例，数据流逐段推进：

```text
1. 输入 RunRequest: goal="LangGraph 的 checkpointer 和 Store 有什么区别？", budget.max_tool_calls=4
2. authorize: capability="fixture.search" ∈ allowed_capabilities 且 permissions 含 "fixture.search" → 放行
3. retrieve: 命中 3 条 fixture（得分最高为 fx-langgraph-memory-v1），写入 1 条 ToolCallRecord
4. validate_evidence: 3 条均不含注入特征 → accepted=3, quarantined=0
5. synthesize & verify: 生成带 [fx-langgraph-memory-v1] 等引用的 Markdown 与 3 条 Citation，全部存在于 evidence 集合
6. 输出 RunResult: status="completed", termination_reason="evidence_verified", metrics.model_calls=0, metrics.tool_calls=1
```

若换成无资料问题 `"量子香蕉编译器 2039"`，`retrieve` 返回 `SearchStatus.NOT_FOUND`，流程在 `validate_evidence` 提前结束，输出 `status="unknown"`、`citations=()`、`termination_reason="evidence_not_found"`。

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/runtimes/workflow.py`](../../src/agent_lab/runtimes/workflow.py)
- [`src/agent_lab/runtimes/_common.py`](../../src/agent_lab/runtimes/_common.py)
- [`tests/integration/test_workflow.py`](../../tests/integration/test_workflow.py)

运行命令：

```bash
uv run agent-lab run --goal "LangGraph 的 checkpointer 和 Store 有什么区别？" --runtime workflow
uv run pytest tests/integration/test_workflow.py
```

**预期现象**：命令行输出带 `[fx-langgraph-memory-v1]` 的离线回答（标注来源为 fixture）；5 个集成测试全部通过，覆盖正常带引用完成、无证据拒答、注入隔离、越权与零预算拦截。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `evidence-not-found`
- `permission-denied`
- `budget-exhausted`

确定性校验断言：

- `offline-without-api-key`
- `unknown-abstains`
- `citations-reference-evidence`

对应的测试与评测文件：

- [`evals/suites/fast.yaml`](../../evals/suites/fast.yaml)
- [`tests/integration/test_workflow.py`](../../tests/integration/test_workflow.py)

## 6. 失效边界与工程代价

普通 Workflow 延迟在毫秒级、行为 100% 可复现、排障成本最低；局限是步骤写死在代码里，无法处理需要临场拆解子问题或动态选工具的开放式任务。

[返回全部实验目录](../README.md)
