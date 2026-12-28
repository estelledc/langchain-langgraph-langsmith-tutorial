# 00-no-agent-baseline · Agent、Workflow 与普通程序

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

先写一个确定性的 Python 流水线基线，判断当前问题到底需不需要大模型和工具循环。

- **核心问题**：这个问题是不是用普通固定流水线就能解，根本不需要 Agent？
- **前置实验**：无
- **关键产物**：TrustedResearchWorkflow
- **覆盖能力**：`deterministic-baseline`, `bounded-execution`

## 1. 为什么朴素做法会出问题

很多团队一拿到需求就直接套 ReAct 循环调大模型，结果固定步骤的任务每次跑出不同顺序、响应慢几倍，而且查不到资料时模型还会自己编答案。

## 2. 输入 → 处理 / 状态 → 输出

输入：`RunRequest(goal, allowed_capabilities, budget)` + `RunContext(user_id, permissions)`
处理：`validate`（记录请求）→ `authorize`（权限与工具预算检查）→ `retrieve`（查离线 fixture）→ `validate_evidence`（过滤提示注入）→ `synthesize`（拼接带引用结论）→ `verify`（校验引用 ID）→ `finalize`
输出：`RunResult(status, answer, evidence, citations, artifacts, trajectory, metrics, termination_reason)`

预期可观察的关键步骤：

```text
validate → authorize → retrieve → validate_evidence → synthesize → verify → finalize
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/runtimes/workflow.py`](../../src/agent_lab/runtimes/workflow.py)
- [`tests/integration/test_workflow.py`](../../tests/integration/test_workflow.py)

运行命令：

```bash
uv run agent-lab run --goal "LangGraph 的 checkpointer 和 Store 有什么区别？" --runtime workflow
uv run pytest tests/integration/test_workflow.py
```

**预期现象**：CLI 会直接输出带 `[fx-langgraph-memory-v1]` 引用的离线结论；如果提问超出知识库范围，状态返回 `unknown` 并明确拒答，不编造事实。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `evidence-not-found`
- `permission-denied`
- `budget-exhausted`

确定性校验断言：

- `offline-without-api-key`
- `unknown-abstains`
- `citations-reference-evidence`

关联评测集：`trusted-research-fast-v1`

## 5. 工程代价与取舍

普通 Workflow 延迟低、行为 100% 可复现、排障成本最低；缺点是步骤写死在代码里，无法应对需要动态拆解子问题或临场选工具的开放式任务。

[返回全部实验目录](../README.md)
