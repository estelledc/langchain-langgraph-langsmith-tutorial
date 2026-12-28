# 10-observability · 结构化追踪（Trace）与指标记录

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

记录按序号递增的节点事件、工具调用起止时间、耗时与终止原因，用来快速定位故障，同时绝不记录密钥和隐藏思维链。

- **核心问题**：拿到一条失败的运行记录后，怎么在 30 秒内定位是权限拦截、检索未命中还是引用校验失败？
- **前置实验**：[09-memory-engineering](../09-memory-engineering/README.md)
- **关键产物**：TraceRecorder、TraceEvent 与 RunMetrics
- **覆盖能力**：`structured-trace`, `termination-reason`, `operational-metrics`

## 1. 为什么朴素做法会出问题

只在代码里零散写 `print()`，或者把模型长篇思维链整段塞进日志表里，真出线上故障时既没有唯一 `trace_id` 串联，也看不清具体在哪一步、因为哪一层错误停下来。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：运行各阶段调用 `TraceRecorder.record(event, node, **attributes)`（仅接受标量属性 `str | int | float | bool | None`）
- **处理**：自动赋予从 `0` 递增的 `sequence` 序号和 UTC 时间戳，记录动作与状态转移（不记录 `RunContext.secrets` 与隐藏推理）→ 结束时由 `snapshot()` 冻结为 `RunResult.trajectory`，并汇总 `trace_id`、`termination_reason`、`tool_calls` 与 `RunMetrics(model_calls, tool_calls, steps, elapsed_ms)`。
- **输出**：结构化 JSON，既可直接排查问题，也可直接输入 `grade_trajectory` 做自动化断言。

预期可观察的关键步骤：

```text
request_received → policy_allowed → tool_started → tool_finished → run_completed
```

## 3. 最小可跟算例

运行 `uv run agent-lab run --goal "LangSmith 的评测闭环是什么？" --json` 产出的核心追踪字段片段：

```json
{
  "status": "completed",
  "termination_reason": "evidence_verified",
  "runtime": "workflow",
  "metrics": {"model_calls": 0, "tool_calls": 1, "steps": 8, "elapsed_ms": 0.4},
  "trajectory": [
    {"sequence": 0, "event": "request_received", "node": "validate"},
    {"sequence": 1, "event": "policy_allowed", "node": "authorize"},
    {"sequence": 2, "event": "tool_started", "node": "retrieve"},
    {"sequence": 3, "event": "tool_finished", "node": "retrieve"},
    {"sequence": 4, "event": "evidence_validated", "node": "validate_evidence"},
    {"sequence": 5, "event": "answer_synthesized", "node": "synthesize"},
    {"sequence": 6, "event": "citation_validation_passed", "node": "verify"},
    {"sequence": 7, "event": "run_completed", "node": "finalize"}
  ]
}
```

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/observability/tracing.py`](../../src/agent_lab/observability/tracing.py)
- [`src/agent_lab/domain/models.py`](../../src/agent_lab/domain/models.py)
- [`tests/e2e/test_cli.py`](../../tests/e2e/test_cli.py)

运行命令：

```bash
uv run agent-lab run --goal "LangSmith 的评测闭环是什么？" --json
uv run pytest tests/e2e/test_cli.py
```

**预期现象**：终端打印包含 `trace_id`、8 条有序 `trajectory` 事件、`tool_calls` 与 `metrics` 的完整 JSON；3 个 CLI 端到端测试全部通过。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `missing-trace-id`
- `hidden-reasoning-leak`
- `ambiguous-termination`

确定性校验断言：

- `actions-not-thoughts`
- `ordered-events`
- `machine-readable-json`

对应的测试与评测文件：

- [`tests/e2e/test_cli.py`](../../tests/e2e/test_cli.py)
- [`evals/suites/fast.yaml`](../../evals/suites/fast.yaml)

## 6. 失效边界与工程代价

结构化追踪会增加少量对象分配与序列化成本，且离线 JSON 不会自动上传到云端看板（需线上聚合时再按需安装 `eval-cloud` 接入 LangSmith）；但没有动作级 Trace 就无法做轨迹评测。

[返回全部实验目录](../README.md)
