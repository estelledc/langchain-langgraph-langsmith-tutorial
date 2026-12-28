# 10-observability · 结构化追踪（Trace）与指标记录

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

记录有序的节点事件、工具调用详情、耗时和终止原因，用来快速定位故障，同时避免记录或暴露模型隐藏推理。

- **核心问题**：拿到一条失败的运行记录后，怎么在 30 秒内定位是权限拦截、工具查不到还是引用校验失败？
- **前置实验**：[09-memory-engineering](../09-memory-engineering/README.md)
- **关键产物**：TraceRecorder 与 RunMetrics
- **覆盖能力**：`structured-trace`, `termination-reason`, `operational-metrics`

## 1. 为什么朴素做法会出问题

只打几行散乱的 `print()` 日志，或者把模型长篇大论的思维链全塞进日志表里，真出故障时既查不到唯一的 `trace_id`，也看不出具体在哪个节点因为什么原因停下的。

## 2. 输入 → 处理 / 状态 → 输出

输入：各阶段调用 `TraceRecorder.record(event, node, **attributes)`
处理：自动分配递增的 `sequence` 序号与 UTC 时间戳，记录节点、动作和结构化属性（不记录敏感凭证和隐藏思维链）→ 运行结束汇总为 `RunResult.trajectory`、`trace_id`、`termination_reason` 和 `RunMetrics`。
输出：可直接打印为 JSON、也可直接供轨迹评测器断言的有序事件序列。

预期可观察的关键步骤：

```text
request_received → tool_started → tool_finished → run_completed
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/observability/tracing.py`](../../src/agent_lab/observability/tracing.py)
- [`src/agent_lab/domain/models.py`](../../src/agent_lab/domain/models.py)

运行命令：

```bash
uv run agent-lab run --goal "LangSmith 的评测闭环是什么？" --json
```

**预期现象**：终端输出完整的 `RunResult` JSON，包含 `trace_id`、按 `sequence` 递增的 `trajectory` 事件、工具调用起止时间、`metrics.elapsed_ms` 和明确的 `termination_reason`。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `missing-trace-id`
- `hidden-reasoning-leak`
- `ambiguous-termination`

确定性校验断言：

- `actions-not-thoughts`
- `ordered-events`

关联评测集：`trusted-research-fast-v1`

## 5. 工程代价与取舍

记录细粒度 Trace 会带来少量序列化与存储开销，但没有结构化轨迹就没有办法做自动化轨迹评测和线上排障。

[返回全部实验目录](../README.md)
