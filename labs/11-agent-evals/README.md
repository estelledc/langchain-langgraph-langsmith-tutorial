# 11-agent-evals · 状态、单步、轨迹与归因的确定性评测

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

先用纯代码评测器检查状态、引用归因、节点轨迹、工具调用和策略合规，并用四态语义把异常与失败彻底分开。

- **核心问题**：哪些 Agent 失败完全可以用代码 100% 判定，根本不需要花钱请 LLM 当裁判？
- **前置实验**：[10-observability](../10-observability/README.md)
- **关键产物**：五类确定性 Grader 与四态汇总
- **覆盖能力**：`final-eval`, `step-eval`, `trajectory-eval`, `attribution-eval`

## 1. 为什么朴素做法会出问题

所有测试都交给 LLM-as-a-Judge 打 1–5 分，不仅每次跑分飘忽不定、成本高，而且一旦评测脚本自己报错还被兜底算成 `0.5` 分，彻底掩盖评测系统故障。

## 2. 输入 → 处理 / 状态 → 输出

输入：`RunResult` + `EvalCase`
处理：依次运行 `grade_status`（最终状态）、`grade_attribution`（必含/禁用证据与引用完整性）、`grade_trajectory`（预期节点子序列与禁止节点）、`grade_tool_contract`（工具次数/名称/能力/参数）、`grade_policy`（禁用正则、防注入泄漏、预算不超标）。
输出：每项返回 `PASS(1)` / `FAIL(0)` / `UNKNOWN(无分)` / `ERROR(无分)`，汇总时单独计算 `pass_rate`、`unknown_rate` 和 `evaluator_error_rate`。

预期可观察的关键步骤：

```text
run-case → grade → aggregate
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/evaluation/graders.py`](../../src/agent_lab/evaluation/graders.py)
- [`tests/integration/test_evaluation.py`](../../tests/integration/test_evaluation.py)

运行命令：

```bash
uv run pytest tests/integration/test_evaluation.py
```

**预期现象**：单测验证正常用例全绿、缺少预期配置时返回 `UNKNOWN` 且不计入得分、评测器抛异常时捕获为 `ERROR` 且不折算为 `0.5`。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `grader-error`
- `missing-expected-trace`
- `false-average`

确定性校验断言：

- `four-state-semantics`
- `unknown-error-unscored`

关联评测集：`trusted-research-fast-v1`

## 5. 工程代价与取舍

确定性规则无法评估“文笔好不好”这类主观语言质量，但运行速度是毫秒级、零 API 成本且 100% 可复现，应该始终排在 LLM Judge 之前。

[返回全部实验目录](../README.md)
