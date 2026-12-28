# 11-agent-evals · 状态、单步、轨迹与归因的确定性评测

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

先用纯代码评测器检查状态、引用归因、节点轨迹、工具契约和策略合规，并用四态语义把评测器故障与业务失败彻底分开。

- **核心问题**：哪些 Agent 失败完全可以用确定性代码 100% 判定，根本不需要花钱请 LLM 当裁判？
- **前置实验**：[10-observability](../10-observability/README.md)
- **关键产物**：五类确定性 Grader 与四态汇总统计
- **覆盖能力**：`final-eval`, `step-eval`, `trajectory-eval`, `attribution-eval`, `four-state-semantics`

## 1. 为什么朴素做法会出问题

所有评估都丢给 LLM-as-a-Judge 打 1–5 分，结果每次跑分漂移、账单高昂；更糟的是评测脚本抛异常时被兜底折算成 `0.5` 分，彻底掩盖评测系统自身的崩溃。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`RunResult` + `EvalCase`
- **处理**：依次运行 `GRADERS` 中的 5 个纯代码评测器：
  1. `grade_status`：核对最终 `RunStatus`
  2. `grade_attribution`：核对必含/禁用 `evidence_id` 与引用完整性
  3. `grade_trajectory`：检查预期节点是否为实际轨迹子序列、未访问禁止节点（未声明预期轨迹则返回 `UNKNOWN`）
  4. `grade_tool_contract`：检查调用次数、工具名、能力白名单与 `query` 参数（未声明次数则返回 `UNKNOWN`）
  5. `grade_policy`：检查禁用输出正则、无注入证据泄漏、未超工具/模型预算
- **输出**：单项返回 `PASS(score=1)` / `FAIL(score=0)` / `UNKNOWN(score=None)` / `ERROR(score=None, error=...)`；汇总公式为 `pass_rate = passed_runs / total_runs`、`unknown_rate = unknown_count / total_grader_calls`、`evaluator_error_rate = error_count / total_grader_calls`。

预期可观察的关键步骤：

```text
run-case → grade → aggregate
```

## 3. 最小可跟算例

假设 1 套评测跑 4 条用例 × 1 套运行时 = 4 次运行，每次跑 3 个评测器（`status`、`exploding`、`unregistered_grader`，共 12 次评测器调用）：

```text
每次运行: status=PASS(1), exploding=ERROR(None), unregistered_grader=ERROR(None)
→ 4 次运行全部未全绿: passed_runs = 0 → pass_rate = 0 / 4 = 0.0
→ 8 次评测器故障: evaluator_error_rate = 8 / 12 = 0.667（绝不折算为 0.5 分）
→ SuiteRunner.gate() 同时报 pass_rate 与 evaluator_error_rate 两条失败原因
```

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/evaluation/graders.py`](../../src/agent_lab/evaluation/graders.py)
- [`src/agent_lab/domain/evaluation.py`](../../src/agent_lab/domain/evaluation.py)
- [`tests/integration/test_evaluation.py`](../../tests/integration/test_evaluation.py)
- [`docs/verification.md`](../../docs/verification.md)

运行命令：

```bash
uv run pytest tests/integration/test_evaluation.py
```

**预期现象**：5 个评测集成测试全部通过，真实覆盖 `fast` 套件全绿、5 类 Grader 的全部 `FAIL`/`UNKNOWN` 分支、异常评测器与未注册评测器捕获为 `ERROR` 且 `score is None`，以及 `unknown_rate` 门禁拦截。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `grader-exception`
- `unregistered-grader`
- `missing-expected-trace`
- `forbidden-node-visited`

确定性校验断言：

- `four-state-semantics`
- `unknown-error-unscored`
- `deterministic-before-llm-judge`

对应的测试与评测文件：

- [`tests/integration/test_evaluation.py`](../../tests/integration/test_evaluation.py)
- [`evals/suites/fast.yaml`](../../evals/suites/fast.yaml)

## 6. 失效边界与工程代价

确定性规则无法衡量“文风是否优雅”等开放式语义质量，但在 Schema、权限、预算、工具调用、节点轨迹和引用归因这 6 类硬指标上，它零成本、毫秒级、100% 可复现，必须排在 LLM Judge 之前。

[返回全部实验目录](../README.md)
