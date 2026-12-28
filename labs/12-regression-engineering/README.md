# 12-regression-engineering · 回归测试集与版本化验证报告

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

把查不到拒答、提示注入、越权调用和零预算等失败场景固化成 JSONL 数据集，让每次代码改动都自动回归。

- **核心问题**：怎么确保今天修好的一个 Agent Bug，下周改 Prompt 或升框架时不会悄悄复发？
- **前置实验**：[11-agent-evals](../11-agent-evals/README.md)
- **关键产物**：分层 JSONL 数据集与 SuiteRunner
- **覆盖能力**：`capability-dataset`, `regression-dataset`, `strict-gate`

## 1. 为什么朴素做法会出问题

修完 Bug 后只在命令行手工试了两次“看着没问题”就合代码，下个月升级依赖或调整过滤规则时，旧问题在线上静默回归却没人知道。

## 2. 输入 → 处理 / 状态 → 输出

输入：`evals/suites/fast.yaml`（指定数据集文件、待测运行时列表 `["workflow", "langgraph"]` 与通过阈值）
处理：`SuiteRunner` 加载 9 条用例，分别在两套运行时上执行（共 18 次），运行全部 5 个确定性评测器，并核对 `pass_rate == 1.0`、`unknown_rate == 0.0`、`evaluator_error_rate == 0.0`。
输出：JSON 汇总报告（`evals/reports/fast.json`）及可归档的 `verification-passport.json`（含 Commit、锁文件哈希和数据集哈希）。

预期可观察的关键步骤：

```text
case → runtime → trial → graders → gate
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`datasets/capability/trusted-research-v1.jsonl`](../../datasets/capability/trusted-research-v1.jsonl)
- [`datasets/regression/trusted-research-v1.jsonl`](../../datasets/regression/trusted-research-v1.jsonl)
- [`evals/suites/fast.yaml`](../../evals/suites/fast.yaml)

运行命令：

```bash
uv run agent-lab eval --suite fast
uv run agent-lab passport --suite fast --output verification-passport.json
```

**预期现象**：终端输出 JSON 摘要显示 `"case_runs": 18, "pass_rate": 1.0, "unknown_rate": 0.0, "evaluator_error_rate": 0.0, "gate": "PASS"`。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `duplicate-case-id`
- `dataset-drift`
- `evaluator-error`

确定性校验断言：

- `workflow-and-graph-pass`
- `error-rate-zero`

关联评测集：`trusted-research-fast-v1`

## 5. 工程代价与取舍

维护分层数据集需要团队养成“先写失败用例再修 Bug”的纪律；短期多花十分钟写 JSONL，长期省下反复救火的时间。

[返回全部实验目录](../README.md)
