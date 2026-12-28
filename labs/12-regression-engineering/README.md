# 12-regression-engineering · 回归测试集与版本化验证报告

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

把无证据拒答、提示注入、越权调用和零预算等失败场景固化进分层 JSONL 数据集，让每次提交都自动回归并生成可追溯的验证护照。

- **核心问题**：怎么确保今天修好的一个 Agent Bug，下周改 Prompt 或升框架时不会悄悄复发？
- **前置实验**：[11-agent-evals](../11-agent-evals/README.md)
- **关键产物**：分层 JSONL 数据集、SuiteRunner 与 VerificationPassport
- **覆盖能力**：`capability-dataset`, `regression-dataset`, `strict-gate`, `verification-passport`

## 1. 为什么朴素做法会出问题

修完 Bug 后只在命令行手工试两次“看着没问题”就合并代码，下个月改过滤正则或升级框架时，旧故障在线上静默回归，还查不清上次测试用的是哪版数据集和锁文件。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`evals/suites/fast.yaml`（指定 2 个数据集共 9 条用例、2 套运行时 `["workflow", "langgraph"]`、`trials: 1`、5 个评测器、阈值 `min_pass_rate=1.0`, `max_unknown_rate=0.0`, `max_evaluator_error_rate=0.0`）
- **处理**：`run_named_suite()` 加载配置并校重 `case_id` → 执行 `9 × 2 × 1 = 18` 次运行与 `18 × 5 = 90` 次评测器检查 → `SuiteRunner.gate()` 判定通过/失败；`passport` 命令附加 Git Commit、`worktree_dirty`、`uv.lock` 哈希与全部 `.jsonl` 数据集的 SHA-256 哈希。
- **输出**：终端 JSON 摘要 + `evals/reports/fast.json` + 可选 `verification-passport.json`。

预期可观察的关键步骤：

```text
case → runtime → trial → graders → gate
```

## 3. 最小可跟算例

执行 `uv run agent-lab eval --suite fast` 的真实汇总数字拆解：

```text
数据集: capability (4 条) + regression (5 条) = 9 条唯一用例
运行时: workflow + langgraph = 2 套
总运行次数: 9 × 2 × 1 = 18 次（每次跑 5 个评测器 = 90 次断言）
输出摘要: {"suite": "trusted-research-fast", "case_runs": 18, "pass_rate": 1.0, "unknown_rate": 0.0, "evaluator_error_rate": 0.0, "gate": "PASS"}
```

若执行 `agent-lab passport`，产物中还会显式写入 `"unknowns": ["live provider smoke 未在离线门禁中执行", "LangSmith online evaluation 未在本地门禁中执行"]`，防止把离线绿灯夸大成线上验证。

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`datasets/capability/trusted-research-v1.jsonl`](../../datasets/capability/trusted-research-v1.jsonl)
- [`datasets/regression/trusted-research-v1.jsonl`](../../datasets/regression/trusted-research-v1.jsonl)
- [`evals/suites/fast.yaml`](../../evals/suites/fast.yaml)
- [`src/agent_lab/evaluation/runner.py`](../../src/agent_lab/evaluation/runner.py)
- [`src/agent_lab/evaluation/passport.py`](../../src/agent_lab/evaluation/passport.py)

运行命令：

```bash
uv run agent-lab eval --suite fast
uv run agent-lab passport --suite fast --output verification-passport.json
```

**预期现象**：`eval` 输出 `case_runs: 18` 且 `gate: PASS`；`passport` 生成带源码 Commit、锁文件哈希、4 个数据集 SHA-256 哈希和 `unknowns` 声明的 JSON 报告（该文件已被 `.gitignore` 忽略）。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `duplicate-case-id`
- `dataset-drift`
- `gate-threshold-breached`

确定性校验断言：

- `workflow-and-graph-pass`
- `error-rate-zero`
- `hashes-recorded`

对应的测试与评测文件：

- [`evals/suites/fast.yaml`](../../evals/suites/fast.yaml)
- [`datasets/capability/trusted-research-v1.jsonl`](../../datasets/capability/trusted-research-v1.jsonl)
- [`datasets/regression/trusted-research-v1.jsonl`](../../datasets/regression/trusted-research-v1.jsonl)
- [`tests/e2e/test_cli.py`](../../tests/e2e/test_cli.py)

## 6. 失效边界与工程代价

坚持“先写失败回归样例再修 Bug”会多花 5–10 分钟，但能把每一次踩坑沉淀成永久护栏，显著降低改 Prompt 和升级框架的心理负担。

[返回全部实验目录](../README.md)
