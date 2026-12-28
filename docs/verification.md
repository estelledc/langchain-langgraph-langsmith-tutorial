# 测试、四态评测与回归数据集

在 Agent 开发里，最容易犯的错是把“离线单测绿了”或“手工跑通一次”当成“线上一定稳”。不同层级的验证能证明的事情完全不同：

| 验证层级 | 它能证明什么 | 它不能证明什么 |
|---|---|---|
| **离线 Fixture** | 输入固定、回归测试 100% 可复现 | 当下互联网的最新事实 |
| **单元测试 / 契约测试** | 代码层 Schema、权限、预算、AST 安全和错误码正确 | 大模型生成文本的概率性质量 |
| **离线 Eval（`fast` 套件）** | 指定数据集、运行时和确定性评测器下的回归表现 | 真实线上用户提问的分布 |
| **真实模型冒烟（Live smoke）** | 某一次外部 API 调用成功返回 | 长期稳定性或业务价值 |
| **线上观测（Production）** | 真实流量中实际发生的错误与耗时 | 某个改动带来的因果收益（除非做对照实验） |

## 1. 评测检查的先后顺序

能用确定性代码 100% 判定的规则，绝不花钱交给 LLM 当裁判：

```text
1. Schema、权限与预算检查（代码确定性判定）
   ↓
2. 单步工具调用检查（工具名、参数、能力白名单、调用次数）
   ↓
3. 执行轨迹检查（预期节点子序列、禁止进入的节点）
   ↓
4. 证据与引用归因检查（必含证据、禁用证据、引用 ID 存在性）
   ↓
5. 语义质量评估（仅在确需语言判断时引入 LLM Judge）
   ↓
6. 人工抽检复核
```

## 2. 为什么评测结果必须分成四种状态

每个评测器（`src/agent_lab/evaluation/graders.py`）只允许返回四种状态之一：

- **`PASS`**：有明确证据满足预期条件，附带 `score = 1`。
- **`FAIL`**：有明确证据违反预期条件，附带 `score = 0`。
- **`UNKNOWN`**：用例配置或证据不足（例如未声明 `expected_nodes` 或 `expected_tool_calls`），**不带 `score`**，单独计入 `unknown_rate`。
- **`ERROR`**：评测器本身抛出异常或名称未注册，**不带 `score`**，保留错误详情并单独计入 `evaluator_error_rate`。

`src/agent_lab/domain/evaluation.py` 在代码层直接禁止给 `UNKNOWN` 或 `ERROR` 赋分。把异常兜底折算成 `0.5` 会制造虚假质量曲线，掩盖评测系统本身的故障。

> 注意区分两个 `unknown`：`unknown_rate` 指**评测器无法判定对错**的比例；而知识库没有相关资料时，Agent 诚实返回 `RunStatus.UNKNOWN`（拒答），在回归集里是一个 **`PASS`** 用例。

## 3. 四层数据集维护规范

| 目录 | 定位 | 维护纪律 |
|---|---|---|
| `datasets/capability/` | 系统应当具备的核心目标能力 | 不混入已知 Bug 补丁 |
| `datasets/regression/` | 已复现并修好的失败场景（拒答、注入、越权、零预算） | 修 Bug 先加失败样例，再合代码 |
| `datasets/adversarial/` | 提示注入、恶意 AST 表达式、超大指数等对抗样本 | 覆盖已知攻击面，但不宣称穷尽 |
| `datasets/contracts/` | 工具能力、副作用、幂等性与错误码声明 | 必须与代码里的 `ToolSpec` 保持一致 |

数据集、评测器与 Prompt 各自独立版本化；未来如从线上流量沉淀样本，必须先脱敏并经人工复核，严禁提交真实用户日志。

## 4. 本地离线校验与验证报告（Verification Passport）

```bash
uv sync --frozen
uv run agent-lab verify
```

`evals/suites/fast.yaml` 包含 9 条用例 × 2 套运行时（`workflow` 与 `langgraph`）= 18 次运行，每次运行依次执行 `status`、`attribution`、`trajectory`、`tool_contract`、`policy` 五类确定性评测器，默认门禁要求：`pass_rate == 1.0`、`unknown_rate == 0.0`、`evaluator_error_rate == 0.0`。

生成可追溯的运行快照：

```bash
uv run agent-lab passport --suite fast --output verification-passport.json
```

该 JSON 快照记录当前 Git Commit、`worktree_dirty`、`uv.lock` 哈希、核心依赖版本、所有 `.jsonl` 数据集的 SHA-256 哈希、评测统计指标，以及本次未执行的外部项列表（`unknowns`）。
