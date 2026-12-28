# 测试、评测与结果可信度说明

在 Agent 开发里，最容易犯的错是把“离线单测绿了”或者“手工跑通一次”当成“线上一定稳”。不同层级的测试能证明的事情完全不同：

| 验证层级 | 它能证明什么 | 它不能证明什么 |
|---|---|---|
| **离线 Fixture** | 输入固定、回归测试 100% 可复现 | 当下互联网的最新事实 |
| **单元测试 / 接口测试** | 代码层 Schema、权限、预算和安全规则正确 | 大模型生成文本的概率性质量 |
| **离线 Eval（fast suite）** | 指定数据集、运行时和评测器下的确定性表现 | 真实线上用户提问的分布 |
| **真实模型冒烟（Live smoke）** | 某一次外部 API 调用成功返回 | 长期稳定性或业务价值 |
| **线上观测（Production）** | 真实流量中实际发生的错误与耗时 | 某个改动带来的因果收益（除非做对照实验） |

## 本地离线校验怎么跑

```bash
uv sync --frozen
uv run agent-lab verify
```

其中 `fast` 评测集包含 9 个测试用例 × 2 套运行时（`workflow` 与 `langgraph`），共 18 次运行。当前通过标准为：
- `pass_rate = 1.0`（全部通过）
- `unknown_rate = 0.0`（没有评测器无法判定的用例）
- `evaluator_error_rate = 0.0`（评测器自身零报错）

> 注意区分两个 `unknown`：这里的 `unknown_rate` 指**评测器无法判定对错**的比例；而当知识库里没有相关资料时，Agent 诚实返回 `RunStatus.UNKNOWN`（拒答），这在评测里是一个**通过（`PASS`）**的用例。

## 为什么评测结果必须分成四种状态

每个评测器（`src/agent_lab/evaluation/graders.py`）只允许返回四种状态之一：

- **`PASS`**：有明确证据满足预期条件，附带 `score = 1`。
- **`FAIL`**：有明确证据违反预期条件，附带 `score = 0`。
- **`UNKNOWN`**：输入或配置信息不足（例如用例没写预期轨迹），不给分数，不拉低也不拉高平均分。
- **`ERROR`**：评测器本身抛出异常或依赖挂了，不给分数，并保留报错信息。

代码层面（`src/agent_lab/domain/evaluation.py`）直接禁止给 `UNKNOWN` 或 `ERROR` 赋分。把异常折算成 `0.5` 会制造虚假的质量趋势，掩盖评测系统本身的故障。

## 生成可追溯的验证报告（Verification Passport）

```bash
uv run agent-lab passport --suite fast --output verification-passport.json
```

生成的 JSON 报告会记录本次运行的客观快照，方便 CI 归档和事后排查：
- 当前 Git Commit 哈希与工作区是否有未提交改动（`worktree_dirty`）；
- `uv.lock` 哈希与核心依赖版本；
- 每个数据集文件的 SHA-256 哈希与评测集版本；
- 最终的 `pass_rate`、`unknown_rate`、`evaluator_error_rate`；
- 明确列出本次尚未执行的外部项（如真实模型、线上评测）。
