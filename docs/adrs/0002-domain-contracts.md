# ADR 0002：输入输出数据结构与不变量

状态：已采纳

## 决策

所有运行时的入口与出口统一为 `RunRequest → RunResult`（定义在 `src/agent_lab/domain/models.py`），中间产物全部用不可变 Pydantic 模型（`FrozenModel`）表达：

- `Budget`：显式限制最大模型调用次数、最大工具调用次数、最大步数、最大证据条数与超时时间。
- `Evidence`：记录来源类型（如 `fixture` / `document` / `web`）、内容 SHA-256 哈希、观察时间、可信等级和对应工具调用 ID。
- `Citation`：把每一句可核验的结论绑定到至少一条真实存在的 `evidence_id`。
- `Artifact`：答案文本之外的交付物（如结构化报告），同样带内容哈希与证据依赖。
- `TraceEvent`：记录有序的节点与动作事件，不记录模型内部隐藏思维链。
- `AgentError`：明确错误码、归属层（`input / policy / tool / runtime / provider / evaluator`）以及是否可重试。

## 代码层强制校验的不变量

以下规则由 `RunResult.validate_result_contract()` 直接拦截，不靠 Prompt 约束：

- 状态为 `completed` 时，`answer` 不能为空。
- 同一结果里的 `evidence_id` 不允许重复。
- 每条 `Citation` 引用的 `evidence_id` 都必须在当前 `evidence` 列表中真实存在，杜绝“凭空编造引用编号”。
- `Evidence.from_content()` 自动对规范化 UTF-8 文本计算 SHA-256 哈希，不接受外部伪造哈希。
- `NOT_FOUND`、`UNAUTHORIZED`、`TIMEOUT` 和代码异常必须保留结构化错误码，不能混成一句自然语言假装成功。
- 密钥、数据库连接和模型客户端只放在 `RunContext`，绝不序列化进状态、Trace 或产物。
