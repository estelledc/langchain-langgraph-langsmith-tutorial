# 系统架构与工程边界

这个项目的核心设计原则只有一句话：**把必须 100% 遵守的规则写死在 Python 代码里，只把真正需要语言理解与综合的工作交给大模型。**

## 1. 分层与单向依赖

```mermaid
flowchart TD
    Domain["domain：数据结构与不变量（纯标准库 + Pydantic）"] --> Application["application：权限校验、上下文、去注入与引用核对"]
    Application --> Capabilities["capabilities：工具、检索、长期记忆接口与本地实现"]
    Capabilities --> Workflow["确定性 Workflow"]
    Capabilities --> LC["LangChain create_agent"]
    Capabilities --> LG["自定义 LangGraph"]
    Capabilities --> DA["Deep Agents（可选扩展）"]
    Workflow --> Result["统一输出 RunResult"]
    LC --> Result
    LG --> Result
    DA --> Result
    Result --> Eval["Trace → 分层数据集 → 确定性评测 → 回归门禁"]
```

依赖方向严格单向收敛：

```text
domain ← application ← capabilities ← runtimes / adapters
```

- `src/agent_lab/domain/` 只依赖 Python 标准库和 Pydantic，绝对不 `import` LangChain、LangGraph、LangSmith、Deep Agents 或任何厂商 SDK。框架升级或替换时，领域模型和回归测试集不受牵连。
- 无论底层运行普通函数、LangChain Agent 还是 LangGraph 状态图，统一收 `RunRequest`、吐 `RunResult`，共享 `src/agent_lab/runtimes/_common.py` 的权限映射、检索记录与产物哈希逻辑。
- 可选适配器（`src/agent_lab/adapters/{models,deepagents}.py`）全部延迟 `import`，缺依赖时明确报错提示安装命令。

## 2. 领域数据结构与代码强制不变量

中间产物全部采用不可变 Pydantic 模型 `FrozenModel`（`extra="forbid", frozen=True`，见 `src/agent_lab/domain/models.py`），在构造对象时直接拦截非法状态：

- **`Budget`**：显式限制 `max_model_calls`、`max_tool_calls`、`max_steps`、`max_evidence_items` 与 `timeout_seconds`。
- **`Evidence`**：通过 `Evidence.from_content()` 自动对规范化 UTF-8 文本计算 `sha256:` 内容哈希，同时记录 `source_type`、`trust_level`、`observed_at` 和 `tool_call_id`。
- **`Citation` 与 `Artifact`**：每条可核验结论必须绑定至少一个 `evidence_id`；交付物附带内容哈希和证据依赖。
- **`RunResult.validate_result_contract()`**：代码层直接强制——`status == completed` 时 `answer` 不能为空；同一结果内 `evidence_id` 不允许重复；每条 `Citation` 引用的 `evidence_id` 都必须在当前 `evidence` 列表中真实存在。
- **`AgentError`**：明确错误码、归属层（`input / policy / tool / runtime / provider / evaluator`）和 `retryable`，禁止把 `NOT_FOUND`、`UNAUTHORIZED` 或代码异常混成一句自然语言假装成功。

## 3. 代码管什么，模型管什么

| 交给确定性代码（100% 严格执行） | 交给大模型（发挥语言与规划能力） |
|---|---|
| Schema 校验、能力白名单（`allowed_capabilities`）与用户权限 | 理解模糊提问与拆解子问题 |
| 工具副作用标记（`READ` / `WRITE` / `EXTERNAL_WRITE`）与审批拦截 | 开放式规划与动态选择工具 |
| 模型调用次数、工具调用次数与最大步数预算 | 综合多条已验证证据生成可读结论 |
| 检索结果去注入过滤与引用 ID 完整性核对 | 组织自然语言解释与追问 |
| 状态流转、人工审批中断点（`interrupt`）与确定性评测断言 | — |

工具执行硬规则（`src/agent_lab/capabilities/tools/` 与 `src/agent_lab/application/policies.py`）：
- 每个工具通过 `ToolSpec` 显式声明输入输出 Schema、副作用级别、是否幂等、所需权限、超时、重试上限与错误码集合；外部/检索输出默认 `output_is_untrusted=True`。
- 写操作（`WRITE` / `EXTERNAL_WRITE`）由 `ToolPolicy.authorize()` 直接拦截返回 `APPROVAL_REQUIRED`，不依赖 Prompt 提醒。
- 严禁 `eval()` / `exec()` / 宿主机 Shell：`SafeCalculator` 只解析数字和白名单算术 AST 节点（节点总数 ≤ 40、指数 ≤ 12、结果绝对值 ≤ `1e12`）。
- 离线检索（`FixtureSearchAdapter`）诚实标明 `source_type="fixture"`；未命中返回 `NOT_FOUND`，运行时直接返回 `RunStatus.UNKNOWN` 拒答；命中注入特征时由 `safe_evidence()` 隔离为 `RunStatus.BLOCKED`。

## 4. 上下文、会话状态与长期记忆分层

聊天记录不是长期记忆，密钥也不能塞进状态快照。按生命周期与可序列化属性分为五层：

| 数据类别 | 存活范围 | 存放位置 | 典型内容与约束 |
|---|---|---|---|
| **Runtime Context** | 单次调用（不可序列化） | `RunContext` | 用户 ID、租户 ID、权限集合、API 客户端、密钥；绝不落盘 |
| **Thread State** | 单次会话线程 | LangGraph State + Checkpointer | 当前任务请求、候选证据、轨迹、审批中断点；必须复用同一持久化 Checkpointer 实例才能按 `thread_id` 续接 |
| **Semantic Memory** | 跨会话持久化 | `InMemoryStore`（或外部 Store） | 经审批确认的长期事实与用户偏好 |
| **Episodic Memory** | 跨会话持久化 | Store | 经筛选的历史执行经验或踩坑摘要 |
| **Procedural Memory** | 随代码/配置版本化 | 仓库文件（如 `src/agent_lab/data/prompts/`） | 版本化 System Prompt、权限策略、工作流定义 |

长期记忆写入（`src/agent_lab/capabilities/memory/store.py`）必须携带 `namespace`、`key`、来源 `evidence_ids` 与自增 `version`；开启审批时缺少 `approved_by` 直接返回 `approval_required`，防止一次脏对话或提示注入永久污染后续会话。

## 5. 什么时候选哪种运行时（以及明确不做）

按实际需求选最轻的方案：

| 任务特征 | 推荐方案 | 代码入口 |
|---|---|---|
| 步骤固定、无需模型临场决策 | 普通 Python Workflow | `src/agent_lab/runtimes/workflow.py` |
| 需要模型自主决定调哪个工具，但流程简单 | LangChain `create_agent` | `src/agent_lab/runtimes/langchain_agent.py` |
| 需要显式条件分支、状态断点恢复或人工审批（HITL） | 自定义 LangGraph | `src/agent_lab/runtimes/graph.py`、`approval.py` |
| 超长任务、需文件系统卸载上下文且测出净收益 | Deep Agents（可选扩展） | `src/agent_lab/adapters/deepagents.py` |

**明确不做（Non-Goals）**：
- 不做 LangChain / LangGraph 全量 API 百科，也不在单 Agent 足够时强行引入多 Agent 或宿主机代码执行。
- 不把原始聊天记录直接当长期记忆，也不用 LLM 当裁判去检查本来就能用代码 100% 判定的规则。
- 不把离线测试或 CI 绿灯夸大成“线上生产已验证”。
